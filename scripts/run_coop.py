"""CoOp baseline on frozen CLIP features for CIFAR-100 few-shot.

CoOp 只学习 prompt context（默认 16 个 token），图像塔和文本塔都冻结；
图像特征复用 linear probe 的缓存，训练只走文本塔，成本很低。

用法：
    python scripts/run_coop.py --shots 16 --epochs 20 --seeds 0,1,2
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_linear_probe import (  # noqa: E402
    CIFAR100Parquet,
    few_shot_indices,
    few_shot_split_indices,
    get_classes,
    get_features,
    topk_accuracy,
)

import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--data-root", default="data/cifar100")
    parser.add_argument("--dataset", default="cifar100")
    parser.add_argument("--classes-json", default="")
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--n-ctx", type=int, default=16)
    parser.add_argument(
        "--val-shots",
        type=int,
        default=0,
        help="每类额外抽 N 张做验证集（与训练集不重叠）；0 表示不划分",
    )
    parser.add_argument(
        "--eval-every", type=int, default=0, help="每 N 轮评一次 val/test，0 表示不评"
    )
    parser.add_argument("--out", default="experiments/results/coop.csv")
    parser.add_argument("--val-out", default="", help="验证集选轮结果 CSV")
    parser.add_argument("--curve-out", default="", help="逐轮 val/test 曲线 CSV")
    parser.add_argument("--tag", default="coop_ctx16")
    return parser.parse_args()


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_prompt_tokens(model, tokenizer, classes, n_ctx, device):
    """构造 [SOS] + ctx + class_tokens + [EOT] 的 token 模板，并初始化 ctx。"""
    raw = tokenizer([""]).to(device)
    sos_id = int(raw[0, 0].item())
    eot_id = int(raw[0].argmax().item())

    class_tokens = []
    for name in classes:
        ids = tokenizer([name.replace("_", " ")]).to(device)
        eot_pos = int(ids[0].argmax().item())
        class_tokens.append(ids[0, 1:eot_pos])

    max_cls_len = max(t.size(0) for t in class_tokens)
    seq_len = model.context_length
    eot_pos = 1 + n_ctx + max_cls_len
    if eot_pos >= seq_len:
        raise ValueError(f"prompt too long: eot_pos={eot_pos}, seq_len={seq_len}")

    tokens = torch.zeros(len(classes), seq_len, dtype=torch.long, device=device)
    tokens[:, 0] = sos_id
    tokens[:, eot_pos] = eot_id
    for i, cls in enumerate(class_tokens):
        tokens[i, 1 + n_ctx : 1 + n_ctx + cls.size(0)] = cls

    # 用 "a photo of a" 的 token embedding 初始化 context，剩余位置小随机
    init = tokenizer(["a photo of a"]).to(device)
    init_eot = int(init[0].argmax().item())
    init_tokens = init[0, 1:init_eot]
    init_emb = model.token_embedding(init_tokens).detach()
    dim = init_emb.size(1)
    ctx_init = torch.zeros(n_ctx, dim, device=device, dtype=init_emb.dtype)
    m = min(n_ctx, init_emb.size(0))
    ctx_init[:m] = init_emb[:m]
    if n_ctx > m:
        ctx_init[m:] = torch.randn(n_ctx - m, dim, device=device) * 0.02

    return tokens, eot_pos, ctx_init


def encode_text_with_ctx(model, ctx, tokens, eot_pos):
    """用可学习 context 替换 token embedding，并走冻结的文本塔。"""
    cast_dtype = model.transformer.get_cast_dtype()
    batch = tokens.size(0)
    n_ctx = ctx.size(0)

    token_embeds = model.token_embedding(tokens).to(cast_dtype)
    ctx_part = ctx.to(cast_dtype).unsqueeze(0).expand(batch, -1, -1)
    x = torch.cat(
        [token_embeds[:, :1, :], ctx_part, token_embeds[:, 1 + n_ctx :, :]],
        dim=1,
    )
    x = x + model.positional_embedding.to(cast_dtype)
    x = model.transformer(x, attn_mask=model.attn_mask)
    x = model.ln_final(x)

    pooled = x[torch.arange(batch, device=x.device), eot_pos]
    if isinstance(model.text_projection, nn.Linear):
        pooled = model.text_projection(pooled)
    else:
        pooled = pooled @ model.text_projection
    return F.normalize(pooled, dim=-1)


def append_csv(path, rows):
    if not rows:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def evaluate_ctx(model, ctx, tokens, eot_pos, feats, labels, scale):
    """冻结文本塔 + 可学习 ctx，在给定特征上算 Top-1/Top-5。"""
    with torch.no_grad():
        text_feats = encode_text_with_ctx(model, ctx, tokens, eot_pos)
        logits = scale * feats.to(text_feats.device) @ text_feats.t()
        proba = torch.softmax(logits, dim=1).cpu().numpy()
    return topk_accuracy(proba, labels.numpy())


def train_one_seed(
    args,
    seed,
    model,
    train_feats,
    train_labels,
    test_feats,
    test_labels,
    tokens,
    eot_pos,
    ctx_init,
    scale,
    device,
):
    set_seed(seed)
    if args.val_shots > 0:
        # 每类 shots 张训练 + val_shots 张验证，两份不重叠
        idx, val_idx = few_shot_split_indices(
            train_labels, args.shots, args.val_shots, seed
        )
    else:
        idx = few_shot_indices(train_labels, args.shots, seed)
        val_idx = None
    feats = train_feats[idx].to(device)
    labels = train_labels[idx].to(device)
    val_feats = None if val_idx is None else train_feats[val_idx]
    val_labels = None if val_idx is None else train_labels[val_idx]

    ctx = nn.Parameter(ctx_init.clone())
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            [ctx], lr=args.lr, momentum=args.momentum, weight_decay=0.0
        )
    else:
        optimizer = torch.optim.AdamW([ctx], lr=args.lr, weight_decay=0.0)

    n_train = len(idx)
    best_top1, best_top5, best_epoch = -1.0, 0.0, 0
    best_val_top1, best_val_top5 = -1.0, 0.0
    best_ctx = None
    curve_rows = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, args.batch_size):
            batch_idx = perm[i : i + args.batch_size]
            text_feats = encode_text_with_ctx(model, ctx, tokens, eot_pos)
            logits = scale * feats[batch_idx] @ text_feats.t()
            loss = F.cross_entropy(logits, labels[batch_idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            text_feats = encode_text_with_ctx(model, ctx, tokens, eot_pos)
            logits = scale * feats @ text_feats.t()
            train_loss = F.cross_entropy(logits, labels).item()
            train_acc = (logits.argmax(dim=1) == labels).float().mean().item()
        print(
            f"  epoch {epoch:02d}/{args.epochs} "
            f"loss={train_loss:.4f} train_acc={train_acc:.4f}"
        )

        if args.eval_every and epoch % args.eval_every == 0:
            top1_eval, top5_eval = evaluate_ctx(
                model, ctx, tokens, eot_pos, test_feats, test_labels, scale
            )
            if val_feats is not None:
                val_top1, val_top5 = evaluate_ctx(
                    model, ctx, tokens, eot_pos, val_feats, val_labels, scale
                )
            else:
                val_top1, val_top5 = float("nan"), float("nan")
            # 有 val 时按 val 选 epoch，避免用测试集调 epoch
            select_top1 = val_top1 if val_feats is not None else top1_eval
            msg = f"    eval @ {epoch}: test Top-1={top1_eval:.4f} Top-5={top5_eval:.4f}"
            if val_feats is not None:
                msg += f" | val Top-1={val_top1:.4f} Top-5={val_top5:.4f}"
            print(msg)
            if select_top1 > best_top1:
                best_epoch = epoch
                best_val_top1, best_val_top5 = val_top1, val_top5
                if val_feats is not None:
                    best_ctx = ctx.detach().clone()
                else:
                    best_top1, best_top5 = top1_eval, top5_eval
            curve_rows.append(
                {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "tag": args.tag,
                    "dataset": getattr(args, "dataset", "cifar100"),
                    "seed": seed,
                    "epoch": epoch,
                    "top1": f"{top1_eval:.4f}",
                    "top5": f"{top5_eval:.4f}",
                    "test_limit": 0,
                    "val_top1": "" if val_feats is None else f"{val_top1:.4f}",
                    "val_top5": "" if val_feats is None else f"{val_top5:.4f}",
                    "train_loss": f"{train_loss:.4f}",
                    "train_acc": f"{train_acc:.4f}",
                }
            )
    train_time = time.time() - start

    if args.curve_out and curve_rows:
        append_csv(args.curve_out, curve_rows)

    if val_feats is not None:
        # 只评一次完整测试集，用 val 选出的那份 ctx
        with torch.no_grad():
            ctx.copy_(best_ctx)
        top1, top5 = evaluate_ctx(
            model, ctx, tokens, eot_pos, test_feats, test_labels, scale
        )
        best_top1, best_top5 = top1, top5
        print(
            f"  val-selected epoch={best_epoch} test Top-1={top1:.4f} Top-5={top5:.4f}"
        )
    else:
        top1, top5 = evaluate_ctx(
            model, ctx, tokens, eot_pos, test_feats, test_labels, scale
        )
        if top1 > best_top1:
            best_top1, best_top5, best_epoch = top1, top5, args.epochs

    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"seed={seed} Top-1={top1:.4f} Top-5={top5:.4f} "
        f"train={train_time:.1f}s params={ctx.numel()}"
    )

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "dataset": getattr(args, "dataset", "cifar100"),
        "method": args.tag,
        "shots": args.shots,
        "seed": seed,
        "r": "-",
        "alpha": "-",
        "targets": "prompt",
        "epochs": args.epochs,
        "limit_test": 0,
        "lr": args.lr,
        "optimizer": args.optimizer,
        "head_lr": "-",
        "head_init": "text_prompt",
        "freeze_head": "-",
        "normalize": True,
        "head_scale": f"{scale:.2f}",
        "n_train": n_train,
        "trainable_params": ctx.numel(),
        "trainable_ratio": f"{ctx.numel() / total_params:.6f}",
        "top1": f"{top1:.4f}",
        "top5": f"{top5:.4f}",
        "best_top1": f"{best_top1:.4f}",
        "best_top5": f"{best_top5:.4f}",
        "best_epoch": best_epoch,
        "train_loss": f"{train_loss:.4f}",
        "train_acc": f"{train_acc:.4f}",
        "train_time_s": f"{train_time:.1f}",
        "latency_ms": 0.0,
        "peak_mem_mb": 0.0,
    }

    val_row = None
    if val_feats is not None:
        val_row = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "model": args.model,
            "dataset": getattr(args, "dataset", "cifar100"),
            "method": args.tag,
            "shots": args.shots,
            "val_shots": args.val_shots,
            "seed": seed,
            "n_train": n_train,
            "n_val": len(val_idx),
            "epochs": args.epochs,
            "select_metric": "val_top1",
            "best_epoch": best_epoch,
            "val_top1": f"{best_val_top1:.4f}",
            "val_top5": f"{best_val_top5:.4f}",
            "test_top1_at_best": f"{top1:.4f}",
            "test_top5_at_best": f"{top5:.4f}",
            "final_test_top1": f"{top1:.4f}",
            "final_test_top5": f"{top5:.4f}",
            "train_time_s": f"{train_time:.1f}",
        }
    return row, val_row


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(0)

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    tokenizer = open_clip.get_tokenizer(args.model)
    tokens, eot_pos, ctx_init = build_prompt_tokens(
        model, tokenizer, get_classes(args), args.n_ctx, device
    )

    # 复用 linear probe 的缓存特征；没有缓存时会自动提取
    train_feats, train_labels, _ = get_features(args, "train", model, preprocess, device)
    test_feats, test_labels, _ = get_features(args, "test", model, preprocess, device)

    scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
    print(
        f"CoOp: n_ctx={args.n_ctx} lr={args.lr} opt={args.optimizer} "
        f"epochs={args.epochs} scale={scale:.2f} n_train={len(train_feats)}"
    )

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.val_shots > 0 and args.eval_every == 0:
        raise SystemExit("--val-shots 需要配合 --eval-every > 0 才能按验证集选 epoch")
    for seed in seeds:
        # 每个 seed 跑完立即落盘，长任务中断不丢结果
        row, val_row = train_one_seed(
            args,
            seed,
            model,
            train_feats,
            train_labels,
            test_feats,
            test_labels,
            tokens,
            eot_pos,
            ctx_init,
            scale,
            device,
        )
        append_csv(args.out, [row])
        if val_row is not None and args.val_out:
            append_csv(args.val_out, [val_row])
    print(f"Saved: {args.out}")
    if args.val_out:
        print(f"Saved: {args.val_out}")


if __name__ == "__main__":
    main()
