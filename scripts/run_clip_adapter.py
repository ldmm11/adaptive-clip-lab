"""CLIP-Adapter baseline on frozen CLIP features for CIFAR-100 few-shot.

冻结 CLIP 图像塔和文本塔，只训练一个视觉特征上的瓶颈残差适配器：
    x_adapted = normalize(x + alpha * up(relu(down(x))))
文本分类器仍用 zero-shot 的 100 个文本原型，冻结。

用法：
    python scripts/run_clip_adapter.py --shots 16 --epochs 20 --seeds 0,1,2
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


class CLIPAdapter(nn.Module):
    """瓶颈残差适配器；up 初始化为 0，训练起点等价于 zero-shot。"""

    def __init__(self, dim: int, bottleneck: int = 4):
        super().__init__()
        hidden = max(1, dim // bottleneck)
        self.down = nn.Linear(dim, hidden)
        self.up = nn.Linear(hidden, dim)
        self.act = nn.ReLU()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(self.act(self.down(x)))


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
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bottleneck", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument(
        "--val-shots",
        type=int,
        default=0,
        help="每类额外抽 N 张做验证集（与训练集不重叠）；0 表示不划分",
    )
    parser.add_argument(
        "--eval-every", type=int, default=0, help="每 N 轮评一次 val/test，0 表示不评"
    )
    parser.add_argument("--out", default="experiments/results/clip_adapter.csv")
    parser.add_argument("--val-out", default="", help="验证集选轮结果 CSV")
    parser.add_argument("--curve-out", default="", help="逐轮 val/test 曲线 CSV")
    parser.add_argument("--tag", default="clip_adapter")
    return parser.parse_args()


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def build_text_features(args, model, device):
    tokenizer = open_clip.get_tokenizer(args.model)
    prompts = [
        f"a photo of a {name.replace('_', ' ')}."
        for name in get_classes(args)
    ]
    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)
        feats = model.encode_text(tokens)
        feats = F.normalize(feats, dim=-1)
    return feats


def evaluate(adapter, feats, labels, text_feats, scale, alpha):
    adapter.eval()
    with torch.no_grad():
        adapted = F.normalize(feats + alpha * adapter(feats), dim=-1)
        logits = scale * adapted @ text_feats.t()
        proba = torch.softmax(logits, dim=1).cpu().numpy()
    return topk_accuracy(proba, labels.numpy())


def train_one_seed(
    args,
    seed,
    train_feats,
    train_labels,
    test_feats,
    test_labels,
    text_feats,
    scale,
    base_params,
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
    test_feats = test_feats.to(device)
    val_feats = None if val_idx is None else train_feats[val_idx].to(device)
    val_labels = None if val_idx is None else train_labels[val_idx]

    adapter = CLIPAdapter(feats.size(1), args.bottleneck).to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.lr, weight_decay=1e-4
    )

    n_train = len(idx)
    best_top1, best_top5, best_epoch = -1.0, 0.0, 0
    best_val_top1, best_val_top5 = -1.0, 0.0
    best_state = None
    curve_rows = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        adapter.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, args.batch_size):
            batch_idx = perm[i : i + args.batch_size]
            adapted = F.normalize(
                feats[batch_idx] + args.alpha * adapter(feats[batch_idx]),
                dim=-1,
            )
            logits = scale * adapted @ text_feats.t()
            loss = F.cross_entropy(logits, labels[batch_idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            adapted = F.normalize(feats + args.alpha * adapter(feats), dim=-1)
            logits = scale * adapted @ text_feats.t()
            train_loss = F.cross_entropy(logits, labels).item()
            train_acc = (logits.argmax(dim=1) == labels).float().mean().item()
        print(
            f"  epoch {epoch:02d}/{args.epochs} "
            f"loss={train_loss:.4f} train_acc={train_acc:.4f}"
        )

        if args.eval_every and epoch % args.eval_every == 0:
            top1_eval, top5_eval = evaluate(
                adapter, test_feats, test_labels, text_feats, scale, args.alpha
            )
            if val_feats is not None:
                val_top1, val_top5 = evaluate(
                    adapter, val_feats, val_labels, text_feats, scale, args.alpha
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
                    best_state = {
                        k: v.detach().clone() for k, v in adapter.state_dict().items()
                    }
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
        # 只评一次完整测试集，用 val 选出的那份适配器权重
        adapter.load_state_dict(best_state)
        top1, top5 = evaluate(
            adapter, test_feats, test_labels, text_feats, scale, args.alpha
        )
        best_top1, best_top5 = top1, top5
        print(
            f"  val-selected epoch={best_epoch} test Top-1={top1:.4f} Top-5={top5:.4f}"
        )
    else:
        top1, top5 = evaluate(
            adapter, test_feats, test_labels, text_feats, scale, args.alpha
        )
        if top1 > best_top1:
            best_top1, best_top5, best_epoch = top1, top5, args.epochs

    n_params = sum(p.numel() for p in adapter.parameters())
    total_params = base_params + n_params

    print(
        f"seed={seed} Top-1={top1:.4f} Top-5={top5:.4f} "
        f"train={train_time:.1f}s params={n_params}"
    )

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "dataset": getattr(args, "dataset", "cifar100"),
        "method": args.tag,
        "shots": args.shots,
        "seed": seed,
        "r": "-",
        "alpha": args.alpha,
        "targets": "visual_adapter",
        "epochs": args.epochs,
        "limit_test": 0,
        "lr": args.lr,
        "optimizer": "adamw",
        "head_lr": "-",
        "head_init": "text",
        "freeze_head": True,
        "normalize": True,
        "head_scale": f"{scale:.2f}",
        "n_train": n_train,
        "trainable_params": n_params,
        "trainable_ratio": f"{n_params / total_params:.6f}",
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

    text_feats = build_text_features(args, model, device)
    train_feats, train_labels, _ = get_features(args, "train", model, preprocess, device)
    test_feats, test_labels, _ = get_features(args, "test", model, preprocess, device)
    scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
    base_params = sum(p.numel() for p in model.parameters())

    print(
        f"CLIP-Adapter: bottleneck={args.bottleneck} alpha={args.alpha} "
        f"lr={args.lr} epochs={args.epochs} scale={scale:.2f}"
    )

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.val_shots > 0 and args.eval_every == 0:
        raise SystemExit("--val-shots 需要配合 --eval-every > 0 才能按验证集选 epoch")
    for seed in seeds:
        # 每个 seed 跑完立即落盘，长任务中断不丢结果
        row, val_row = train_one_seed(
            args,
            seed,
            train_feats,
            train_labels,
            test_feats,
            test_labels,
            text_feats,
            scale,
            base_params,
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
