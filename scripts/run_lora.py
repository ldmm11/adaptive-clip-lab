"""LoRA fine-tuning of the CLIP visual tower for CIFAR-100 few-shot.

W1 默认设置：
- 冻结 CLIP 全部参数；
- 只在视觉塔的 out_proj / mlp.c_fc / mlp.c_proj 注入 LoRA；
- 训练一个线性分类头（和 linear probe 同协议，便于公平比较）；
- 16-shot，3 seeds，报 Top-1/Top-5、可训练参数、训练时间、延迟、显存。

用法：
    python scripts/run_lora.py --shots 16 --seeds 0,1,2 --epochs 30
    python scripts/run_lora.py --shots 16 --epochs 1 --limit-test 500   # 冒烟测试
"""

import argparse
import csv
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

# 复用 linear probe 的数据加载、few-shot 采样和评测函数
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_linear_probe import (  # noqa: E402
    CIFAR100Parquet,
    few_shot_indices,
    few_shot_split_indices,
    get_classes,
    topk_accuracy,
)

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


class LoRALinear(nn.Module):
    """冻结的 nn.Linear + 低秩更新：y = W x + (alpha/r) B A x。"""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.scaling = alpha / r
        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(r, base.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, r, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        lora = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + self.scaling * lora

    # open_clip 的文本塔会用 mlp.c_fc.weight.dtype 推断 autocast 的 cast dtype，
    # 包成 LoRALinear 后要显式转发 weight / bias，否则 encode_text 会 AttributeError。
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias


class CosineHead(nn.Module):
    """用文本原型初始化的余弦分类头，scale 对齐 zero-shot 的 100.0。"""

    def __init__(self, text_feats, scale=100.0):
        super().__init__()
        self.weight = nn.Parameter(text_feats.clone())
        self.bias = nn.Parameter(torch.zeros(text_feats.size(0)))
        self.register_buffer("scale", torch.tensor(float(scale)))

    def forward(self, feats):
        feats = F.normalize(feats, dim=-1)
        weight = F.normalize(self.weight, dim=-1)
        return self.scale * (feats @ weight.t()) + self.bias


class DynamicTextHead(nn.Module):
    """文本原型头，每次前向都从「当前」文本塔重新计算原型。

    一旦文本塔可训练（注入了 LoRA），原型就不再是常量，不能在训练开始前算好缓存——
    那是冻结文本塔才成立的做法。模型用 object.__setattr__ 挂成普通属性，否则
    nn.Module 会把它注册成子模块，head.parameters() 会把整个 CLIP 重复算一遍。
    """

    def __init__(self, model, tokens, scale=100.0):
        super().__init__()
        object.__setattr__(self, "_model", model)
        self.register_buffer("tokens", tokens)
        self.register_buffer("scale", torch.tensor(float(scale)))

    def forward(self, feats):
        text_feats = F.normalize(self._model.encode_text(self.tokens), dim=-1)
        return self.scale * (F.normalize(feats, dim=-1) @ text_feats.t())


def inject_lora(module, targets, r, alpha, dropout, prefix=""):
    """递归把名字在 targets 里的 nn.Linear 换成 LoRALinear，返回替换数量。"""
    replaced = 0
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r, alpha, dropout))
            replaced += 1
        else:
            replaced += inject_lora(child, targets, r, alpha, dropout, full_name)
    return replaced


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args, device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained, device=device
    )
    model.eval()

    # 先冻结全部参数，再注入 LoRA；只有 LoRA 参数 requires_grad=True
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    if not getattr(args, "no_visual_lora", False):
        replaced = inject_lora(
            model.visual, set(args.targets), args.r, args.alpha, args.dropout
        )
        print(f"Injected LoRA into {replaced} visual linear layers: {args.targets}")
    model.to(device)
    if getattr(args, "text_lora", False):
        text_replaced = inject_lora(
            model.transformer, set(args.targets), args.r, args.alpha, args.dropout
        )
        print(f"Injected LoRA into {text_replaced} text-tower linear layers")
    return model, preprocess


def count_params(module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def append_csv(path, rows):
    """把一组 dict 追加到 CSV；文件不存在时写表头。"""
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


def encode_image_normalized(model, images):
    """和 linear probe 对齐：先 L2 归一化，再进线性头。"""
    feats = model.encode_image(images)
    return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def build_head(args, model, device):
    embed_dim = getattr(model.visual, "output_dim", None)
    if embed_dim is None:
        embed_dim = model.text_projection.shape[1]

    classes = get_classes(args)
    if args.head_init == "random":
        return nn.Linear(embed_dim, len(classes)).to(device)

    # 用 CLIP 文本塔生成类原型，初始 logits 等价于 zero-shot
    tokenizer = open_clip.get_tokenizer(args.model)
    prompts = [
        f"a photo of a {name.replace('_', ' ')}."
        for name in classes
    ]
    if getattr(args, "text_lora", False):
        # 文本塔可训练：原型每次前向重算，头本身不持有权重（等价于「文本头冻结」）
        tokens = tokenizer(prompts).to(device)
        return DynamicTextHead(model, tokens, scale=args.head_scale).to(device)

    with torch.no_grad():
        text_feats = model.encode_text(tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    head = CosineHead(text_feats, scale=args.head_scale).to(device)
    if args.freeze_head:
        for p in head.parameters():
            p.requires_grad = False
    return head


def evaluate(model, head, loader, device, limit=0):
    model.eval()
    head.eval()
    logits_all, labels_all = [], []
    seen = 0
    start = time.time()
    with torch.inference_mode():
        for images, labels in loader:
            if limit and seen >= limit:
                break
            images = images.to(device, non_blocking=True)
            feats = encode_image_normalized(model, images)
            logits = head(feats)
            logits_all.append(logits.float().cpu())
            labels_all.append(labels)
            seen += labels.size(0)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start

    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    proba = torch.softmax(logits, dim=1).numpy()
    top1, top5 = topk_accuracy(proba, labels.numpy())
    latency_ms = elapsed / len(labels) * 1000
    return top1, top5, latency_ms, len(labels)


def snapshot(model, head, names=None):
    """只保存可训练参数（LoRA + 头）；CLIP 主干是冻结的，不需要复制。

    `names` 用于交替训练：某个阶段被临时冻住的 LoRA 参数也要一起存，
    否则 restore 会把那一半权重留成最后一轮的状态。
    """
    lora = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad or (names is not None and name in names)
    }
    head_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    return lora, head_state


def restore(model, head, snap):
    lora, head_state = snap
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in lora:
                p.copy_(lora[name])
    head.load_state_dict(head_state)


def train_one_seed(args, seed, train_ds, test_ds, device):
    set_seed(seed)
    model, preprocess = build_model(args, device)

    # 训练和测试都用 CLIP 官方 preprocess，保证和 zero-shot / linear probe 同协议
    train_ds.transform = preprocess
    test_ds.transform = preprocess

    train_labels = torch.tensor(
        train_ds.df["fine_label"].to_numpy(), dtype=torch.long
    )
    if args.val_shots > 0:
        # 每类 shots 张训练 + val_shots 张验证，两份不重叠
        indices, val_indices = few_shot_split_indices(
            train_labels, args.shots, args.val_shots, seed
        )
    else:
        indices = few_shot_indices(train_labels, args.shots, seed)
        val_indices = None
    train_subset = Subset(train_ds, indices.tolist())
    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    val_loader = None
    if val_indices is not None and len(val_indices) > 0:
        val_loader = DataLoader(
            Subset(train_ds, val_indices.tolist()),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )

    # test 集沿用同一个 preprocess；CIFAR100Parquet 的 transform 可以直接替换
    test_ds.transform = preprocess
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    # 画曲线用的测试子集：只在训练过程中看趋势，最终精度仍用完整测试集
    curve_test_loader = test_loader
    curve_test_limit = args.limit_test
    if val_loader is not None and args.curve_test_limit > 0:
        rng = np.random.default_rng(args.curve_test_seed)
        pool = rng.permutation(len(test_ds))[: args.curve_test_limit]
        curve_test_loader = DataLoader(
            Subset(test_ds, np.sort(pool).tolist()),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )
        curve_test_limit = 0  # 子集已经在 Subset 里截断，evaluate 不再额外限制

    head = build_head(args, model, device)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    param_groups = [{"params": lora_params, "lr": args.lr}]
    if head_params:
        param_groups.append({"params": head_params, "lr": args.head_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.wd)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 交替训练：记下全部 LoRA 参数名（快照要用），之后每轮按阶段开关 requires_grad
    lora_names = {n for n, p in model.named_parameters() if p.requires_grad}
    alt = args.alternate_epochs
    active_text = None  # None = 不分阶段

    print(
        f"\nseed={seed} n_train={len(indices)} "
        f"n_val={0 if val_indices is None else len(val_indices)} "
        f"lora_params={sum(p.numel() for p in lora_params)} "
        f"head_params={sum(p.numel() for p in head.parameters())} "
        f"head_trainable={sum(p.numel() for p in head.parameters() if p.requires_grad)}"
    )
    if alt:
        print(f"  alternate: 前 {alt} 轮只训视觉塔 LoRA，其余轮只训文本塔 LoRA")

    if args.eval_init:
        top1_init, top5_init, _, _ = evaluate(
            model, head, test_loader, device, limit=args.limit_test
        )
        print(f"  init: Top-1={top1_init:.4f} Top-5={top5_init:.4f}")

    best_top1, best_top5, best_epoch = -1.0, 0.0, 0
    best_val_top1, best_val_top5 = -1.0, 0.0
    best_snapshot = None
    curve_rows = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start_train = time.time()
    for epoch in range(1, args.epochs + 1):
        if alt:
            phase_text = epoch > alt
            if phase_text != active_text:
                active_text = phase_text
                for name, p in model.named_parameters():
                    if name in lora_names:
                        p.requires_grad = (
                            name.startswith("transformer.")
                            if phase_text
                            else not name.startswith("transformer.")
                        )
                # 换阶段时必须清掉旧梯度，否则 optimizer 会拿上一阶段的 grad 继续更新
                optimizer.zero_grad(set_to_none=True)
                print(
                    f"  [phase] epoch {epoch}: train "
                    f"{'text' if phase_text else 'visual'} tower LoRA only"
                )
        model.train()
        head.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                feats = encode_image_normalized(model, images)
                logits = head(feats)
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        last_train_loss = total_loss / total
        last_train_acc = correct / total
        print(
            f"  epoch {epoch:02d}/{args.epochs} "
            f"loss={last_train_loss:.4f} train_acc={last_train_acc:.4f}"
        )
        if args.eval_every and epoch % args.eval_every == 0:
            top1_eval, top5_eval, _, _ = evaluate(
                model, head, curve_test_loader, device, limit=curve_test_limit
            )
            if val_loader is not None:
                val_top1, val_top5, _, _ = evaluate(model, head, val_loader, device)
            else:
                val_top1, val_top5 = float("nan"), float("nan")
            # 有 val 时按 val 选 epoch，避免用测试集调 epoch
            select_top1 = val_top1 if val_loader is not None else top1_eval
            msg = (
                f"    eval @ {epoch}: curve-test Top-1={top1_eval:.4f} "
                f"Top-5={top5_eval:.4f}"
            )
            if val_loader is not None:
                msg += f" | val Top-1={val_top1:.4f} Top-5={val_top5:.4f}"
            print(msg)
            if select_top1 > best_top1:
                best_epoch = epoch
                best_val_top1, best_val_top5 = val_top1, val_top5
                if val_loader is not None:
                    # 记下最优轮的权重，训练结束后再用完整测试集评一次
                    best_snapshot = snapshot(model, head, lora_names)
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
                    "test_limit": args.curve_test_limit if val_loader is not None else 0,
                    "val_top1": "" if val_loader is None else f"{val_top1:.4f}",
                    "val_top5": "" if val_loader is None else f"{val_top5:.4f}",
                    "train_loss": f"{last_train_loss:.4f}",
                    "train_acc": f"{last_train_acc:.4f}",
                }
            )
    train_time = time.time() - start_train

    curve_out = args.val_curve_out or args.curve_out
    if curve_out and curve_rows:
        append_csv(curve_out, curve_rows)

    if val_loader is None:
        # 没有 val：按测试集选 epoch（旧行为）
        top1, top5, latency_ms, n_eval = evaluate(
            model, head, test_loader, device, limit=args.limit_test
        )
        if top1 > best_top1:
            best_top1, best_top5, best_epoch = top1, top5, args.epochs
    else:
        # 有 val：只评一次完整测试集，用 val 选出的那份权重
        restore(model, head, best_snapshot)
        top1, top5, latency_ms, n_eval = evaluate(
            model, head, test_loader, device, limit=args.limit_test
        )
        best_top1, best_top5 = top1, top5
        print(
            f"  val-selected epoch={best_epoch} test Top-1={top1:.4f} "
            f"Top-5={top5:.4f}"
        )
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0
    )
    total_params, trainable_params = count_params(model)
    total_params += sum(p.numel() for p in head.parameters())
    trainable_params += sum(
        p.numel() for p in head.parameters() if p.requires_grad
    )

    print(
        f"seed={seed} Top-1={top1:.4f} Top-5={top5:.4f} "
        f"latency={latency_ms:.2f}ms/img peak_mem={peak_mem_mb:.0f}MB "
        f"train={train_time:.1f}s n_eval={n_eval}"
    )

    row = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "dataset": getattr(args, "dataset", "cifar100"),
        "method": args.tag,
        "shots": args.shots,
        "seed": seed,
        "r": args.r,
        "alpha": args.alpha,
        "targets": "+".join(args.targets),
        "epochs": args.epochs,
        "limit_test": args.limit_test,
        "lr": args.lr,
        "head_lr": args.head_lr,
        "head_init": args.head_init,
        "freeze_head": args.freeze_head,
        "normalize": True,
        "head_scale": args.head_scale,
        "n_train": len(indices),
        "trainable_params": trainable_params,
        "trainable_ratio": f"{trainable_params / total_params:.6f}",
        "top1": f"{top1:.4f}",
        "top5": f"{top5:.4f}",
        "best_top1": f"{best_top1:.4f}",
        "best_top5": f"{best_top5:.4f}",
        "best_epoch": best_epoch,
        "train_loss": f"{last_train_loss:.4f}",
        "train_acc": f"{last_train_acc:.4f}",
        "train_time_s": f"{train_time:.1f}",
        "latency_ms": f"{latency_ms:.2f}",
        "peak_mem_mb": f"{peak_mem_mb:.0f}",
    }

    val_row = None
    if val_loader is not None:
        val_row = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "model": args.model,
            "dataset": getattr(args, "dataset", "cifar100"),
            "method": args.tag,
            "shots": args.shots,
            "val_shots": args.val_shots,
            "seed": seed,
            "n_train": len(indices),
            "n_val": len(val_indices),
            "epochs": args.epochs,
            "select_metric": "val_top1",
            "best_epoch": best_epoch,
            "val_top1": f"{best_val_top1:.4f}",
            "val_top5": f"{best_val_top5:.4f}",
            "test_top1_at_best": f"{best_top1:.4f}",
            "test_top5_at_best": f"{best_top5:.4f}",
            "final_test_top1": f"{top1:.4f}",
            "final_test_top5": f"{top5:.4f}",
            "train_time_s": f"{train_time:.1f}",
        }

    del model, head
    if device == "cuda":
        torch.cuda.empty_cache()
    return row, val_row


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--data-root", default="data/cifar100")
    parser.add_argument("--dataset", default="cifar100")
    parser.add_argument("--classes-json", default="")
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument(
        "--val-shots",
        type=int,
        default=0,
        help="每类额外抽 N 张做验证集（与训练集不重叠）；0 表示不划分，按测试集选 epoch",
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=128,
        help="验证集/曲线评测的 batch size（只影响评测速度，最终测试集仍用 --batch-size）",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="LoRA 学习率")
    parser.add_argument("--head-lr", type=float, default=1e-2, help="分类头学习率")
    parser.add_argument(
        "--head-init",
        choices=["random", "text"],
        default="random",
        help="random = 随机线性头；text = 用 CLIP 文本原型初始化",
    )
    parser.add_argument(
        "--freeze-head", action="store_true", help="冻结分类头，只训练 LoRA"
    )
    parser.add_argument(
        "--text-lora",
        action="store_true",
        help="同时给文本塔注入 LoRA（此时文本原型每次前向重算，头不持有权重）",
    )
    parser.add_argument(
        "--no-visual-lora",
        action="store_true",
        help="不注入视觉 LoRA，只保留文本塔 LoRA（配合 --text-lora 做「只调文本塔」）",
    )
    parser.add_argument(
        "--alternate-epochs",
        type=int,
        default=0,
        help="交替训练：前 N 轮只训视觉塔 LoRA（文本塔冻结），其余轮只训文本塔 LoRA；"
        "0 表示不启用。需同时打开 --text-lora（两塔都注入，分类器用重算原型）",
    )
    parser.add_argument(
        "--head-scale", type=float, default=100.0, help="文本头的 logit scale"
    )
    parser.add_argument(
        "--eval-init", action="store_true", help="训练前评测一次初始模型"
    )
    parser.add_argument(
        "--eval-every", type=int, default=0, help="每 N 轮评测一次，0 表示只评最终"
    )
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["out_proj", "c_fc", "c_proj"],
        help="要注入 LoRA 的线性层名字",
    )
    parser.add_argument(
        "--limit-test", type=int, default=0, help="只评测前 N 张，0 表示全量"
    )
    parser.add_argument("--out", default="experiments/results/lora.csv")
    parser.add_argument(
        "--tag", default="lora", help="实验标签，写入 CSV 的 method 列"
    )
    parser.add_argument(
        "--curve-out", default="", help="逐轮 eval 曲线 CSV，配合 --eval-every 使用"
    )
    parser.add_argument(
        "--val-out",
        default="",
        help="验证集选 epoch 的结果 CSV（每 seed 一行，含 val 与对应 test）",
    )
    parser.add_argument(
        "--val-curve-out",
        default="",
        help="逐轮 val/test 曲线 CSV；不传则复用 --curve-out",
    )
    parser.add_argument(
        "--curve-test-limit",
        type=int,
        default=0,
        help="训练过程中画测试曲线只用前 N 张测试图；0 表示全量。最终精度始终用完整测试集",
    )
    parser.add_argument(
        "--curve-test-seed", type=int, default=12345, help="曲线测试子集的采样种子"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.val_shots > 0 and args.eval_every == 0:
        raise SystemExit("--val-shots 需要配合 --eval-every > 0 才能按验证集选 epoch")

    classes = get_classes(args)
    train_ds = CIFAR100Parquet(
        Path(args.data_root) / "train.parquet", transform=None, classes=classes
    )
    test_ds = CIFAR100Parquet(
        Path(args.data_root) / "test.parquet", transform=None, classes=classes
    )

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        # 每跑完一个 seed 就落盘，长任务被中断也不会丢掉前面的结果
        row, val_row = train_one_seed(args, seed, train_ds, test_ds, device)
        append_csv(out_path, [row])
        if val_row is not None and args.val_out:
            append_csv(args.val_out, [val_row])
    print(f"\nSaved: {out_path}")
    if args.val_out:
        print(f"Saved: {args.val_out}")


if __name__ == "__main__":
    main()
