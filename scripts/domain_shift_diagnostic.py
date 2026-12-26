"""域偏移下的诊断量：CIFAR-100-C 上的 zero-shot vs 16-shot NCM。

论文的诊断量是「zero-shot Top-1 vs 16 张/类的 NCM」这对数，它预测哪个分类头更好。
本脚本检验它在分布偏移下是否仍可用：适配数据保持干净（16 shot/类，5 个划分），
测试集换成 CIFAR-100-C 的腐蚀集（官方 15 种 × 5 档，见 prepare_cifar100_c.py）。

两种分类器都 training-free：
- zero-shot：CLIP 文本原型（`a photo of a {class}.`）；
- NCM：干净 16-shot 类均值，每个 seed 一套划分（与 diagnostic_shots.py 同口径）。

输出 `experiments/results/domain_shift_diagnostic.csv`，每个 (corruption, severity)
一行，`delta = ncm_top1 - zero_shot_top1`。

用法：
    python scripts/domain_shift_diagnostic.py                       # 全部 _s* 目录，每集前 2000 张
    python scripts/domain_shift_diagnostic.py --severities 5 --limit 0   # 只用第 5 档、全量 10k
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_linear_probe import CIFAR100Parquet, get_classes, few_shot_split_indices  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
SHOTS = 16
TRAIN_CACHE = ROOT / "experiments/features/cifar100_train_ViT-B-32.pt"


def normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def accuracy(scores, labels):
    return (scores.argmax(dim=1) == labels).float().mean().item()


def extract(model, dataset, preprocess, device, limit=0):
    dataset.transform = preprocess
    # CIFAR-100/-C 的测试集按类顺序排列（每类 100 张），直接取前 N 张只会覆盖
    # 前 N/100 个类。等距抽样让每个类被抽到的张数相同，保证与 100 类口径可比。
    if 0 < limit < len(dataset):
        indices = np.linspace(0, len(dataset) - 1, limit).astype(int).tolist()
    else:
        indices = list(range(len(dataset)))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=128,
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    feats, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            z = model.encode_image(images.to(device, non_blocking=True))
            feats.append(normalize(z).float().cpu())
            labels.append(targets)
    return torch.cat(feats), torch.cat(labels)


def ncm_means(train_feats, train_labels, n_classes, seed):
    idx, _ = few_shot_split_indices(train_labels, SHOTS, 16, seed)
    idx = torch.as_tensor(idx)
    sub_feats, sub_labels = train_feats[idx], train_labels[idx]
    means = torch.zeros(n_classes, sub_feats.size(1))
    for c in range(n_classes):
        means[c] = sub_feats[sub_labels == c].mean(dim=0)
    return normalize(means)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--root", default="data/cifar100_c")
    parser.add_argument("--severities", default="1,2,3,4,5")
    parser.add_argument("--limit", type=int, default=2000, help="每个腐蚀集取的图片数，0 = 全量")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default="experiments/results/domain_shift_diagnostic.csv")
    args = parser.parse_args()

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=str(ROOT / args.pretrained), device=args.device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)
    classes = get_classes(argparse.Namespace(classes_json=""))
    prompts = [f"a photo of a {c.replace('_', ' ')}." for c in classes]
    with torch.no_grad():
        text_feats = normalize(model.encode_text(tokenizer(prompts).to(args.device)).cpu())

    cache = torch.load(TRAIN_CACHE, map_location="cpu")
    train_feats, train_labels = cache["feats"], cache["labels"]
    means = [ncm_means(train_feats, train_labels, len(classes), s) for s in SEEDS]

    targets = [("clean", 0, ROOT / "data/cifar100")]
    for sev in [int(s) for s in args.severities.split(",") if s.strip()]:
        for d in sorted((ROOT / args.root).glob(f"*_s{sev}")):
            targets.append((d.name.rsplit("_s", 1)[0], sev, d))

    rows = []
    for name, sev, d in targets:
        ds = CIFAR100Parquet(d / "test.parquet", None)
        feats, labels = extract(model, ds, preprocess, args.device, args.limit)
        zs = accuracy(feats @ text_feats.t(), labels) * 100
        ncm_seeds = [accuracy(feats @ m.t(), labels) * 100 for m in means]
        ncm = float(np.mean(ncm_seeds))
        rows.append(
            {
                "model": args.model,
                "corruption": name,
                "severity": sev,
                "n_eval": int(labels.numel()),
                "zero_shot_top1": round(zs, 2),
                "ncm_top1": round(ncm, 2),
                "ncm_std": round(float(np.std(ncm_seeds)), 2),
                "delta": round(ncm - zs, 2),
            }
        )
        print(
            f"{name:20s} s{sev} n={labels.numel():5d} "
            f"zero-shot={zs:5.2f} NCM={ncm:5.2f} delta={ncm - zs:+6.2f}",
            flush=True,
        )

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
