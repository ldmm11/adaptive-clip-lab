"""文本原型可分性诊断：比较 CIFAR-100 与 Flowers102 的类名在 CLIP 文本空间里的可分性。

动机：论文把「粗粒度上语言先验有用、细粒度上失效」解释为文本原型的可分性差异
（§4.7 假设 1、§5.1 诊断）。这个脚本把该假设变成一个可测的量：把类名按
`a photo of a {class}.` 编码后做 L2 归一化，统计余弦相似度矩阵。

指标（矩阵 C×C，对角为 1）：
- mean_offdiag：所有非对角元素的均值，越大说明文本原型整体越挤；
- nn_sim：每个类的最近邻类别的相似度，再对类别取均值；
- margin：1 − nn_sim，即“最近邻留出的余量”；
- frac_nn_gt_0.9：最近邻相似度 > 0.9 的类所占比例（强歧义）。

用法：
    python scripts/text_separability.py
    python scripts/text_separability.py --out experiments/results/text_separability.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import open_clip
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_linear_probe import get_classes  # noqa: E402

DATASETS = [
    ("cifar100", ""),
    ("flowers102", "data/flowers102/classes.json"),
    ("dtd", "data/dtd/classes.json"),
    ("cars", "data/cars/classes.json"),
]


def encode_prototypes(model, tokenizer, classes, device):
    prompts = [f"a photo of a {name.replace('_', ' ')}." for name in classes]
    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return feats


def similarity_stats(sim):
    n = sim.size(0)
    off = sim.clone()
    off.fill_diagonal_(float("-inf"))
    nn_vals, nn_idx = off.max(dim=1)
    mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    off_vals = sim[mask]
    return {
        "mean_offdiag": off_vals.mean().item(),
        "std_offdiag": off_vals.std().item(),
        "mean_nn_sim": nn_vals.mean().item(),
        "max_nn_sim": nn_vals.max().item(),
        "mean_margin": (1.0 - nn_vals).mean().item(),
        "frac_nn_gt_0.9": (nn_vals > 0.9).float().mean().item(),
        "nn_vals": nn_vals.cpu(),
        "nn_idx": nn_idx.cpu(),
    }


def top_pairs(sim, classes, k=5):
    n = sim.size(0)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((sim[i, j].item(), i, j))
    pairs.sort(reverse=True)
    return [
        (f"{classes[i].replace('_', ' ')} ~ {classes[j].replace('_', ' ')}", s)
        for s, i, j in pairs[:k]
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--out", default="experiments/results/text_separability.csv")
    parser.add_argument(
        "--datasets",
        default="cifar100,flowers102,dtd",
        help="要跑的数据集（逗号分隔）；默认是论文现用的三个，加 cars 需显式指定",
    )
    args = parser.parse_args()
    wanted = [s.strip() for s in args.datasets.split(",") if s.strip()]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms(
        args.model, pretrained=str(ROOT / args.pretrained), device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)

    rows, details = [], {}
    for dataset, classes_json in DATASETS:
        if dataset not in wanted:
            continue
        ns = argparse.Namespace(classes_json=classes_json)
        classes = get_classes(ns)
        feats = encode_prototypes(model, tokenizer, classes, device)
        sim = feats @ feats.t()
        stats = similarity_stats(sim)
        rows.append(
            {
                "model": args.model,
                "dataset": dataset,
                "n_classes": len(classes),
                "mean_offdiag_sim": round(stats["mean_offdiag"], 4),
                "std_offdiag_sim": round(stats["std_offdiag"], 4),
                "mean_nn_sim": round(stats["mean_nn_sim"], 4),
                "max_nn_sim": round(stats["max_nn_sim"], 4),
                "mean_margin": round(stats["mean_margin"], 4),
                "frac_nn_gt_0.9": round(stats["frac_nn_gt_0.9"], 4),
            }
        )
        details[dataset] = top_pairs(sim, classes)
        print(f"{dataset}: C={len(classes)} " + ", ".join(
            f"{k}={v:.4f}" for k, v in rows[-1].items() if isinstance(v, float)
        ))
        for name, s in details[dataset]:
            print(f"    {s:.4f}  {name}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {out_path}")

    summary = out_path.with_suffix(".md")
    lines = ["# 文本原型可分性诊断", "", f"- 模型：{args.model}",
             "- 提示：`a photo of a {class}.`，文本特征 L2 归一化后算余弦相似度", ""]
    lines.append("| 数据集 | 类别数 | 非对角均值 | 最近邻均值 | 最大最近邻 | 余量 | 最近邻 > 0.9 比例 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['n_classes']} | {r['mean_offdiag_sim']:.4f} | "
            f"{r['mean_nn_sim']:.4f} | {r['max_nn_sim']:.4f} | {r['mean_margin']:.4f} | "
            f"{r['frac_nn_gt_0.9']:.2%} |"
        )
    for dataset, pairs in details.items():
        lines += ["", f"## {dataset} 最相似的 5 对类名", ""]
        lines += [f"- `{name}`：{s:.4f}" for name, s in pairs]
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {summary}")


if __name__ == "__main__":
    main()
