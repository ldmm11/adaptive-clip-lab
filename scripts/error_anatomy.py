"""逐类误差解剖：文本原型（zero-shot）与 16-shot 类均值（NCM）在哪一类上分歧最大。

动机：§4.7 发现「16 张图的类均值能否打败类名」才是判别量。本脚本把这个量拆到类级别，
检验类名的失效是集中在近似重名的类（文本最近邻相似度高）上，还是普遍存在。

做法（只用缓存特征，不训练）：
1. 文本原型 T：类名按 `a photo of a {class}.` 编码、L2 归一化；
2. 图像类均值 M：16-shot 训练子集（与主实验同一划分）按类求均值，5 seeds 取平均；
3. 对每个类 c 统计测试集上的 zero-shot 准确率与 NCM 准确率，以及 T_c 的最近邻相似度；
4. 汇总：类级差值 Δ = NCM − zero-shot 与文本最近邻相似度的 Spearman 相关；
   并把类按最近邻相似度分「高歧义（前 10%）」与「其余」两组比较平均 Δ。

用法：
    python scripts/error_anatomy.py
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
from scipy.stats import spearmanr

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_linear_probe import few_shot_split_indices, get_classes, get_features  # noqa: E402

DATASETS = [
    ("cifar100", "data/cifar100", ""),
    ("flowers102", "data/flowers102", "data/flowers102/classes.json"),
    ("dtd", "data/dtd", "data/dtd/classes.json"),
]
SEEDS = [0, 1, 2, 3, 4]


def normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def per_class_accuracy(scores, labels, n_classes):
    pred = scores.argmax(dim=1)
    acc = torch.zeros(n_classes)
    for c in range(n_classes):
        mask = labels == c
        if mask.any():
            acc[c] = (pred[mask] == c).float().mean()
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--val-shots", type=int, default=16)
    parser.add_argument("--out", default="experiments/results/error_anatomy.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=str(ROOT / args.pretrained), device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)

    rows = []
    summary = []
    scatter = {}
    for dataset, data_root, classes_json in DATASETS:
        ds_args = argparse.Namespace(
            dataset=dataset,
            model=args.model,
            data_root=str(ROOT / data_root),
            classes_json=str(ROOT / classes_json) if classes_json else "",
            batch_size=128,
        )
        classes = get_classes(ds_args)
        n_classes = len(classes)
        train_feats, train_labels, _ = get_features(ds_args, "train", model, preprocess, device)
        test_feats, test_labels, _ = get_features(ds_args, "test", model, preprocess, device)

        prompts = [f"a photo of a {c.replace('_', ' ')}." for c in classes]
        with torch.no_grad():
            text_feats = normalize(model.encode_text(tokenizer(prompts).to(device)).cpu())
        sim_text = text_feats @ text_feats.t()
        sim_text.fill_diagonal_(float("-inf"))
        text_nn = sim_text.max(dim=1).values

        zs_acc = per_class_accuracy(test_feats @ text_feats.t(), test_labels, n_classes)

        ncm_accs = []
        for seed in SEEDS:
            train_idx, _ = few_shot_split_indices(train_labels, args.shots, args.val_shots, seed)
            idx = torch.as_tensor(train_idx)
            sub_feats, sub_labels = train_feats[idx], train_labels[idx]
            means = torch.zeros(n_classes, sub_feats.size(1))
            for c in range(n_classes):
                mask = sub_labels == c
                means[c] = sub_feats[mask].mean(dim=0)
            means = normalize(means)
            ncm_accs.append(per_class_accuracy(test_feats @ means.t(), test_labels, n_classes))
        ncm_acc = torch.stack(ncm_accs).mean(dim=0)
        delta = ncm_acc - zs_acc

        rho, p_val = spearmanr(text_nn.numpy(), delta.numpy())
        thresh = float(torch.quantile(text_nn, 0.9))
        high = text_nn >= thresh
        summary.append(
            {
                "dataset": dataset,
                "n_classes": n_classes,
                "mean_zs_acc": round(zs_acc.mean().item() * 100, 2),
                "mean_ncm_acc": round(ncm_acc.mean().item() * 100, 2),
                "mean_delta": round(delta.mean().item() * 100, 2),
                "spearman_rho": round(float(rho), 3),
                "spearman_p": round(float(p_val), 2),
                "ambiguity_threshold": round(thresh, 4),
                "n_high_ambiguity": int(high.sum().item()),
                "mean_delta_high": round(delta[high].mean().item() * 100, 2),
                "mean_delta_rest": round(delta[~high].mean().item() * 100, 2),
            }
        )
        s = summary[-1]
        print(
            f"{dataset}: zs={s['mean_zs_acc']} ncm={s['mean_ncm_acc']} Δ={s['mean_delta']} "
            f"rho(Δ, text_nn)={s['spearman_rho']} (p={s['spearman_p']}) | "
            f"高歧义 {s['n_high_ambiguity']} 类 Δ={s['mean_delta_high']} vs 其余 Δ={s['mean_delta_rest']}"
        )

        order = torch.argsort(delta, descending=True)
        scatter[dataset] = {
            "text_nn": text_nn.numpy(),
            "delta": delta.numpy() * 100,
            "names": [c.replace("_", " ") for c in classes],
            "top_idx": order[:3].tolist(),
            "rho": float(rho),
        }
        for rank, c in enumerate(order.tolist(), 1):
            rows.append(
                {
                    "dataset": dataset,
                    "class": classes[c].replace("_", " "),
                    "zs_acc": round(zs_acc[c].item() * 100, 2),
                    "ncm_acc": round(ncm_acc[c].item() * 100, 2),
                    "delta_ncm_minus_zs": round(delta[c].item() * 100, 2),
                    "text_nn_sim": round(text_nn[c].item(), 4),
                    "delta_rank": rank,
                }
            )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {out_path}")

    summary_path = ROOT / "experiments/results/error_anatomy_summary.md"
    lines = [
        "# 逐类误差解剖（zero-shot 文本原型 vs 16-shot 类均值）",
        "",
        "| 数据集 | 类数 | 平均 zero-shot | 平均 NCM | 平均 Δ | ρ(Δ, 文本最近邻相似度) | 高歧义类数 | 高歧义 Δ | 其余 Δ |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['dataset']} | {s['n_classes']} | {s['mean_zs_acc']} | {s['mean_ncm_acc']} | "
            f"{s['mean_delta']} | {s['spearman_rho']} (p={s['spearman_p']}) | {s['n_high_ambiguity']} | "
            f"{s['mean_delta_high']} | {s['mean_delta_rest']} |"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {summary_path}")

    summary_csv = ROOT / "experiments/results/error_anatomy_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved: {summary_csv}")

    fig, axes = plt.subplots(1, len(scatter), figsize=(5.2 * len(scatter), 4.0), sharey=True)
    for ax, (dataset, data) in zip(axes, scatter.items()):
        ax.scatter(data["text_nn"], data["delta"], s=22, alpha=0.75)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
        for k, i in enumerate(data["top_idx"]):
            ax.annotate(
                data["names"][i],
                (data["text_nn"][i], data["delta"][i]),
                textcoords="offset points",
                xytext=(5, 5) if k % 2 == 0 else (-8, -11),
                ha="left" if k % 2 == 0 else "right",
                fontsize=7.5,
            )
        ax.set_title(f"{dataset}  (Spearman rho={data['rho']:.2f})")
        ax.set_xlabel("Text nearest-neighbour similarity of the class name")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("NCM − zero-shot per class (points)")
    axes[0].set_ylim(-25, 112)
    fig.tight_layout()
    fig_dir = ROOT / "reports/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"error_anatomy.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fig_dir / 'error_anatomy.png'}")


if __name__ == "__main__":
    main()
