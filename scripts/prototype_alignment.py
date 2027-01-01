"""文本原型与图像原型的对齐诊断。

回答 §4.7 的机制问题：语言先验在粗粒度上有效、细粒度上失效，是因为「文本原型太挤」
还是因为「图像特征本身已经比文本原型更可分」？

做法（不训练，只用缓存的冻结特征）：
1. 文本原型 T：把类名按 `a photo of a {class}.` 编码并 L2 归一化；
2. 图像原型 M：用 16-shot 训练子集（与主实验同一划分，5 seeds）按类求均值后归一化；
3. 比较两者的 Top-1：zero-shot（T）与最近类均值 NCM（M）；
4. 度量对齐：mean_c cos(T_c, M_c)；以及 T、M 各自的最近邻余弦相似度。

若 NCM 远高于 zero-shot，说明图像特征已经可分、瓶颈在文本原型；
若两者接近，说明瓶颈在特征/样本量，语言先验反而是免费的先验。

用法：
    python scripts/prototype_alignment.py
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_linear_probe import few_shot_split_indices, get_classes, get_features  # noqa: E402

DATASETS = [
    ("cifar100", "data/cifar100", ""),
    ("flowers102", "data/flowers102", "data/flowers102/classes.json"),
    ("dtd", "data/dtd", "data/dtd/classes.json"),
    ("cars", "data/cars", "data/cars/classes.json"),
]
SEEDS = [0, 1, 2, 3, 4]


def normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def nn_similarity(mat):
    """类均值/原型矩阵的最近邻余弦相似度（排除自身）。"""
    sim = mat @ mat.t()
    sim.fill_diagonal_(float("-inf"))
    return sim.max(dim=1).values


def accuracy(scores, labels):
    return (scores.argmax(dim=1) == labels).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--val-shots", type=int, default=16)
    parser.add_argument("--out", default="experiments/results/prototype_alignment.csv")
    parser.add_argument(
        "--datasets",
        default="cifar100,flowers102,dtd",
        help="要跑的数据集（逗号分隔）；默认是论文现用的三个，加 cars 需显式指定",
    )
    args = parser.parse_args()
    wanted = [s.strip() for s in args.datasets.split(",") if s.strip()]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=str(ROOT / args.pretrained), device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)

    rows = []
    for dataset, data_root, classes_json in DATASETS:
        if dataset not in wanted:
            continue
        ds_args = argparse.Namespace(
            dataset=dataset,
            model=args.model,
            data_root=str(ROOT / data_root),
            classes_json=str(ROOT / classes_json) if classes_json else "",
            batch_size=128,
        )
        classes = get_classes(ds_args)
        train_feats, train_labels, _ = get_features(ds_args, "train", model, preprocess, device)
        test_feats, test_labels, _ = get_features(ds_args, "test", model, preprocess, device)

        prompts = [f"a photo of a {c.replace('_', ' ')}." for c in classes]
        with torch.no_grad():
            text_feats = normalize(model.encode_text(tokenizer(prompts).to(device)).cpu())
        text_sim_nn = nn_similarity(text_feats)

        zero_shot = accuracy(test_feats @ text_feats.t(), test_labels)

        ncm_runs, align_runs, image_nn_runs = [], [], []
        for seed in SEEDS:
            train_idx, _ = few_shot_split_indices(train_labels, args.shots, args.val_shots, seed)
            idx = torch.as_tensor(train_idx)
            sub_feats, sub_labels = train_feats[idx], train_labels[idx]
            n_classes = len(classes)
            means = torch.zeros(n_classes, sub_feats.size(1))
            for c in range(n_classes):
                mask = sub_labels == c
                means[c] = sub_feats[mask].mean(dim=0)
            means = normalize(means)

            ncm_runs.append(accuracy(test_feats @ means.t(), test_labels))
            align_runs.append((text_feats * means).sum(dim=1).mean().item())
            image_nn_runs.append(nn_similarity(means).mean().item())

        rows.append(
            {
                "model": args.model,
                "dataset": dataset,
                "n_classes": len(classes),
                "zero_shot_top1": round(zero_shot * 100, 2),
                "ncm_top1": round(float(np.mean(ncm_runs)) * 100, 2),
                "ncm_std": round(float(np.std(ncm_runs)) * 100, 2),
                "text_image_alignment": round(float(np.mean(align_runs)), 4),
                "text_nn_sim": round(text_sim_nn.mean().item(), 4),
                "image_nn_sim": round(float(np.mean(image_nn_runs)), 4),
            }
        )
        r = rows[-1]
        print(
            f"{dataset}: C={r['n_classes']} zero-shot={r['zero_shot_top1']} "
            f"NCM={r['ncm_top1']}±{r['ncm_std']} align={r['text_image_alignment']} "
            f"text_nn={r['text_nn_sim']} image_nn={r['image_nn_sim']}"
        )

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
