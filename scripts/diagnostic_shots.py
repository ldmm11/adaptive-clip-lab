"""诊断量的样本量敏感性：NCM − zero-shot 随 shots 的变化（1/2/4/8/16）。

论文的诊断量用 16-shot NCM 与 zero-shot 比较。本脚本只读缓存特征（CPU 即可），
在同样 5 seeds 的少样本划分下，把 NCM 的 shots 从 1 扫到 16，看「符号」从多少
张图开始稳定。同时对同一划分拟合逻辑回归线性头（与 NCM 互为对照，检验结论
不依赖「类均值」这一具体分类器）。

用法：
    python scripts/diagnostic_shots.py
    python scripts/diagnostic_shots.py --datasets cars \
        --out experiments/results/diagnostic_shots_cars.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import warnings

import numpy as np
import open_clip
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_linear_probe import few_shot_split_indices, get_classes, get_features  # noqa: E402

DATASETS = [
    ("cifar100", "data/cifar100", ""),
    ("flowers102", "data/flowers102", "data/flowers102/classes.json"),
    ("dtd", "data/dtd", "data/dtd/classes.json"),
    ("cars", "data/cars", "data/cars/classes.json"),
]
SHOTS = [1, 2, 4, 8, 16]
SEEDS = [0, 1, 2, 3, 4]


def normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def accuracy(scores, labels):
    return (scores.argmax(dim=1) == labels).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="weights/open_clip_pytorch_model.bin")
    parser.add_argument(
        "--datasets",
        default="cifar100,flowers102,dtd",
        help="要跑的数据集（逗号分隔）；默认是论文现用的三个，加 cars 需显式指定",
    )
    parser.add_argument("--out", default="experiments/results/diagnostic_shots.csv")
    args = parser.parse_args()
    wanted = [s.strip() for s in args.datasets.split(",") if s.strip()]

    # 只需文本编码器，且另一会话可能正占用 GPU，这里固定在 CPU 上跑。
    device = "cpu"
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
        zero_shot = accuracy(test_feats @ text_feats.t(), test_labels) * 100

        for shots in SHOTS:
            for seed in SEEDS:
                train_idx, _ = few_shot_split_indices(train_labels, shots, 16, seed)
                idx = torch.as_tensor(train_idx)
                sub_feats, sub_labels = train_feats[idx], train_labels[idx]
                means = torch.zeros(len(classes), sub_feats.size(1))
                for c in range(len(classes)):
                    means[c] = sub_feats[sub_labels == c].mean(dim=0)
                means = normalize(means)
                ncm = accuracy(test_feats @ means.t(), test_labels) * 100
                clf = LogisticRegression(max_iter=1000, C=1.0)
                clf.fit(sub_feats.numpy(), sub_labels.numpy())
                lp = (clf.predict(test_feats.numpy()) == test_labels.numpy()).mean() * 100
                rows.append(
                    {
                        "model": args.model,
                        "dataset": dataset,
                        "n_classes": len(classes),
                        "shots": shots,
                        "seed": seed,
                        "ncm_top1": round(ncm, 2),
                        "lp_top1": round(lp, 2),
                        "zero_shot_top1": round(zero_shot, 2),
                        "delta": round(ncm - zero_shot, 2),
                        "lp_delta": round(lp - zero_shot, 2),
                    }
                )
            sel = [r["ncm_top1"] for r in rows if r["dataset"] == dataset and r["shots"] == shots]
            sel_lp = [r["lp_top1"] for r in rows if r["dataset"] == dataset and r["shots"] == shots]
            print(
                f"{dataset}: shots={shots:2d} NCM={np.mean(sel):.2f}±{np.std(sel):.2f} "
                f"delta={np.mean(sel) - zero_shot:+.2f} | "
                f"LP={np.mean(sel_lp):.2f}±{np.std(sel_lp):.2f} "
                f"delta={np.mean(sel_lp) - zero_shot:+.2f}"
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
