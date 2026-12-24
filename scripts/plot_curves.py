"""Plot epoch curves: validation Top-1 per epoch + test at val-selected epoch.

读两类 CSV：
- `curve_*.csv`：每个 epoch 的 val / 曲线测试集精度；
- `validation_*.csv`：按 val 选出的 epoch，以及该轮在完整测试集上的精度。

每个 tag 画一条 val 曲线（mean±std），并在选中的 epoch 处标出完整测试集精度，
用来检查固定的 5 epochs 是否已经接近最优。

用法：
    python scripts/plot_curves.py
"""

import argparse
from itertools import cycle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOR_LIST = ["#2ca02c", "#d62728", "#1f77b4", "#ff7f0e", "#9467bd", "#8c564b"]
COLORS = cycle(COLOR_LIST)
ZERO_SHOT = {"cifar100": 75.75, "flowers102": 70.40, "dtd": 50.85}
TITLES = {
    "cifar100": "CIFAR-100 (coarse, 100 classes)",
    "flowers102": "Flowers102 (fine-grained, 102 classes)",
    "dtd": "DTD (texture, 47 classes)",
}


def load_curves(paths):
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        df["source"] = Path(path).name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True, sort=False)
    for col in ("top1", "top5", "val_top1", "val_top5"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce") * 100
        else:
            df[col] = np.nan
    return df


def load_validation(paths):
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True, sort=False)
    for col in ("val_top1", "test_top1_at_best", "final_test_top1"):
        df[col] = pd.to_numeric(df[col], errors="coerce") * 100
    return df


def plot_panel(ax, curves, val, dataset, annotate=True, color_per_panel=False, legend_map=None,
               stage_switch=0.0):
    ax.set_title(TITLES.get(dataset, dataset))
    colors = cycle(COLOR_LIST) if color_per_panel else COLORS
    for tag in sorted(curves["tag"].unique()):
        sub = curves[curves["tag"] == tag]
        color = next(colors)
        label = tag
        if legend_map:
            for key, text in legend_map.items():
                if key in tag:
                    label = text
                    break

        val_curve = sub.groupby("epoch")["val_top1"]
        mean, std = val_curve.mean(), val_curve.std()
        ax.plot(mean.index, mean.values, color=color, linewidth=2, label=label if legend_map else f"{tag} val")
        if std.notna().any():
            ax.fill_between(
                mean.index, mean - std, mean + std, color=color, alpha=0.15
            )
        best_epoch = int(mean.idxmax())
        ax.axvline(best_epoch, color=color, linestyle=":", linewidth=1.0, alpha=0.8)

        if not val.empty:
            rows = val[val["method"] == tag]
            if not rows.empty:
                ep = float(rows["best_epoch"].mean())
                test_mean = rows["test_top1_at_best"].mean()
                test_std = rows["test_top1_at_best"].std()
                ax.errorbar(
                    ep, test_mean, yerr=test_std if not np.isnan(test_std) else None,
                    fmt="o", color=color, markersize=6, capsize=3,
                )
                if annotate:
                    ax.annotate(
                        f"test @ ep{int(ep)}: {test_mean:.2f}",
                        (ep, test_mean),
                        textcoords="offset points",
                        xytext=(6, -14),
                        fontsize=8,
                        color=color,
                    )

    zero = ZERO_SHOT.get(dataset)
    if zero is not None:
        ax.axhline(zero, color="black", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.text(1.0, zero + 0.15, f"zero-shot {zero:.2f}", fontsize=8)
    if stage_switch:
        # 交替训练在这里从视觉阶段切到文本阶段，标一条竖线便于读图
        ax.axvline(stage_switch, color="grey", linestyle="-.", linewidth=1.0, alpha=0.8)
        ax.text(
            stage_switch + 0.3, 0.02, "stage switch", color="grey", fontsize=8,
            rotation=90, va="bottom", transform=ax.get_xaxis_transform(),
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "curves",
        nargs="*",
        default=[
            "experiments/results/curve_cifar_val.csv",
            "experiments/results/curve_flowers_val.csv",
        ],
        help="逐轮曲线 CSV 列表",
    )
    parser.add_argument(
        "--validation",
        nargs="*",
        default=[
            "experiments/results/validation_cifar.csv",
            "experiments/results/validation_flowers.csv",
        ],
        help="按 val 选 epoch 的结果 CSV 列表",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="不在测试点上标数值（曲线在末端聚集、标签会重叠时用，数值看图例或 validation CSV）",
    )
    parser.add_argument("--out-dir", default="reports/figures")
    parser.add_argument("--name", default="epoch_curves")
    parser.add_argument(
        "--tags",
        default="",
        help="只画这些 tag（逗号分隔）；为空则画全部。图太挤时用它挑代表配置",
    )
    parser.add_argument(
        "--color-per-panel",
        action="store_true",
        help="每个面板重置颜色顺序，让同一条件（如 dual_text）在各面板同色",
    )
    parser.add_argument(
        "--legend-labels",
        default="",
        help="图例改名，形如 'dual_text=both towers,textF=image only'；键按子串匹配 tag",
    )
    parser.add_argument(
        "--stage-switch",
        type=float,
        default=0.0,
        help="在该 epoch 处画一条竖线，标注交替训练的阶段切换点（默认不画）",
    )
    args = parser.parse_args()

    legend_map = {}
    if args.legend_labels:
        for pair in args.legend_labels.split(","):
            if "=" in pair:
                key, text = pair.split("=", 1)
                legend_map[key.strip()] = text.strip()

    curve_paths = [Path(p) for p in args.curves if Path(p).exists()]
    if not curve_paths:
        raise SystemExit("没有找到曲线 CSV，先跑 run_lora.py --val-curve-out ...")
    curves = load_curves(curve_paths)
    if args.tags:
        keep = [t.strip() for t in args.tags.split(",") if t.strip()]
        curves = curves[curves["tag"].isin(keep)]

    val_paths = [Path(p) for p in args.validation if Path(p).exists()]
    val = load_validation(val_paths) if val_paths else pd.DataFrame()

    datasets = [d for d in ("cifar100", "flowers102", "dtd") if d in set(curves["dataset"])]
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(6 * len(datasets), 4.6), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for ax, dataset in zip(axes, datasets):
        panel_val = val[val["dataset"] == dataset] if not val.empty else val
        plot_panel(
            ax,
            curves[curves["dataset"] == dataset],
            panel_val,
            dataset,
            annotate=not args.no_annotate,
            color_per_panel=args.color_per_panel,
            legend_map=legend_map,
            stage_switch=args.stage_switch,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"{args.name}.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved: {out_dir / (args.name + '.png')}")


if __name__ == "__main__":
    main()
