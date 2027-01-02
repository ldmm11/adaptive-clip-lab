"""诊断量随每类样本数的变化：NCM 与线性探针各减 zero-shot（四数据集，5 seeds）。

Stanford Cars 的结果写在单独的 `diagnostic_shots_cars.csv`（由
`diagnostic_shots.py --datasets cars` 产出），存在时一并画入。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


STYLE = {
    "cifar100": ("CIFAR-100", "#1f77b4", "o"),
    "flowers102": ("Flowers102", "#d62728", "s"),
    "dtd": ("DTD", "#2ca02c", "^"),
    "cars": ("Stanford Cars", "#9467bd", "D"),
}
PANELS = [
    ("delta", "Nearest class mean"),
    ("lp_delta", "Logistic-regression linear probe"),
]


def main():
    frames = [pd.read_csv("experiments/results/diagnostic_shots.csv")]
    cars = Path("experiments/results/diagnostic_shots_cars.csv")
    if cars.exists():
        frames.append(pd.read_csv(cars))
    df = pd.concat(frames, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, constrained_layout=True)
    for ax, (col, title) in zip(axes, PANELS):
        for dataset, (label, color, marker) in STYLE.items():
            sub = df[df.dataset == dataset].groupby("shots")[col]
            mean, std = sub.mean(), sub.std()
            ax.errorbar(
                mean.index,
                mean.values,
                yerr=std.values,
                marker=marker,
                color=color,
                label=label,
                capsize=3,
                linewidth=1.6,
                markersize=6,
            )
        ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.set_xlabel("Training images per class")
        ax.set_title(title, fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Diagnostic − zero-shot (points)")
    axes[0].legend(frameon=False, loc="lower right")
    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"diagnostic_shots.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved: {out / 'diagnostic_shots.png'}")


if __name__ == "__main__":
    main()
