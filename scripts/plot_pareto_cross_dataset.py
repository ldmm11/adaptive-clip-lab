"""Three-panel parameter-efficiency plot for CIFAR-100, Flowers102 and DTD."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CIFAR = [
    # name, params, top1, marker, color, label_offset（5 seeds，val 选轮）
    ("linear probe", 51_300, 74.77, "x", "#9e9e9e", (6, -12)),
    ("CoOp", 8_192, 76.02, "o", "#1f77b4", (6, 6)),
    ("CLIP-Adapter", 131_712, 78.21, "s", "#ff7f0e", (6, -12)),
    ("LoRA r=2", 221_184, 80.53, "^", "#2ca02c", (6, -12)),
    ("LoRA r=4", 442_368, 80.84, "^", "#2ca02c", (6, -12)),
    ("LoRA r=8", 884_736, 81.30, "^", "#2ca02c", (6, -12)),
    ("LoRA r=16", 1_769_472, 81.74, "^", "#2ca02c", (-60, 8)),
]

FLOWERS = [
    ("linear probe", 51_300, 92.26, "x", "#9e9e9e", (6, -12)),
    ("CoOp", 8_192, 92.79, "o", "#1f77b4", (6, -12)),
    ("CLIP-Adapter", 131_712, 93.79, "s", "#ff7f0e", (6, 4)),
    ("LoRA text frozen", 884_736, 91.42, "v", "#d62728", (6, -12)),
    ("LoRA random head", 937_062, 96.61, "^", "#2ca02c", (-10, -12), "right"),
]

DTD = [
    ("linear probe", 24_111, 69.50, "x", "#9e9e9e", (6, -12)),
    ("CoOp", 8_192, 69.33, "o", "#1f77b4", (6, -12)),
    ("CLIP-Adapter", 131_712, 73.00, "s", "#ff7f0e", (6, 6)),
    ("LoRA text frozen", 884_736, 71.06, "v", "#d62728", (-10, -6), "right"),
    ("LoRA random head", 908_847, 73.59, "^", "#2ca02c", (-10, 8), "right"),
]

XTICKS = [8_192, 32_768, 131_072, 524_288, 2_097_152]
XLABELS = ["8K", "32K", "131K", "524K", "2.1M"]


def plot_panel(ax, points, zero_shot, title):
    for point in points:
        name, params, top1, marker, color, offset = point[:6]
        ha = point[6] if len(point) > 6 else "left"
        ax.scatter(params, top1, marker=marker, s=70, color=color, zorder=3)
        ax.annotate(
            f"{name}\n{top1:.2f}",
            (params, top1),
            textcoords="offset points",
            xytext=offset,
            fontsize=8,
            color=color,
            ha=ha,
        )
    ax.axhline(zero_shot, color="black", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.text(6.8e3, zero_shot - 0.25, f"zero-shot {zero_shot:.2f}", fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xlim(6.5e3, 3.2e6)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XLABELS)
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), constrained_layout=True)
    plot_panel(axes[0], CIFAR, 75.75, "CIFAR-100 (coarse, 100 classes)")
    plot_panel(axes[1], FLOWERS, 70.40, "Flowers102 (fine-grained, 102 classes)")
    plot_panel(axes[2], DTD, 50.85, "DTD (texture, 47 classes)")
    axes[0].set_ylim(73.5, 82.5)
    axes[1].set_ylim(69, 97.5)
    axes[2].set_ylim(49.5, 76.8)

    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"pareto_cross_dataset.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved: {out / 'pareto_cross_dataset.png'}")


if __name__ == "__main__":
    main()
