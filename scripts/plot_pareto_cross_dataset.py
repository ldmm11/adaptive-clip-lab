"""Two-panel parameter-efficiency plot for CIFAR-100 and Flowers102."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


CIFAR = [
    # name, params, top1, marker, color, label_offset
    ("linear probe", 51_300, 74.66, "x", "#9e9e9e", (6, -12)),
    ("CoOp", 8_192, 76.39, "o", "#1f77b4", (6, 4)),
    ("CLIP-Adapter", 131_712, 78.51, "s", "#ff7f0e", (6, -12)),
    ("LoRA r=2", 221_184, 80.53, "^", "#2ca02c", (6, -12)),
    ("LoRA r=4", 442_368, 80.98, "^", "#2ca02c", (6, -12)),
    ("LoRA r=8", 884_736, 81.42, "^", "#2ca02c", (6, -12)),
    ("LoRA r=16", 1_769_472, 81.55, "^", "#2ca02c", (6, 4)),
]

FLOWERS = [
    ("linear probe", 51_300, 92.32, "x", "#9e9e9e", (6, -12)),
    ("CoOp", 8_192, 90.70, "o", "#1f77b4", (6, -12)),
    ("CLIP-Adapter", 131_712, 92.77, "s", "#ff7f0e", (6, 4)),
    ("LoRA text frozen", 884_736, 84.63, "v", "#d62728", (6, -12)),
    ("LoRA text ft 1e-4", 937_062, 89.84, "v", "#d62728", (6, 4)),
    ("LoRA random head", 937_062, 95.80, "^", "#2ca02c", (6, -12)),
]


def plot_panel(ax, points, zero_shot, title):
    for name, params, top1, marker, color, offset in points:
        ax.scatter(params, top1, marker=marker, s=70, color=color, zorder=3)
        ax.annotate(
            f"{name}\n{top1:.2f}",
            (params, top1),
            textcoords="offset points",
            xytext=offset,
            fontsize=8,
            color=color,
        )
    ax.axhline(zero_shot, color="black", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.text(1.2e4, zero_shot + 0.4, f"zero-shot {zero_shot:.2f}", fontsize=8)
    ax.set_xscale("symlog", linthresh=1e4)
    ax.set_xlabel("Trainable parameters (symlog)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x/1000)}K" if x >= 1000 else "0"))


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    plot_panel(axes[0], CIFAR, 75.75, "CIFAR-100 (coarse, 100 classes)")
    plot_panel(axes[1], FLOWERS, 70.40, "Flowers102 (fine-grained, 102 classes)")
    axes[0].set_ylim(73.5, 82.5)
    axes[1].set_ylim(69, 97.5)

    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"pareto_cross_dataset.{suffix}", dpi=200, bbox_inches="tight")
    print(f"Saved: {out / 'pareto_cross_dataset.png'}")


if __name__ == "__main__":
    main()
