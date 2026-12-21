"""画 Fig. 1：冻结 CLIP + 视觉 LoRA + 两种分类器分支。

输出：
    reports/figures/fig1_method.png
    reports/figures/fig1_method.pdf
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["pdf.fonttype"] = 42

OUT_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"

GRAY_FC, GRAY_EC = "#f1f3f5", "#868e96"
BLUE_FC, BLUE_EC = "#e7f0fb", "#3b6ea5"
ORANGE_FC, ORANGE_EC = "#fdece0", "#d9730d"
GREEN_FC, GREEN_EC = "#e9f5ec", "#3f8f5a"
TEXT_C = "#1f2933"


def box(ax, x, y, w, h, text, fc, ec, fs=7.4, lw=1.0, ls="-", weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=TEXT_C, zorder=3, linespacing=1.35,
            fontweight=weight)
    return patch


def arrow(ax, p0, p1, color="#495057", lw=1.1, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=9,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0,
        linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=1,
    ))


def main():
    fig, ax = plt.subplots(figsize=(14.2, 7.3))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 7.3)
    ax.axis("off")

    # ---------- (a) 图像 → 冻结视觉塔 + LoRA ----------
    ax.text(0.15, 7.02, "(a) Visual adaptation", fontsize=9, fontweight="bold",
            color=TEXT_C, ha="left")

    box(ax, 0.15, 2.55, 1.35, 1.75, "Input image\n224 × 224", "#ffffff", GRAY_EC, fs=7.2)

    tower = FancyBboxPatch(
        (1.85, 0.30), 2.55, 6.45,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.2, edgecolor=GRAY_EC, facecolor="#fafbfc",
        linestyle="--", zorder=1,
    )
    ax.add_patch(tower)
    ax.text(3.12, 6.52, "Visual tower  (ViT-B/32, frozen)",
            ha="center", va="center", fontsize=7.4, color="#495057", style="italic")

    block_y = [1.05, 2.95, 4.85]
    for i, y in enumerate(block_y, start=1):
        box(ax, 2.00, y, 1.55, 0.92,
            f"Transformer\nblock {i}", GRAY_FC, GRAY_EC, fs=6.9)
        box(ax, 3.66, y + 0.28, 0.62, 0.36, "+LoRA", ORANGE_FC, ORANGE_EC, fs=6.0, lw=0.9)
    for y in (2.10, 4.00):
        ax.text(2.78, y, "⋮", ha="center", va="center", fontsize=10, color="#868e96")

    ax.text(3.12, 0.62, "×12 blocks, 3 projections each\n36 LoRA layers · 884,736 params",
            ha="center", va="center", fontsize=6.3, color="#868e96", linespacing=1.4)

    arrow(ax, (1.50, 3.42), (1.85, 3.42))
    arrow(ax, (4.40, 3.42), (4.78, 3.42))

    box(ax, 4.45, 2.68, 1.62, 1.48,
        "ẋ = f̃(I) / ‖f̃(I)‖\n∈ ℝ⁵¹²",
        BLUE_FC, BLUE_EC, fs=6.9)

    # 特征分叉（一个点，两条支路）
    ax.plot([6.10, 6.10], [2.62, 4.92], color="#3b6ea5", lw=1.1, zorder=1)
    ax.plot([6.03], [3.42], marker="o", markersize=3.6, color="#3b6ea5", zorder=2)
    arrow(ax, (6.10, 4.92), (6.58, 4.92), color="#3b6ea5")
    arrow(ax, (6.10, 2.62), (6.58, 2.62), color="#3b6ea5")

    # ---------- LoRA 细节 ----------
    box(ax, 0.15, 1.05, 1.35, 1.05,
        "LoRA:\n" + "W′ = W + (α/r)·BA\n" + "B = 0 at init",
        ORANGE_FC, ORANGE_EC, fs=6.5, ls="--", lw=0.9)
    arrow(ax, (1.50, 1.57), (1.85, 1.57), color="#d9730d", ls=":", lw=1.0)

    # ---------- (b) 两个分类器 ----------
    ax.text(4.78, 7.02, "(b) Classifier", fontsize=9, fontweight="bold",
            color=TEXT_C, ha="left")

    # 文本分支（顶部横排）
    box(ax, 4.55, 6.20, 1.68, 0.62,
        'class names\n"a photo of a {c}"', "#ffffff", GRAY_EC, fs=6.2)
    arrow(ax, (6.23, 6.51), (6.45, 6.51))
    box(ax, 6.45, 6.20, 1.80, 0.62,
        "Text tower\n(frozen)", GRAY_FC, GRAY_EC, fs=6.8)
    arrow(ax, (8.25, 6.51), (8.45, 6.51))
    box(ax, 8.45, 6.20, 2.05, 0.62,
        r"prototypes $T\in\mathbb{R}^{C\times512}$" + "\nunit-norm rows", BLUE_FC, BLUE_EC, fs=6.4)

    # Head A
    box(ax, 6.58, 4.34, 2.62, 1.16,
        "Head A: cosine classifier\n"
        + r"$\ell = s\,\tilde{x}T^{\top}+b,\;\; s=100$" + "\n"
        + "text prototypes",
        ORANGE_FC, ORANGE_EC, fs=7.0)
    ax.text(7.89, 4.13,
        "trainable: none  |  $\\eta_{head}=10^{-4}$  |  $10^{-2}$",
        ha="center", va="center", fontsize=6.2, color="#b35a08")
    arrow(ax, (9.40, 6.20), (8.75, 5.50), color="#3b6ea5", rad=0.12)

    # Head B
    box(ax, 6.58, 1.98, 2.62, 1.16,
        "Head B: linear classifier\n"
        + r"$\ell = W_{cls}\,\tilde{x}+b$" + "\n"
        + "random init, 51,300 params",
        ORANGE_FC, ORANGE_EC, fs=7.0)
    ax.text(7.89, 1.77, "trained with $\\eta_{head}=10^{-2}$",
            ha="center", va="center", fontsize=6.2, color="#b35a08")

    # ---------- (c) 目标函数 ----------
    ax.text(10.55, 7.02, "(c) Objective", fontsize=9, fontweight="bold",
            color=TEXT_C, ha="left")

    box(ax, 10.42, 2.86, 2.10, 1.55,
        "logits " + r"$\ell\in\mathbb{R}^{C}$" + "\n→ softmax\n→ CE loss",
        GREEN_FC, GREEN_EC, fs=7.4)
    arrow(ax, (9.20, 4.92), (10.42, 4.10), color="#3b6ea5")
    arrow(ax, (9.20, 2.56), (10.42, 3.10), color="#3b6ea5")

    box(ax, 12.62, 2.86, 1.35, 1.55,
        "trainable:\nLoRA\n+ " + r"$W_{cls}$", "#ffffff", ORANGE_EC, fs=6.4, ls="--", lw=0.9)
    arrow(ax, (12.52, 3.63), (12.62, 3.63), color="#d9730d", ls=":", lw=1.0)

    # ---------- 说明与图例 ----------
    ax.text(10.42, 2.45,
        "Validation split selects the epoch;\nthe test set is evaluated once.",
        ha="left", va="center", fontsize=6.4, color="#495057", linespacing=1.4)

    legend_items = [
        (GRAY_FC, GRAY_EC, "frozen CLIP weights"),
        (ORANGE_FC, ORANGE_EC, "trainable (LoRA / classifier)"),
    ]
    for i, (fc, ec, label) in enumerate(legend_items):
        x = 10.42 + i * 2.30
        ax.add_patch(FancyBboxPatch(
            (x, 1.95), 0.26, 0.20, boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2,
        ))
        ax.text(x + 0.34, 2.05, label, ha="left", va="center", fontsize=6.3, color=TEXT_C)

    ax.text(0.15, 0.12,
        "Only the LoRA matrices (and optionally the classifier) receive gradients; "
        "both heads use the same L2-normalized features.",
        ha="left", va="center", fontsize=6.3, color="#868e96")

    fig.tight_layout(pad=0.2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig1_method.{suffix}", dpi=300, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'fig1_method.png'}")


if __name__ == "__main__":
    main()
