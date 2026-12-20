"""Plot the parameter-efficiency Pareto curve on CIFAR-100 16-shot."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullLocator


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments/results"
OUT_DIR = ROOT / "reports/figures"


def mean_std(df):
    values = pd.to_numeric(df["top1"], errors="coerce").dropna()
    mean = values.mean() * 100
    std = values.std(ddof=1) * 100 if len(values) > 1 else 0.0
    return mean, std, len(values)


def load_points():
    points = {}

    zero = pd.read_csv(RES / "zero_shot.csv")
    if "dataset" in zero.columns:
        zero = zero[zero["dataset"] == "cifar100"]
    points["zero-shot"] = {
        "params": 0,
        "top1": float(zero["top1"].iloc[0]) * 100,
        "std": 0.0,
    }

    lp = pd.read_csv(RES / "linear_probe.csv")
    lp = lp[(lp["method"] == "linear_probe") & (lp["shots"].astype(str) == "16")]
    if "dataset" in lp.columns:
        lp = lp[lp["dataset"] == "cifar100"]
    mean, std, _ = mean_std(lp)
    points["linear probe"] = {"params": 51_300, "top1": mean, "std": std}

    # 基线也改用 val 协议下的 5 seeds 结果（test_top1_at_best）
    val = pd.read_csv(RES / "validation_cifar.csv")
    val = val[val["dataset"] == "cifar100"]
    val = val.rename(columns={"test_top1_at_best": "top1"})

    for tag, label, params in [
        ("coop_cifar_val", "CoOp", 8_192),
        ("clip_adapter_cifar_val", "CLIP-Adapter", 131_712),
        ("lora_abl_r2_val", "LoRA r=2", 221_184),
        ("lora_abl_r4_val", "LoRA r=4", 442_368),
        ("lora_cifar_textF_val", "LoRA r=8 (main)", 884_736),
        ("lora_abl_r16_val", "LoRA r=16", 1_769_472),
    ]:
        sub = val[val["method"] == tag]
        mean, std, _ = mean_std(sub)
        points[label] = {"params": params, "top1": mean, "std": std}

    return points


def fmt_params(value, _pos):
    if value == 0:
        return "0"
    if value < 1_000:
        return f"{value:.0f}"
    if value < 1_000_000:
        return f"{value / 1_000:.0f}K"
    return f"{value / 1_000_000:.1f}M"


def main():
    points = load_points()
    zero = points["zero-shot"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axhline(
        zero["top1"],
        color="#777777",
        linestyle="--",
        linewidth=1.2,
        label=f"zero-shot ({zero['top1']:.2f}%)",
    )

    method_styles = {
        "linear probe": ("#9e9e9e", "x", "linear probe (dominated)"),
        "CoOp": ("#1f77b4", "o", "CoOp (prompt)"),
        "CLIP-Adapter": ("#ff7f0e", "s", "CLIP-Adapter"),
    }
    for name, (color, marker, label) in method_styles.items():
        point = points[name]
        ax.errorbar(
            point["params"],
            point["top1"],
            yerr=point["std"],
            fmt=marker,
            color=color,
            markersize=8,
            capsize=3,
            linestyle="none",
            label=label,
        )

    lora_names = ["LoRA r=2", "LoRA r=4", "LoRA r=8 (main)", "LoRA r=16"]
    for i, name in enumerate(lora_names):
        point = points[name]
        ax.errorbar(
            point["params"],
            point["top1"],
            yerr=point["std"],
            fmt="D",
            color="#2ca02c",
            markersize=7,
            capsize=3,
            linestyle="none",
            label="LoRA (r=2/4/16)" if i == 0 else None,
        )

    main_point = points["LoRA r=8 (main)"]
    ax.scatter(
        main_point["params"],
        main_point["top1"],
        marker="*",
        s=300,
        color="#2ca02c",
        edgecolor="black",
        zorder=5,
        label="LoRA r=8 (main)",
    )

    frontier = [
        "CoOp",
        "CLIP-Adapter",
        "LoRA r=2",
        "LoRA r=4",
        "LoRA r=8 (main)",
        "LoRA r=16",
    ]
    ax.plot(
        [points[name]["params"] for name in frontier],
        [points[name]["top1"] for name in frontier],
        color="#2ca02c",
        linewidth=1.2,
        alpha=0.6,
        zorder=1,
    )

    offsets = {
        "linear probe": (0, -14, "center"),
        "CoOp": (10, 8, "left"),
        "CLIP-Adapter": (-10, 8, "right"),
        "LoRA r=2": (8, -16, "left"),
        "LoRA r=4": (8, -16, "left"),
        "LoRA r=8 (main)": (8, -18, "left"),
        "LoRA r=16": (-8, 10, "right"),
    }
    for name, (dx, dy, align) in offsets.items():
        point = points[name]
        ax.annotate(
            f"{name} {point['top1']:.2f}",
            (point["params"], point["top1"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=align,
            fontsize=8,
        )
    ax.annotate(
        f"zero-shot {zero['top1']:.2f}",
        (0, zero["top1"]),
        textcoords="offset points",
        xytext=(8, 8),
        ha="left",
        fontsize=8,
    )

    ax.set_xscale("symlog", linthresh=1_000)
    ax.set_xlim(-100, 2_200_000)
    ax.set_xticks([0, 1_000, 10_000, 100_000, 1_000_000])
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_params))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Trainable parameters (symlog scale)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("CIFAR-100 16-shot: accuracy vs. trainable parameters")
    ax.set_ylim(73.5, 82.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"pareto_params_top1.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    for name, point in points.items():
        print(
            f"{name:20s} params={point['params']:>9,d} "
            f"Top-1={point['top1']:.2f} ± {point['std']:.2f}"
        )
    print(f"Saved: {OUT_DIR / 'pareto_params_top1.png'}")


if __name__ == "__main__":
    main()
