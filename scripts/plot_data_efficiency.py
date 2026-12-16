"""Plot the CIFAR-100 data-efficiency curve from ablation_shots.csv."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "experiments/results/ablation_shots.csv"
OUT_DIR = ROOT / "reports/figures"


def main():
    df = pd.read_csv(CSV_PATH)
    df = df[df["method"].str.startswith("lora_shots")].copy()
    df["shots"] = pd.to_numeric(df["shots"], errors="coerce")
    df["top1"] = pd.to_numeric(df["top1"], errors="coerce")
    df = df.dropna(subset=["shots", "top1"])

    agg = (
        df.groupby("shots")
        .agg(
            top1_mean=("top1", "mean"),
            top1_std=("top1", "std"),
            n=("top1", "count"),
        )
        .reset_index()
        .sort_values("shots")
    )

    zero_shot = 75.75
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(
        agg["shots"],
        agg["top1_mean"] * 100,
        yerr=agg["top1_std"] * 100,
        marker="o",
        capsize=4,
        linewidth=2,
        label="LoRA + text head",
    )
    ax.axhline(
        zero_shot,
        color="gray",
        linestyle="--",
        linewidth=1.5,
        label=f"zero-shot ({zero_shot:.2f}%)",
    )

    for x, y in zip(agg["shots"], agg["top1_mean"] * 100):
        if x == 1:
            offset, align = (-12, 10), "right"
        elif x == 2:
            offset, align = (12, 10), "left"
        else:
            offset, align = (0, 8), "center"
        ax.annotate(
            f"{y:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            ha=align,
            fontsize=9,
        )

    ax.set_xlabel("Shots per class")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("CIFAR-100 few-shot accuracy vs. shots per class")
    ax.set_xticks(agg["shots"])
    ax.set_xlim(0.4, 16.6)
    ax.set_ylim(73, 84)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"data_efficiency.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(agg.to_string(index=False))
    print(f"Saved: {OUT_DIR / 'data_efficiency.png'}")


if __name__ == "__main__":
    main()
