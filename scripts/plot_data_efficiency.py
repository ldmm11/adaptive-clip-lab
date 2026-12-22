"""Plot the CIFAR-100 data-efficiency curve.

默认读 val 协议的结果（`shots_val.csv`，字段 `test_top1_at_best`）；文件不存在时回退到
旧的 5 轮结果（`ablation_shots.csv`，字段 `top1`）。zero-shot 参考线从 `zero_shot.csv`
读取，不再硬编码。

用法：
    python scripts/plot_data_efficiency.py
    python scripts/plot_data_efficiency.py --csv experiments/results/ablation_shots.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
OUT_DIR = ROOT / "reports/figures"
NEW_CSV = RESULTS / "shots_val.csv"
OLD_CSV = RESULTS / "ablation_shots.csv"


def load_curve(csv_path):
    df = pd.read_csv(csv_path)
    df = df[df["method"].str.startswith("lora_shots")].copy()
    value_col = "test_top1_at_best" if "test_top1_at_best" in df.columns else "top1"
    df["shots"] = pd.to_numeric(df["shots"], errors="coerce")
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=["shots", value_col])
    agg = (
        df.groupby("shots")
        .agg(
            top1_mean=(value_col, "mean"),
            top1_std=(value_col, "std"),
            n=(value_col, "count"),
        )
        .reset_index()
        .sort_values("shots")
    )
    return agg, value_col


def zero_shot_cifar():
    path = RESULTS / "zero_shot.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    rows = df[df["dataset"] == "cifar100"]
    return rows["top1"].mean() if not rows.empty else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="结果 CSV；缺省优先用 shots_val.csv")
    args = parser.parse_args()

    csv_path = Path(args.csv) if args.csv else (NEW_CSV if NEW_CSV.exists() else OLD_CSV)
    agg, value_col = load_curve(csv_path)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(
        agg["shots"],
        agg["top1_mean"] * 100,
        yerr=agg["top1_std"].fillna(0) * 100,
        marker="o",
        capsize=4,
        linewidth=2,
        label="LoRA + text head",
    )

    zs = zero_shot_cifar()
    if zs is not None:
        ax.axhline(
            zs * 100,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            label=f"zero-shot ({zs * 100:.2f}%)",
        )

    for x, y in zip(agg["shots"], agg["top1_mean"] * 100):
        if x == 1:
            offset, align = (-12, 10), "right"
        elif x == 2:
            offset, align = (12, 10), "left"
        else:
            offset, align = (0, 12), "center"
        ax.annotate(
            f"{y:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            ha=align,
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )

    ax.set_xlabel("Shots per class")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title("CIFAR-100 few-shot accuracy vs. shots per class")
    ax.set_xticks(agg["shots"])
    ax.set_xlim(0.4, 16.6)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"data_efficiency.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"source: {csv_path.name} ({value_col})")
    print(agg.to_string(index=False))
    print(f"Saved: {OUT_DIR / 'data_efficiency.png'}")


if __name__ == "__main__":
    main()
