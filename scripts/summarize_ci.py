"""汇总实验结果的 95% 置信区间（按 seed 做 t 分布）。

用法：
    python scripts/summarize_ci.py
    python scripts/summarize_ci.py --out experiments/results/ci_summary.md

读三类文件：
- validation_{cifar,flowers}.csv：val 选轮后的完整测试集精度（LoRA / CoOp / CLIP-Adapter）；
- linear_probe.csv：只取 shots=16 的行；
- zero_shot.csv：确定性结果，n=1，只报单值。
"""

import argparse
from pathlib import Path

import pandas as pd

# 双侧 95%，df = n - 1
T_CRIT = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
DATASET_ORDER = {"cifar100": 0, "flowers102": 1, "dtd": 2}


def collect(validation_paths, linear_path, zero_path):
    frames = []
    for path in validation_paths:
        if not Path(path).exists():
            continue
        df = pd.read_csv(path)
        frames.append(
            pd.DataFrame(
                {
                    "dataset": df["dataset"],
                    "method": df["method"],
                    "seed": df["seed"],
                    "top1": pd.to_numeric(df["test_top1_at_best"], errors="coerce"),
                }
            )
        )
    if Path(linear_path).exists():
        df = pd.read_csv(linear_path)
        # shots 列混了 "full" 和 "16"，按字符串比较
        df = df[(df["shots"].astype(str) == "16") & df["dataset"].isin(["cifar100", "flowers102", "dtd"])]
        frames.append(
            pd.DataFrame(
                {
                    "dataset": df["dataset"],
                    "method": df["method"],
                    "seed": df["seed"],
                    "top1": pd.to_numeric(df["top1"], errors="coerce"),
                }
            )
        )
    if Path(zero_path).exists():
        df = pd.read_csv(zero_path)
        df = df[df["dataset"].isin(["cifar100", "flowers102", "dtd"])]
        if "shots" in df:
            df = df[df["shots"] == 0]
        frames.append(
            pd.DataFrame(
                {
                    "dataset": df["dataset"],
                    "method": "zero_shot",
                    "seed": 0,
                    "top1": pd.to_numeric(df["top1"], errors="coerce"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def ci_row(group):
    values = group.sort_values("seed")["top1"].dropna().to_numpy() * 100
    n = len(values)
    mean = values.mean()
    if n < 2:
        return {
            "n": n,
            "mean": mean,
            "std": 0.0,
            "ci": 0.0,
            "seeds": " ".join(f"{v:.2f}" for v in values),
        }
    std = values.std(ddof=1)
    t = T_CRIT.get(n, 1.96)
    half = t * std / (n**0.5)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci": half,
        "seeds": " ".join(f"{v:.2f}" for v in values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--validation",
        nargs="*",
        default=[
            "experiments/results/validation_cifar.csv",
            "experiments/results/validation_flowers.csv",
            "experiments/results/validation_dtd.csv",
        ],
    )
    parser.add_argument("--linear", default="experiments/results/linear_probe.csv")
    parser.add_argument("--zero-shot", default="experiments/results/zero_shot.csv")
    parser.add_argument("--out", default="experiments/results/ci_summary.md")
    args = parser.parse_args()

    df = collect(args.validation, args.linear, args.zero_shot)
    df = df.dropna(subset=["top1"])

    lines = [
        "# 95% 置信区间（按 seed，t 分布）",
        "",
        f"- 数据来源：{', '.join(Path(p).name for p in args.validation)}、linear_probe.csv、zero_shot.csv",
        "- 统计：mean ± t(0.975, n-1) · s/√n，单位为百分点",
        "",
        "| 数据集 | 方法 | n | Top-1 | 95% CI | 逐 seed |",
        "|---|---|---:|---:|---|---|",
    ]
    keys = sorted(
        {(r.dataset, r.method) for r in df.itertuples()},
        key=lambda k: (DATASET_ORDER.get(k[0], 9), k[1]),
    )
    for dataset, method in keys:
        group = df[(df["dataset"] == dataset) & (df["method"] == method)]
        stats = ci_row(group)
        lines.append(
            f"| {dataset} | {method} | {stats['n']} | {stats['mean']:.2f} ± "
            f"{stats['std']:.2f} | ±{stats['ci']:.2f} | {stats['seeds']} |"
        )

    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
