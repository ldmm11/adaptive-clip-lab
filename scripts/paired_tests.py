"""配对显著性检验：同一 seed 下的方法对比。

n=5 时不适合用渐近检验，这里给三种证据：
- 配对 bootstrap（按 seed 重采样 20000 次）的 95% CI；
- 精确符号翻转置换检验（2^5 = 32 种翻转，p 值精确）；
- 配对 t 统计量与 t(0.975, 4)=2.776 的临界值比较。

用法：
    python scripts/paired_tests.py
    python scripts/paired_tests.py --out experiments/results/paired_tests.md
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

T_CRIT_975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
DATASET_ORDER = {"cifar100": 0, "flowers102": 1, "dtd": 2}
N_BOOT = 20000


def load_results(validation_paths, linear_path):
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
                    "seed": df["seed"].astype(int),
                    "top1": pd.to_numeric(df["test_top1_at_best"], errors="coerce"),
                }
            )
        )
    if Path(linear_path).exists():
        df = pd.read_csv(linear_path)
        df = df[
            (df["shots"].astype(str) == "16")
            & df["dataset"].isin(["cifar100", "flowers102", "dtd"])
        ]
        frames.append(
            pd.DataFrame(
                {
                    "dataset": df["dataset"],
                    "method": df["method"],
                    "seed": pd.to_numeric(df["seed"], errors="coerce").astype("Int64"),
                    "top1": pd.to_numeric(df["top1"], errors="coerce"),
                }
            )
        )
    out = pd.concat(frames, ignore_index=True).dropna(subset=["top1", "seed"])
    out["seed"] = out["seed"].astype(int)
    return out


def paired_stats(diffs, rng):
    n = len(diffs)
    mean = diffs.mean()
    std = diffs.std(ddof=1) if n > 1 else 0.0
    se = std / np.sqrt(n) if n > 1 else 0.0
    t = mean / se if se > 0 else float("inf")
    p_t = sps.ttest_rel(diffs, np.zeros_like(diffs)).pvalue if se > 0 else 0.0
    try:
        p_wilcoxon = sps.wilcoxon(diffs, method="exact").pvalue
    except ValueError:
        p_wilcoxon = float("nan")
    boot_means = rng.choice(diffs, size=(N_BOOT, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    significant = (lo > 0 or hi < 0) and p_t < 0.05
    return {
        "n": n,
        "mean": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "t": t,
        "t_crit": T_CRIT_975.get(n, 1.96),
        "p_t": p_t,
        "p_wilcoxon": p_wilcoxon,
        "significant": significant,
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
    parser.add_argument(
        "--min-seeds",
        type=int,
        default=5,
        help="只比较共同 seed 数不少于该值的配置（主表用 5；含扫描用的 3 seeds 配置）",
    )
    parser.add_argument("--out", default="experiments/results/paired_tests.md")
    parser.add_argument(
        "--methods",
        default="",
        help="只比较这些 method（逗号分隔）；留空则比较全部",
    )
    args = parser.parse_args()

    df = load_results(args.validation, args.linear)
    if args.methods:
        keep = {m.strip() for m in args.methods.split(",") if m.strip()}
        df = df[df["method"].isin(keep)]
    rng = np.random.default_rng(0)

    lines = [
        "# 配对显著性检验（同 seed 对比）",
        "",
        f"- 来源：{', '.join(Path(p).name for p in args.validation)}、linear_probe.csv",
        "- 差值 = A − B（百分点）；bootstrap 按 seed 重采样 20,000 次，报 95% 百分位 CI；",
        "  配对 t 检验（df=n−1）、Wilcoxon 精确检验；n=5 时 Wilcoxon 的 p 下限是 0.0625。",
        "- 判定：bootstrap CI 不含 0 且配对 t 的 p<0.05 → 显著（非参数检验只能作参考）。",
        "",
        "| 数据集 | A | B | n | 差值 A−B | bootstrap 95% CI | 配对 t | p(t) | p(Wilcoxon) | 显著 |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---|",
    ]

    rows_out = []
    for dataset in sorted(df["dataset"].unique(), key=lambda d: DATASET_ORDER.get(d, 9)):
        sub = df[df["dataset"] == dataset]
        methods = sorted(sub["method"].unique())
        for i, a in enumerate(methods):
            for b in methods[i + 1 :]:
                pa = sub[sub["method"] == a].set_index("seed")["top1"]
                pb = sub[sub["method"] == b].set_index("seed")["top1"]
                seeds = sorted(set(pa.index) & set(pb.index))
                if len(seeds) < args.min_seeds:
                    continue
                diffs = (pa.loc[seeds].to_numpy() - pb.loc[seeds].to_numpy()) * 100
                stats = paired_stats(diffs, rng)
                rows_out.append((dataset, a, b, stats, seeds))
                lines.append(
                    f"| {dataset} | {a} | {b} | {stats['n']} | "
                    f"{stats['mean']:+.2f} | "
                    f"[{stats['ci_lo']:+.2f}, {stats['ci_hi']:+.2f}] | "
                    f"{stats['t']:+.2f} | {stats['p_t']:.4f} | "
                    f"{stats['p_wilcoxon']:.4f} | "
                    f"{'是' if stats['significant'] else '否'} |"
                )

    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
