"""把多个实验结果 CSV 汇总成一张 Markdown 表。

用法：
    python scripts/aggregate_results.py experiments/results/*.csv
    python scripts/aggregate_results.py experiments/results --out experiments/results/summary.md

只做三件事：
- 跳过 limit_test > 0 的冒烟测试行；
- 按 method / shots / targets / r / head_init / freeze_head / epochs 分组；
- 输出 Top-1 / Top-5 的 mean±std、可训练参数、训练时间。
"""

import argparse
from pathlib import Path

import pandas as pd


GROUP_COLS = [
    "dataset",
    "method",
    "shots",
    "targets",
    "r",
    "head_init",
    "freeze_head",
    "normalize",
    "epochs",
]


def load_csvs(paths):
    frames = []
    required = {"method", "top1"}
    for path in paths:
        df = pd.read_csv(path)
        if not required.issubset(df.columns):
            # 曲线 CSV / 验证集 CSV 结构不同，不参与主汇总
            continue
        df["source"] = Path(path).name
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)


def fmt_pct(mean, std, n):
    if pd.isna(mean):
        return "-"
    if n <= 1 or pd.isna(std):
        return f"{mean * 100:.2f}"
    return f"{mean * 100:.2f} ± {std * 100:.2f}"


def fmt_int(value):
    if pd.isna(value):
        return "-"
    return f"{int(value):,}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", help="CSV 文件或目录")
    parser.add_argument("--out", default="", help="输出 Markdown 路径")
    args = parser.parse_args()

    paths = []
    for item in args.inputs:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(path.glob("*.csv")))
        else:
            paths.append(path)
    paths = [p for p in paths if p.exists()]
    if not paths:
        raise SystemExit("没有找到 CSV 文件")

    df = load_csvs(paths)

    # 去掉冒烟测试（limit_test > 0）
    if "limit_test" in df.columns:
        df = df[(df["limit_test"].isna()) | (df["limit_test"] == 0)]

    # 老 CSV 没有 method 列时，用文件名推断
    if "method" not in df.columns:
        df["method"] = "-"
    df["method"] = df["method"].fillna("-")
    missing_method = df["method"] == "-"
    df.loc[
        missing_method & df["source"].str.contains("zero_shot"), "method"
    ] = "zero_shot"
    df.loc[
        missing_method & df["source"].str.contains("linear_probe"), "method"
    ] = "linear_probe"

    # 给早期 CSV 起可读的方法名，避免 lora.csv 和 lora_norm_check.csv 混在一起
    method_map = {
        "lora.csv": "lora_random",
        "lora_norm_check.csv": "lora_random_norm",
        "lora_text_head.csv": "lora_text_head",
        "lora_text_head_check.csv": "lora_text_head_30ep",
    }
    for source, method in method_map.items():
        df.loc[df["source"].eq(source), "method"] = method

    # 数值列
    for col in ["top1", "top5", "trainable_params", "train_time_s", "fit_time_s"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # linear probe 用 fit_time_s，统一成 train_time_s
    if "train_time_s" not in df.columns:
        df["train_time_s"] = float("nan")
    if "fit_time_s" in df.columns:
        df["train_time_s"] = df["train_time_s"].fillna(df["fit_time_s"])

    # 老 CSV 没有 dataset 列时，默认 CIFAR-100
    if "dataset" not in df.columns:
        df["dataset"] = "cifar100"
    df["dataset"] = df["dataset"].fillna("cifar100")

    # 分组列缺失时补 "-"
    for col in ["head_init", "freeze_head", "normalize"]:
        if col not in df.columns:
            df[col] = "-"
    group_cols = [c for c in GROUP_COLS if c in df.columns]
    for col in group_cols:
        df[col] = df[col].astype(object).fillna("-")

    # 早期 CSV 没有这些列，按文件来源补齐，避免把不同设置混成一组
    legacy_random = df["source"].isin(["lora.csv", "lora_norm_check.csv"])
    legacy_text = df["source"].isin(
        ["lora_text_head.csv", "lora_text_head_check.csv"]
    )
    df.loc[legacy_random, "head_init"] = "random"
    df.loc[legacy_random, "freeze_head"] = False
    df.loc[legacy_text, "head_init"] = "text"
    df.loc[legacy_text, "freeze_head"] = True
    df["normalize"] = df["normalize"].replace("-", "yes")
    df.loc[df["source"].eq("lora.csv"), "normalize"] = "no"

    # 早期基线没有参数量列，按定义补上
    df.loc[df["method"].eq("linear_probe"), "trainable_params"] = 51300
    df.loc[df["method"].eq("zero_shot"), "trainable_params"] = 0
    df.loc[df["method"].eq("zero_shot"), "train_time_s"] = 0.0

    agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n=("top1", "count"),
            top1_mean=("top1", "mean"),
            top1_std=("top1", "std"),
            top5_mean=("top5", "mean"),
            top5_std=("top5", "std"),
            params=("trainable_params", "mean"),
            train_s=("train_time_s", "mean"),
            sources=("source", lambda s: ", ".join(sorted(set(s)))),
        )
        .reset_index()
    )

    agg["Top-1"] = [
        fmt_pct(m, s, n)
        for m, s, n in zip(agg["top1_mean"], agg["top1_std"], agg["n"])
    ]
    agg["Top-5"] = [
        fmt_pct(m, s, n)
        for m, s, n in zip(agg["top5_mean"], agg["top5_std"], agg["n"])
    ]
    agg["Params"] = agg["params"].map(fmt_int)
    agg["Train(s)"] = agg["train_s"].map(
        lambda x: "-" if pd.isna(x) else f"{x:.1f}"
    )

    if "dataset" in agg.columns and "method" in agg.columns:
        agg = agg.sort_values(["dataset", "method"], kind="stable")
    elif "method" in agg.columns:
        agg = agg.sort_values("method", kind="stable")

    header = [
        "dataset",
        "method",
        "shots",
        "targets",
        "r",
        "head_init",
        "freeze_head",
        "normalize",
        "epochs",
        "n",
        "Top-1",
        "Top-5",
        "Params",
        "Train(s)",
        "sources",
    ]
    display_cols = [c for c in header if c in agg.columns]
    lines = [
        "| " + " | ".join(display_cols) + " |",
        "|" + "|".join(["---"] * len(display_cols)) + "|",
    ]
    for _, row in agg.iterrows():
        values = []
        for col in display_cols:
            value = row[col]
            values.append("-" if pd.isna(value) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    text = "\n".join(lines)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"Saved: {out_path}")
    print(text)


if __name__ == "__main__":
    main()
