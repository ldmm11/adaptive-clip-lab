"""生成附录的逐 seed 结果表（Markdown），数字全部取自 experiments/results/*.csv。

只做展示，不做选择：每行是一个方法在某个数据集上 5 个 seed 的 Top-1（val 协议选轮后的
测试集准确率），最后一列是 mean ± std（样本标准差，与 `summarize_ci.py` 一致）。
zero-shot 与 seed 无关，因此 seed 列留空，只在末列给出数值。

用法：
    python scripts/per_seed_table.py
    python scripts/per_seed_table.py --out reports/appendix_per_seed.md
"""

import argparse
from pathlib import Path

import pandas as pd

RESULTS = Path("experiments/results")
PCT = 100.0

# (显示名, CSV, method tag)；tag 为 None 表示该行来自其他文件（zero-shot / 线性头）
# 方法项可带第三个元素指定另一个 CSV（文本塔消融存在 validation_text_lora.csv）
DATASETS = [
    (
        "CIFAR-100",
        "cifar100",
        "validation_cifar.csv",
        [
            ("CoOp", "coop_cifar_val"),
            ("CLIP-Adapter", "clip_adapter_cifar_val"),
            ("LoRA + text head (frozen)", "lora_cifar_textF_val"),
            ("LoRA + text head ($\\eta=10^{-4}$)", "lora_head_textft1e4_val"),
            ("LoRA + linear head (random)", "lora_head_random_val"),
            ("LoRA, text tower only", "lora_cifar_texttower_val", "validation_text_lora.csv"),
            ("LoRA, image + text tower", "lora_cifar_dual_text_val", "validation_text_lora.csv"),
        ],
    ),
    (
        "Flowers102",
        "flowers102",
        "validation_flowers.csv",
        [
            ("CoOp", "coop_flowers_val40"),
            ("CLIP-Adapter", "clip_adapter_flowers_val50"),
            ("LoRA + text head (frozen)", "lora_flowers_textF_val"),
            ("LoRA + text head ($\\eta=10^{-4}$)", "lora_flowers_textft1e4_val"),
            ("LoRA + linear head (random)", "lora_flowers_random_val"),
            ("LoRA, text tower only", "lora_flowers_texttower_val", "validation_text_lora.csv"),
            ("LoRA, image + text tower", "lora_flowers_dual_text_val", "validation_text_lora.csv"),
        ],
    ),
    (
        "DTD",
        "dtd",
        "validation_dtd.csv",
        [
            ("CoOp", "coop_dtd_val40"),
            ("CLIP-Adapter", "clip_adapter_dtd_val50"),
            ("LoRA + text head (frozen)", "lora_dtd_textF_val"),
            ("LoRA + text head ($\\eta=10^{-4}$)", "lora_dtd_textft1e4_val"),
            ("LoRA + linear head (random)", "lora_dtd_random_val"),
            ("LoRA, text tower only", "lora_dtd_texttower_val", "validation_text_lora.csv"),
            ("LoRA, image + text tower", "lora_dtd_dual_text_val", "validation_text_lora.csv"),
        ],
    ),
]

COLUMNS = ["Method", "seed 0", "seed 1", "seed 2", "seed 3", "seed 4", "mean ± std"]


def per_seed(values):
    """[值] -> 逗号分隔的 seed 列 + mean ± std 列。"""
    series = pd.Series(values, dtype=float)
    cells = [f"{v * PCT:.2f}" for v in series]
    cells += [""] * (5 - len(cells))
    return cells + [f"{series.mean() * PCT:.2f} ± {series.std() * PCT:.2f}"]


def row(label, cells):
    return f"| {label} | " + " | ".join(cells) + " |"


def build_table(display, dataset_key, csv_name, methods):
    zero = pd.read_csv(RESULTS / "zero_shot.csv")
    zero_top1 = zero[zero.dataset == dataset_key].top1.mean()

    probe = pd.read_csv(RESULTS / "linear_probe.csv")
    probe["shots"] = pd.to_numeric(probe["shots"], errors="coerce")
    probe_rows = probe[(probe.dataset == dataset_key) & (probe.shots == 16)].sort_values("seed")

    val = pd.read_csv(RESULTS / csv_name)
    lines = [
        f"**{display}**",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|---|---:|---:|---:|---:|---:|---:|",
        row("Zero-shot", [""] * 5 + [f"{zero_top1 * PCT:.2f}"]),
        row("Linear probe (16-shot)", per_seed(probe_rows.top1)),
    ]
    cached = {csv_name: val}
    for method in methods:
        label, tag = method[0], method[1]
        csv_for = method[2] if len(method) > 2 else csv_name
        if csv_for not in cached:
            cached[csv_for] = pd.read_csv(RESULTS / csv_for)
        rows = cached[csv_for]
        rows = rows[rows.method == tag].sort_values("seed")
        if len(rows) != 5:
            raise SystemExit(f"{display} / {tag}: 期望 5 个 seed，实际 {len(rows)}")
        lines.append(row(label, per_seed(rows.test_top1_at_best)))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    tables = [build_table(*spec) for spec in DATASETS]
    text = (
        "# 附录 A：逐 seed 结果（Top-1 %，val 选轮后的测试集准确率）\n\n"
        "> 由 `scripts/per_seed_table.py` 从 `experiments/results/*.csv` 直接生成，"
        "不要手工改数字；zero-shot 与 seed 无关，故 seed 列留空。\n\n" + "\n\n".join(tables) + "\n"
    )
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Saved: {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
