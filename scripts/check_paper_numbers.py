"""核对论文草稿里的数字是否与 experiments/results 下的 CSV 一致。

用法：
    python scripts/check_paper_numbers.py
    python scripts/check_paper_numbers.py --draft reports/P1_draft.md

规则：CSV 是唯一事实来源。脚本从 CSV 重新算出每个被引用的准确率与差值，
再在草稿正文里查找对应字符串（保留两位小数，个别处允许一位小数）。
有任何一项找不到即以退出码 1 结束，便于在提交前当作检查关卡使用。
"""

import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

RESULTS = Path("experiments/results")
PCT = 100.0


def load(name):
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"缺少结果文件：{path}")
    return pd.read_csv(path)


def mean_pct(df, method, column="test_top1_at_best"):
    rows = df[df.method == method]
    if rows.empty:
        raise SystemExit(f"在 CSV 中找不到 method={method}")
    return rows[column].mean() * PCT


def build_expectations():
    """返回 [(说明, 数值, 允许的小数位)]，数值单位为百分点。"""
    exp = []

    zero = load("zero_shot.csv")
    for dataset, label in [("cifar100", "zero-shot CIFAR"), ("flowers102", "zero-shot Flowers")]:
        rows = zero[zero.dataset == dataset]
        exp.append((f"{label} Top-1", rows.top1.mean() * PCT, (2,)))
        exp.append((f"{label} Top-5", rows.top5.mean() * PCT, (2,)))

    probe = load("linear_probe.csv")
    probe["shots"] = pd.to_numeric(probe["shots"], errors="coerce")
    probe16 = probe[probe.shots == 16]
    for dataset, label in [("cifar100", "linear probe CIFAR"), ("flowers102", "linear probe Flowers")]:
        rows = probe16[probe16.dataset == dataset]
        exp.append((f"{label} Top-1", rows.top1.mean() * PCT, (2,)))
        exp.append((f"{label} Top-5", rows.top5.mean() * PCT, (2,)))

    cifar = load("validation_cifar.csv")
    flowers = load("validation_flowers.csv")
    exp += [
        ("CoOp CIFAR Top-1", mean_pct(cifar, "coop_cifar_val"), (2,)),
        ("CoOp CIFAR Top-5", mean_pct(cifar, "coop_cifar_val", "test_top5_at_best"), (2,)),
        ("CLIP-Adapter CIFAR Top-1", mean_pct(cifar, "clip_adapter_cifar_val"), (2,)),
        ("CLIP-Adapter CIFAR Top-5", mean_pct(cifar, "clip_adapter_cifar_val", "test_top5_at_best"), (2,)),
        ("LoRA 文本头冻结 CIFAR Top-1", mean_pct(cifar, "lora_cifar_textF_val"), (2,)),
        ("LoRA 文本头冻结 CIFAR Top-5", mean_pct(cifar, "lora_cifar_textF_val", "test_top5_at_best"), (2,)),
        ("CoOp Flowers Top-1", mean_pct(flowers, "coop_flowers_val40"), (2,)),
        ("CoOp Flowers Top-5", mean_pct(flowers, "coop_flowers_val40", "test_top5_at_best"), (2,)),
        ("CLIP-Adapter Flowers Top-1", mean_pct(flowers, "clip_adapter_flowers_val50"), (2,)),
        ("CLIP-Adapter Flowers Top-5", mean_pct(flowers, "clip_adapter_flowers_val50", "test_top5_at_best"), (2,)),
        ("LoRA 随机头 Flowers Top-1", mean_pct(flowers, "lora_flowers_random_val"), (2,)),
        ("LoRA 随机头 Flowers Top-5", mean_pct(flowers, "lora_flowers_random_val", "test_top5_at_best"), (2,)),
        ("LoRA 文本头冻结 Flowers Top-1", mean_pct(flowers, "lora_flowers_textF_val"), (2,)),
        ("LoRA 文本头冻结 Flowers Top-5", mean_pct(flowers, "lora_flowers_textF_val", "test_top5_at_best"), (2,)),
    ]

    head = load("head_val.csv")
    head_f = load("head_flowers_val.csv")
    exp += [
        ("文本头 1e-4 CIFAR Top-1", mean_pct(head, "lora_head_textft1e4_val", "top1"), (2,)),
        ("文本头 1e-4 CIFAR Top-5", mean_pct(head, "lora_head_textft1e4_val", "top5"), (2,)),
        ("文本头 1e-2 CIFAR Top-1", mean_pct(head, "lora_head_textft1e2_val", "top1"), (2,)),
        ("随机头 CIFAR Top-1", mean_pct(head, "lora_head_random_val", "top1"), (2,)),
        ("随机头 CIFAR Top-5", mean_pct(head, "lora_head_random_val", "top5"), (2,)),
        ("文本头 1e-4 Flowers Top-1", mean_pct(head_f, "lora_flowers_textft1e4_val", "top1"), (2,)),
        ("文本头 1e-4 Flowers Top-5", mean_pct(head_f, "lora_flowers_textft1e4_val", "top5"), (2,)),
    ]

    abl = load("ablation_val.csv")
    for method, label in [
        ("lora_abl_outproj_val", "out_proj only"),
        ("lora_abl_mlp_val", "MLP only"),
        ("lora_abl_r2_val", "rank 2"),
        ("lora_abl_r4_val", "rank 4"),
        ("lora_abl_r16_val", "rank 16"),
        ("lora_abl_a8_val", "alpha 8"),
        ("lora_abl_a32_val", "alpha 32"),
    ]:
        exp.append((f"{label} Top-1", mean_pct(abl, method, "top1"), (2,)))

    shots = load("shots_val.csv")
    shots["shots"] = pd.to_numeric(shots["shots"], errors="coerce")
    for k in (1, 2, 4, 8, 16):
        exp.append((f"{k}-shot Top-1", shots.loc[shots.shots == k, "top1"].mean() * PCT, (2,)))

    align = load("prototype_alignment.csv")
    for dataset, label in [("cifar100", "CIFAR"), ("flowers102", "Flowers")]:
        row = align[align.dataset == dataset].iloc[0]
        exp.append((f"NCM {label} Top-1", float(row.ncm_top1), (2,)))
        exp.append((f"text NN sim {label}", float(row.text_nn_sim), (3,)))
        exp.append((f"image NN sim {label}", float(row.image_nn_sim), (3,)))

    anatomy = load("error_anatomy_summary.csv")
    for dataset, label in [("cifar100", "CIFAR"), ("flowers102", "Flowers")]:
        row = anatomy[anatomy.dataset == dataset].iloc[0]
        exp.append((f"逐类 Spearman rho {label}", float(row.spearman_rho), (3,)))
        exp.append((f"逐类 Spearman p {label}", float(row.spearman_p), (2,)))
        exp.append((f"高歧义类 Δ {label}", abs(float(row.mean_delta_high)), (2,)))
        exp.append((f"其余类 Δ {label}", abs(float(row.mean_delta_rest)), (2,)))

    return exp


def build_deltas(values):
    """由已算出的准确率推主要差值，避免草稿手算。"""
    v = dict(values)
    return [
        ("随机头 − 冻结文本头（CIFAR）", v["随机头 CIFAR Top-1"] - v["LoRA 文本头冻结 CIFAR Top-1"], (2,)),
        ("文本头 1e-4 − 冻结（CIFAR）", v["文本头 1e-4 CIFAR Top-1"] - v["LoRA 文本头冻结 CIFAR Top-1"], (2,)),
        ("文本头 1e-2 − 冻结（CIFAR）", v["文本头 1e-2 CIFAR Top-1"] - v["LoRA 文本头冻结 CIFAR Top-1"], (2,)),
        ("随机头 − 冻结文本头（Flowers）", v["LoRA 随机头 Flowers Top-1"] - v["LoRA 文本头冻结 Flowers Top-1"], (2,)),
        ("随机头 − 文本头 1e-4（Flowers）", v["LoRA 随机头 Flowers Top-1"] - v["文本头 1e-4 Flowers Top-1"], (2,)),
        ("LoRA − CLIP-Adapter（CIFAR）", v["LoRA 文本头冻结 CIFAR Top-1"] - v["CLIP-Adapter CIFAR Top-1"], (2,)),
        ("LoRA − CLIP-Adapter（Flowers）", v["LoRA 随机头 Flowers Top-1"] - v["CLIP-Adapter Flowers Top-1"], (2,)),
        ("LoRA − CoOp（CIFAR）", v["LoRA 文本头冻结 CIFAR Top-1"] - v["CoOp CIFAR Top-1"], (2,)),
        ("LoRA − CoOp（Flowers）", v["LoRA 随机头 Flowers Top-1"] - v["CoOp Flowers Top-1"], (2,)),
        ("zero-shot − 线性头（CIFAR）", v["zero-shot CIFAR Top-1"] - v["linear probe CIFAR Top-1"], (2, 1)),
        ("线性头 − zero-shot（Flowers）", v["linear probe Flowers Top-1"] - v["zero-shot Flowers Top-1"], (2, 1)),
        ("1-shot − zero-shot（CIFAR）", v["1-shot Top-1"] - v["zero-shot CIFAR Top-1"], (2,)),
        ("16-shot − 1-shot（CIFAR）", v["16-shot Top-1"] - v["1-shot Top-1"], (2,)),
        ("最好头 − 最差头（CIFAR）", v["文本头 1e-4 CIFAR Top-1"] - v["随机头 CIFAR Top-1"], (2,)),
        ("NCM − zero-shot（CIFAR）", v["NCM CIFAR Top-1"] - v["zero-shot CIFAR Top-1"], (2,)),
        ("NCM − zero-shot（Flowers）", v["NCM Flowers Top-1"] - v["zero-shot Flowers Top-1"], (2,)),
    ]


def find_number(draft, value, decimals):
    """在草稿中找这个数；允许正负号写法不同（ASCII '-' 与 Unicode '−'）。"""
    for digits in decimals:
        base = f"{abs(value):.{digits}f}"
        for sign in ("", "-", "\u2212"):
            needle = sign + base
            pattern = r"(?<![\d.])" + re.escape(needle) + r"(?![\d])"
            if re.search(pattern, draft):
                return needle
    return None


def check(draft_path):
    draft = Path(draft_path).read_text(encoding="utf-8")
    expectations = build_expectations()
    values = {label: value for label, value, _ in expectations}
    rows = expectations + build_deltas(values)

    missing = []
    for label, value, decimals in rows:
        expect = f"{abs(value):.{decimals[0]}f}"
        if math.isnan(value):
            missing.append((label, "CSV 中为 NaN，检查筛选条件"))
            print(f"[{'nan':7s}] {label:32s} {expect}")
            continue
        hit = find_number(draft, value, decimals)
        status = "ok" if hit else "missing"
        if not hit:
            missing.append((label, expect))
        print(f"[{status:7s}] {label:32s} {expect}")

    print()
    if missing:
        print(f"{len(missing)} 项与 CSV 不一致或在草稿中找不到：")
        for label, expect in missing:
            print(f"  - {label}: CSV = {expect}")
        return 1
    print(f"全部 {len(rows)} 项数字与 CSV 一致。")
    return 0


def main():
    parser = argparse.ArgumentParser(description="核对草稿数字与结果 CSV 是否一致")
    parser.add_argument("--draft", default="reports/P1_draft.md", help="草稿路径")
    args = parser.parse_args()
    sys.exit(check(args.draft))


if __name__ == "__main__":
    main()
