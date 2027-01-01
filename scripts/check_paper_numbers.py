"""核对论文草稿里的数字是否与 experiments/results 下的 CSV 一致。

用法：
    python scripts/check_paper_numbers.py
    python scripts/check_paper_numbers.py --draft reports/P1_draft.md
    python scripts/check_paper_numbers.py --cross-check      # 压缩版/附录对主稿的数字溯源

规则：CSV 是唯一事实来源。脚本从 CSV 重新算出每个被引用的准确率与差值，
再在草稿正文里查找对应字符串（保留两位小数，个别处允许一位小数）。
有任何一项找不到即以退出码 1 结束，便于在提交前当作检查关卡使用。

`--cross-check` 是补充关卡：投稿版（P1_icme.md）与附录是在主稿上手工压缩出来的，
它们出现的每个小数都必须能在主稿里找到，否则说明压缩时手抄错了数或主稿忘了同步。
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
    for dataset, label in [("cifar100", "zero-shot CIFAR"), ("flowers102", "zero-shot Flowers"), ("dtd", "zero-shot DTD"), ("cars", "zero-shot Cars")]:
        rows = zero[zero.dataset == dataset]
        exp.append((f"{label} Top-1", rows.top1.mean() * PCT, (2,)))
        exp.append((f"{label} Top-5", rows.top5.mean() * PCT, (2,)))

    probe = load("linear_probe.csv")
    probe["shots"] = pd.to_numeric(probe["shots"], errors="coerce")
    probe16 = probe[probe.shots == 16]
    for dataset, label in [("cifar100", "linear probe CIFAR"), ("flowers102", "linear probe Flowers"), ("dtd", "linear probe DTD"), ("cars", "linear probe Cars")]:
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

    dtd = load("validation_dtd.csv")
    exp += [
        ("CoOp DTD Top-1", mean_pct(dtd, "coop_dtd_val40"), (2,)),
        ("CoOp DTD Top-5", mean_pct(dtd, "coop_dtd_val40", "test_top5_at_best"), (2,)),
        ("CLIP-Adapter DTD Top-1", mean_pct(dtd, "clip_adapter_dtd_val50"), (2,)),
        ("CLIP-Adapter DTD Top-5", mean_pct(dtd, "clip_adapter_dtd_val50", "test_top5_at_best"), (2,)),
        ("LoRA 文本头冻结 DTD Top-1", mean_pct(dtd, "lora_dtd_textF_val"), (2,)),
        ("LoRA 文本头冻结 DTD Top-5", mean_pct(dtd, "lora_dtd_textF_val", "test_top5_at_best"), (2,)),
        ("LoRA 文本头 1e-4 DTD Top-1", mean_pct(dtd, "lora_dtd_textft1e4_val"), (2,)),
        ("LoRA 文本头 1e-4 DTD Top-5", mean_pct(dtd, "lora_dtd_textft1e4_val", "test_top5_at_best"), (2,)),
        ("LoRA 文本头 1e-2 DTD Top-1", mean_pct(dtd, "lora_dtd_textft1e2_val"), (2,)),
        ("LoRA 随机头 DTD Top-1", mean_pct(dtd, "lora_dtd_random_val"), (2,)),
        ("LoRA 随机头 DTD Top-5", mean_pct(dtd, "lora_dtd_random_val", "test_top5_at_best"), (2,)),
    ]

    cars = load("validation_cars.csv")
    exp += [
        ("CoOp Cars Top-1", mean_pct(cars, "coop_cars_val20", "test_top1_at_best"), (2,)),
        ("CoOp Cars Top-5", mean_pct(cars, "coop_cars_val20", "test_top5_at_best"), (2,)),
        ("CLIP-Adapter Cars Top-1", mean_pct(cars, "clip_adapter_cars_val20", "test_top1_at_best"), (2,)),
        ("CLIP-Adapter Cars Top-5", mean_pct(cars, "clip_adapter_cars_val20", "test_top5_at_best"), (2,)),
        ("LoRA 文本头冻结 Cars Top-1", mean_pct(cars, "lora_cars_textF_val", "test_top1_at_best"), (2,)),
        ("LoRA 文本头冻结 Cars Top-5", mean_pct(cars, "lora_cars_textF_val", "test_top5_at_best"), (2,)),
        ("LoRA 文本头 1e-4 Cars Top-1", mean_pct(cars, "lora_cars_textft1e4_val", "test_top1_at_best"), (2,)),
        ("LoRA 文本头 1e-4 Cars Top-5", mean_pct(cars, "lora_cars_textft1e4_val", "test_top5_at_best"), (2,)),
        ("LoRA 文本头 1e-2 Cars Top-1", mean_pct(cars, "lora_cars_textft1e2_val", "test_top1_at_best"), (2,)),
        ("LoRA 随机头 Cars Top-1", mean_pct(cars, "lora_cars_random_val", "test_top1_at_best"), (2,)),
        ("LoRA 随机头 Cars Top-5", mean_pct(cars, "lora_cars_random_val", "test_top5_at_best"), (2,)),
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
        ("文本头 1e-2 Flowers Top-1", mean_pct(head_f, "lora_flowers_textft1e2_val", "top1"), (2,)),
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
    for dataset, label in [("cifar100", "CIFAR"), ("flowers102", "Flowers"), ("dtd", "DTD")]:
        row = align[align.dataset == dataset].iloc[0]
        exp.append((f"NCM {label} Top-1", float(row.ncm_top1), (2,)))
        exp.append((f"text NN sim {label}", float(row.text_nn_sim), (3,)))
        exp.append((f"image NN sim {label}", float(row.image_nn_sim), (3,)))

    anatomy = load("error_anatomy_summary.csv")
    per_class = load("error_anatomy.csv")
    for dataset, label in [("cifar100", "CIFAR"), ("flowers102", "Flowers"), ("dtd", "DTD")]:
        row = anatomy[anatomy.dataset == dataset].iloc[0]
        exp.append((f"逐类 Spearman rho {label}", float(row.spearman_rho), (3,)))
        exp.append((f"逐类 Spearman p {label}", float(row.spearman_p), (2,)))
        exp.append((f"高歧义类 Δ {label}", abs(float(row.mean_delta_high)), (2,)))
        exp.append((f"其余类 Δ {label}", abs(float(row.mean_delta_rest)), (2,)))
        exp.append((f"整体逐类平均 Δ {label}", abs(float(row.mean_delta)), (2,)))
        deltas = per_class.loc[per_class.dataset == dataset, "delta_ncm_minus_zs"]
        exp.append((f"逐类 Δ 中位数 {label}", abs(float(deltas.median())), (2,)))
        exp.append((f"逐类 Δ>0 比例 {label}", float((deltas > 0).mean() * PCT), (1,)))
        if dataset == "flowers102":
            exp.append((f"逐类 Δ 最大值 {label}", float(deltas.max()), (1,)))

    # 正文里引用的「逐 seed 区间」与「类名近似重名比例」
    tf = cifar.loc[cifar.method == "lora_cifar_textF_val", "test_top1_at_best"] * PCT
    rnd = head.loc[head.method == "lora_head_random_val", "top1"] * PCT
    exp.append(("文本头冻结 CIFAR 最低 seed", tf.min(), (2,)))
    exp.append(("文本头冻结 CIFAR 最高 seed", tf.max(), (2,)))
    exp.append(("随机头 CIFAR 最低 seed", rnd.min(), (2,)))
    exp.append(("随机头 CIFAR 最高 seed", rnd.max(), (2,)))

    sep = load("text_separability.csv")
    for dataset, label in [("cifar100", "CIFAR"), ("flowers102", "Flowers"), ("dtd", "DTD")]:
        row = sep[sep.dataset == dataset].iloc[0]
        exp.append((f"近似重名比例 {label}", float(row["frac_nn_gt_0.9"]) * PCT, (1,)))

    # Stanford Cars 的接入产物单独成文件（沿用 --datasets 过滤，避免覆盖三个数据集的规范 CSV）
    sep_cars = load("text_separability_cars.csv").iloc[0]
    exp.append(("近似重名比例 Cars", float(sep_cars["frac_nn_gt_0.9"]) * PCT, (1,)))
    exp.append(("text NN sim Cars", float(sep_cars["mean_nn_sim"]), (3,)))
    align_cars = load("prototype_alignment_cars.csv").iloc[0]
    exp.append(("NCM Cars Top-1", float(align_cars.ncm_top1), (2,)))
    exp.append(("image NN sim Cars", float(align_cars.image_nn_sim), (3,)))
    exp.append(("Cars Δ (NCM − zero-shot)", abs(float(align_cars.ncm_top1) - float(align_cars.zero_shot_top1)), (2,)))

    # 提示词敏感性（prompt_sensitivity.csv）
    ps = load("prompt_sensitivity.csv")
    for dataset, label in [("cifar100", "CIFAR"), ("flowers102", "Flowers"), ("dtd", "DTD")]:
        ens = ps[(ps.dataset == dataset) & (ps.kind == "ensemble")].iloc[0]
        exp.append((f"generic 集成 zero-shot {label}", float(ens.zero_shot_top1), (2,)))
    spec = ps[(ps.kind == "specific")].groupby("dataset")["zero_shot_top1"].max()
    exp.append(("Flowers 最好专用模板 zero-shot", float(spec["flowers102"]), (2,)))
    exp.append(("DTD 最好专用模板 zero-shot", float(spec["dtd"]), (2,)))

    # 诊断量随 shots 变化（diagnostic_shots.csv，每类 shots 张的 NCM − zero-shot 均值）
    dsh = load("diagnostic_shots.csv")
    for dataset, label in [("cifar100", "CIFAR"), ("flowers102", "Flowers"), ("dtd", "DTD")]:
        sub = dsh[dsh.dataset == dataset]
        for k in (1, 2, 4, 8, 16):
            exp.append((f"{k}-shot NCM − zero-shot {label}", float(sub.loc[sub.shots == k, "delta"].mean()), (2,)))
            exp.append((f"{k}-shot LP − zero-shot {label}", float(sub.loc[sub.shots == k, "lp_delta"].mean()), (2,)))
        at4 = sub.loc[sub.shots == 4]
        exp.append((f"4-shot Δ 最低 seed {label}", float(at4.delta.min()), (2,)))
        exp.append((f"4-shot Δ 最高 seed {label}", float(at4.delta.max()), (2,)))
        exp.append((f"4-shot LP Δ 最低 seed {label}", float(at4.lp_delta.min()), (2,)))
        exp.append((f"4-shot LP Δ 最高 seed {label}", float(at4.lp_delta.max()), (2,)))

    # 文本塔 LoRA 消融（validation_text_lora.csv）：只调文本塔 / 双塔
    tl = load("validation_text_lora.csv")
    for short, label in [("cifar", "CIFAR"), ("flowers", "Flowers"), ("dtd", "DTD")]:
        exp.append((f"只调文本塔 {label} Top-1", mean_pct(tl, f"lora_{short}_texttower_val"), (2,)))
        exp.append((f"双塔 {label} Top-1", mean_pct(tl, f"lora_{short}_dual_text_val"), (2,)))

    # 交替训练（validation_text_alt.csv）：同 10 轮预算，前 5 轮只训视觉塔、后 5 轮只训文本塔
    alt = load("validation_text_alt.csv")
    for short, label in [("cifar", "CIFAR"), ("flowers", "Flowers"), ("dtd", "DTD")]:
        exp.append((f"交替训练 {label} Top-1", mean_pct(alt, f"lora_{short}_alternate_val"), (2,)))

    # 等预算对照（validation_text_eqb.csv）：20 轮总预算，联合 20 轮 vs 交替 10+10
    eqb = load("validation_text_eqb.csv")
    for short, label in [("cifar", "CIFAR"), ("flowers", "Flowers")]:
        exp.append((f"20 轮联合 {label} Top-1", mean_pct(eqb, f"lora_{short}_joint20_eqb_val"), (2,)))
        exp.append((f"20 轮交替 {label} Top-1", mean_pct(eqb, f"lora_{short}_alternate20_eqb_val"), (2,)))

    # 域偏移诊断（domain_shift_diagnostic.csv）：干净基线 + 各严重度 15 个腐蚀集的均值
    ds = load("domain_shift_diagnostic.csv")
    corrupt = ds[ds.corruption != "clean"]
    clean_row = ds[ds.corruption == "clean"].iloc[0]
    exp.append(("CIFAR-100-C 干净 zero-shot", float(clean_row.zero_shot_top1), (2,)))
    exp.append(("CIFAR-100-C 干净 NCM", float(clean_row.ncm_top1), (2,)))
    exp.append(("CIFAR-100-C 干净 Δ", float(clean_row.delta), (2,)))
    for sev in (1, 2, 3, 4, 5):
        sub = corrupt[corrupt.severity == sev]
        exp.append((f"CIFAR-100-C s{sev} zero-shot", float(sub.zero_shot_top1.mean()), (2,)))
        exp.append((f"CIFAR-100-C s{sev} NCM", float(sub.ncm_top1.mean()), (2,)))
        exp.append((f"CIFAR-100-C s{sev} Δ", float(sub.delta.mean()), (2,)))
    exp.append(("CIFAR-100-C 最负 Δ", float(corrupt.delta.min()), (2,)))
    exp.append(("CIFAR-100-C 最缓 Δ", float(corrupt.delta.max()), (2,)))
    s5 = corrupt[corrupt.severity == 5]
    exp.append(("CIFAR-100-C zero-shot 掉点", float(clean_row.zero_shot_top1) - float(s5.zero_shot_top1.mean()), (2,)))
    exp.append(("CIFAR-100-C NCM 掉点", float(clean_row.ncm_top1) - float(s5.ncm_top1.mean()), (2,)))
    pix = corrupt[corrupt.corruption == "pixelate"].sort_values("severity")
    gla = corrupt[corrupt.corruption == "glass_blur"].sort_values("severity")
    exp.append(("pixelate s1 Δ", float(pix.delta.iloc[0]), (2,)))
    exp.append(("pixelate s5 Δ", float(pix.delta.iloc[-1]), (2,)))
    exp.append(("glass_blur s1 Δ", float(gla.delta.iloc[0]), (2,)))
    exp.append(("glass_blur s5 Δ", float(gla.delta.iloc[-1]), (2,)))

    # 表 7（§4.7.3）：干净 16-shot 训练 + 腐蚀测试集，两个分类头 × 5 seeds
    heads = load("validation_cifar_c_heads.csv")
    heads["corruption"] = heads.method.str.extract(r"lora_(.+)_s5_(?:textF|random)_val")[0]
    heads["head"] = heads.method.str.extract(r"lora_.+_s5_(textF|random)_val")[0]
    t7 = heads.pivot_table(
        index="corruption", columns="head", values="test_top1_at_best", aggfunc="mean"
    ) * PCT
    for corruption in sorted(t7.index):
        exp.append((f"Table 7 {corruption} 随机头", float(t7.loc[corruption, "random"]), (2,)))
        exp.append((f"Table 7 {corruption} 冻结文本头", float(t7.loc[corruption, "textF"]), (2,)))
    t7_delta = t7["textF"] - t7["random"]
    exp.append(("Table 7 平均差", float(t7_delta.mean()), (2,)))
    exp.append(("Table 7 最小差", float(t7_delta.min()), (2,)))
    exp.append(("Table 7 最大差", float(t7_delta.max()), (2,)))
    for family, label in [
        (["defocus_blur", "motion_blur", "zoom_blur"], "失焦运动类"),
        (["gaussian_noise", "shot_noise", "impulse_noise"], "噪声类"),
    ]:
        exp.append((f"Table 7 {label}最小差", float(t7_delta[family].min()), (2,)))
        exp.append((f"Table 7 {label}最大差", float(t7_delta[family].max()), (2,)))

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
        ("文本头 1e-4 − CLIP-Adapter（CIFAR）", v["文本头 1e-4 CIFAR Top-1"] - v["CLIP-Adapter CIFAR Top-1"], (2,)),
        ("Flowers 文本头微调增益", v["文本头 1e-4 Flowers Top-1"] - v["LoRA 文本头冻结 Flowers Top-1"], (2,)),
        ("随机头 − 冻结文本头（DTD）", v["LoRA 随机头 DTD Top-1"] - v["LoRA 文本头冻结 DTD Top-1"], (2,)),
        ("随机头 − 文本头 1e-4（DTD）", v["LoRA 随机头 DTD Top-1"] - v["LoRA 文本头 1e-4 DTD Top-1"], (2,)),
        ("文本头 1e-4 − 冻结（DTD）", v["LoRA 文本头 1e-4 DTD Top-1"] - v["LoRA 文本头冻结 DTD Top-1"], (2,)),
        ("文本头 1e-2 − 冻结（DTD）", v["LoRA 文本头 1e-2 DTD Top-1"] - v["LoRA 文本头冻结 DTD Top-1"], (2,)),
        ("LoRA 随机头 − CLIP-Adapter（DTD）", v["LoRA 随机头 DTD Top-1"] - v["CLIP-Adapter DTD Top-1"], (2,)),
        ("LoRA 文本头冻结 − CLIP-Adapter（DTD）", v["LoRA 文本头冻结 DTD Top-1"] - v["CLIP-Adapter DTD Top-1"], (2,)),
        ("LoRA 文本头 1e-4 − CLIP-Adapter（DTD）", v["LoRA 文本头 1e-4 DTD Top-1"] - v["CLIP-Adapter DTD Top-1"], (2,)),
        ("线性头 − zero-shot（DTD）", v["linear probe DTD Top-1"] - v["zero-shot DTD Top-1"], (2, 1)),
        ("NCM − zero-shot（DTD）", v["NCM DTD Top-1"] - v["zero-shot DTD Top-1"], (2,)),
        ("NCM − generic 集成（CIFAR）", v["NCM CIFAR Top-1"] - v["generic 集成 zero-shot CIFAR"], (2,)),
        ("NCM − 最好专用模板（Flowers）", v["NCM Flowers Top-1"] - v["Flowers 最好专用模板 zero-shot"], (2,)),
        ("NCM − 最好专用模板（DTD）", v["NCM DTD Top-1"] - v["DTD 最好专用模板 zero-shot"], (2,)),
        ("DTD 专用模板增益", v["DTD 最好专用模板 zero-shot"] - v["zero-shot DTD Top-1"], (2,)),
        ("Flowers 专用模板增益", v["Flowers 最好专用模板 zero-shot"] - v["zero-shot Flowers Top-1"], (2,)),
        ("generic 集成增益 CIFAR", v["generic 集成 zero-shot CIFAR"] - v["zero-shot CIFAR Top-1"], (2,)),
        ("generic 集成增益 Flowers", v["generic 集成 zero-shot Flowers"] - v["zero-shot Flowers Top-1"], (2,)),
        ("generic 集成增益 DTD", v["generic 集成 zero-shot DTD"] - v["zero-shot DTD Top-1"], (2,)),
        ("只调文本塔 − 图像塔（CIFAR）", v["只调文本塔 CIFAR Top-1"] - v["LoRA 文本头冻结 CIFAR Top-1"], (2,)),
        ("只调文本塔 − 图像塔（Flowers）", v["只调文本塔 Flowers Top-1"] - v["LoRA 文本头冻结 Flowers Top-1"], (2,)),
        ("只调文本塔 − 图像塔（DTD）", v["只调文本塔 DTD Top-1"] - v["LoRA 文本头冻结 DTD Top-1"], (2,)),
        ("双塔 − 更好单塔（CIFAR）", v["双塔 CIFAR Top-1"] - max(v["LoRA 文本头冻结 CIFAR Top-1"], v["只调文本塔 CIFAR Top-1"]), (2,)),
        ("双塔 − 更好单塔（Flowers）", v["双塔 Flowers Top-1"] - max(v["LoRA 文本头冻结 Flowers Top-1"], v["只调文本塔 Flowers Top-1"]), (2,)),
        ("双塔 − 更好单塔（DTD）", v["双塔 DTD Top-1"] - max(v["LoRA 文本头冻结 DTD Top-1"], v["只调文本塔 DTD Top-1"]), (2,)),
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


def check_table1(draft):
    """逐行重建表 1 的前 7 列（方法名 + 三数据集 Top-1/Top-5），要求在草稿中整行出现。

    草稿里的加粗标记 ** 先去掉再比较；参数列（最后一列）不由 CSV 决定，不在此检查。
    """
    cifar = load("validation_cifar.csv")
    flowers = load("validation_flowers.csv")
    dtd = load("validation_dtd.csv")
    cars = load("validation_cars.csv")
    head = load("head_val.csv")
    head_f = load("head_flowers_val.csv")
    zero = load("zero_shot.csv")
    probe = load("linear_probe.csv")
    probe["shots"] = pd.to_numeric(probe["shots"], errors="coerce")
    probe = probe[probe.shots == 16]
    datasets = ("cifar100", "flowers102", "dtd", "cars")

    def mean_std(values):
        return f"{values.mean() * PCT:.2f} ± {values.std() * PCT:.2f}"

    def val_cells(df, method):
        rows = df[df.method == method]
        return [mean_std(rows["test_top1_at_best"]),
                f"{rows["test_top5_at_best"].mean() * PCT:.2f}"]

    def head_cells(df, method):
        rows = df[df.method == method]
        return [mean_std(rows["top1"]), f"{rows["top5"].mean() * PCT:.2f}"]

    rows = [
        ("Zero-shot", [f"{v:.2f}" for d in datasets
                       for v in (zero[zero.dataset == d].top1.iloc[0] * PCT,
                                 zero[zero.dataset == d].top5.iloc[0] * PCT)]),
        ("Linear probe", [x for d in datasets
                          for x in (mean_std(probe[probe.dataset == d].top1),
                                    f"{probe[probe.dataset == d].top5.mean() * PCT:.2f}")]),
        ("CoOp", sum([val_cells(cifar, "coop_cifar_val"),
                       val_cells(flowers, "coop_flowers_val40"),
                       val_cells(dtd, "coop_dtd_val40"),
                       val_cells(cars, "coop_cars_val20")], [])),
        ("CLIP-Adapter", sum([val_cells(cifar, "clip_adapter_cifar_val"),
                              val_cells(flowers, "clip_adapter_flowers_val50"),
                              val_cells(dtd, "clip_adapter_dtd_val50"),
                              val_cells(cars, "clip_adapter_cars_val20")], [])),
        ("LoRA + text head (frozen)", sum([val_cells(cifar, "lora_cifar_textF_val"),
                                           val_cells(flowers, "lora_flowers_textF_val"),
                                           val_cells(dtd, "lora_dtd_textF_val"),
                                           val_cells(cars, "lora_cars_textF_val")], [])),
        (r"LoRA + text head ($\eta=10^{-4}$)", sum([head_cells(head, "lora_head_textft1e4_val"),
                                                   head_cells(head_f, "lora_flowers_textft1e4_val"),
                                                   val_cells(dtd, "lora_dtd_textft1e4_val"),
                                                   val_cells(cars, "lora_cars_textft1e4_val")], [])),
        ("LoRA + linear head (random)", sum([head_cells(head, "lora_head_random_val"),
                                             val_cells(flowers, "lora_flowers_random_val"),
                                             val_cells(dtd, "lora_dtd_random_val"),
                                             val_cells(cars, "lora_cars_random_val")], [])),
    ]

    plain = draft.replace("**", "")
    missing = []
    for label, cells in rows:
        line = "| " + label + " | " + " | ".join(cells) + " |"
        if line not in plain:
            missing.append(line)
    return len(rows) - len(missing), len(rows), missing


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

    # 附录 A 逐 seed 表：用 per_seed_table 生成每一行，要求在草稿中逐字出现
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from per_seed_table import DATASETS as SEED_TABLES, build_table

    appendix_rows = 0
    appendix_missing = []
    for spec in SEED_TABLES:
        for line in build_table(*spec).splitlines():
            if not line.startswith("| ") or line.startswith("| Method"):
                continue
            if set(line) <= set("|-: "):
                continue
            appendix_rows += 1
            if line not in draft:
                appendix_missing.append(line)
    print(f"附录 A 逐 seed 表：{appendix_rows - len(appendix_missing)}/{appendix_rows} 行与 CSV 生成结果逐字一致")

    table1_ok, table1_total, table1_missing = check_table1(draft)
    print(f"表 1 主结果：{table1_ok}/{table1_total} 行与 CSV 重新计算的结果逐格一致")

    print()
    if missing or appendix_missing or table1_missing:
        for row in table1_missing:
            print(f"  - 表 1 行不一致: {row}")
        if missing:
            print(f"{len(missing)} 项与 CSV 不一致或在草稿中找不到：")
            for label, expect in missing:
                print(f"  - {label}: CSV = {expect}")
        for line in appendix_missing:
            print(f"  - 附录行不一致: {line[:80]}")
        return 1
    print(f"全部 {len(rows)} 项数字与 CSV 一致，表 1 与附录 A 表格逐行一致。")
    return 0


def coverage(draft_path):
    """列出草稿里出现、但没有 CSV 期望值覆盖的小数，用来抓“凭记忆写的数”。

    覆盖不等于正确（覆盖只说明某个期望值按同一精度出现过），但未覆盖的小数
    必须人工看一眼：要么补进 build_expectations / build_deltas，要么改成定性表述。
    """
    draft = Path(draft_path).read_text(encoding="utf-8")
    # 去掉「§4.7」这类小节引用，避免把章节号当成数据
    draft = re.sub(r"§\s*\d+(?:\.\d+)*", " ", draft)
    expectations = build_expectations()
    values = {label: value for label, value, _ in expectations}
    rows = expectations + build_deltas(values)

    known = set()
    for _, value, decimals in rows:
        if math.isnan(value):
            continue
        for d in decimals:
            known.add(f"{abs(value):.{d}f}")

    found = re.findall(r"(?<![\d.])(\d+\.\d+)(?![\d])", draft)
    counts = {}
    for item in found:
        counts[item] = counts.get(item, 0) + 1
    unknown = sorted(
        ((k, v) for k, v in counts.items() if k not in known), key=lambda kv: (-kv[1], kv[0])
    )

    print(
        f"草稿共 {len(found)} 个小数（去重 {len(counts)} 个）；"
        f"被校验覆盖 {len(counts) - len(unknown)} 个，未覆盖 {len(unknown)} 个。\n"
    )
    for key, cnt in unknown:
        print(f"  [未覆盖] {key:>8s}  ×{cnt}")
    return 0


def cross_check(draft_path, others):
    """压缩版与附录里的每个小数都必须出现在主稿里，防止手抄漂移。

    主稿（默认 P1_draft.md）是经 CSV 关卡校验过的唯一基准；投稿版只允许从它
    挑数字，不允许出现主稿没有的新数值。
    """
    decimal = r"(?<![\d.])(\d+\.\d+)(?![\d])"
    draft = re.sub(r"§\s*\d+(?:\.\d+)*", " ", Path(draft_path).read_text(encoding="utf-8"))
    known = set(re.findall(decimal, draft))

    bad = 0
    for name in others:
        path = Path(name)
        if not path.exists():
            print(f"{name}: 文件不存在")
            bad += 1
            continue
        text = re.sub(r"§\s*\d+(?:\.\d+)*", " ", path.read_text(encoding="utf-8"))
        found = sorted(set(re.findall(decimal, text)))
        missing = [n for n in found if n not in known]
        print(f"{name}: {len(found)} 个不同小数，缺失 {len(missing)} 个")
        if not found:
            print("  [警告] 没有找到任何小数，检查路径是否正确")
        for n in missing:
            print(f"  [缺失] {n}")
        bad += len(missing)
    return 1 if bad else 0


def main():
    parser = argparse.ArgumentParser(description="核对草稿数字与结果 CSV 是否一致")
    parser.add_argument("--draft", default="reports/P1_draft.md", help="草稿路径")
    parser.add_argument(
        "--cross-check",
        nargs="*",
        metavar="MD",
        help="校验这些文件里的每个小数都出现在 --draft 中（默认为 ICME 正文与附录）",
    )
    parser.add_argument(
        "--coverage", action="store_true", help="只列出没有被 CSV 期望值覆盖的小数"
    )
    args = parser.parse_args()
    if args.cross_check is not None:
        targets = args.cross_check or ["reports/P1_icme.md", "reports/P1_icme_appendix.md"]
        sys.exit(cross_check(args.draft, targets))
    if args.coverage:
        sys.exit(coverage(args.draft))
    sys.exit(check(args.draft))


if __name__ == "__main__":
    main()
