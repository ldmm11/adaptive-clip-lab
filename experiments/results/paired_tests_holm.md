# 配对检验的 Holm 校正（敏感性检查）

- 来源：`experiments/results/paired_tests.md` 的 p(t)；按数据集分组做 Holm 校正（每个数据集内所有成对比较为一族）。
- 用途：回应「多重比较未校正」。主结论的稳健性看核心对比校正后是否仍显著；小差距的显著性不作为论据。
- 注意：Holm 假设同族内检验独立或正相关，这里 100+ 对比较共享同一组 5 个 seed，校正偏保守；仅作参考。

## cifar100

共 91 对比较；原始 p<0.05 显著 83 对；Holm 校正后仍显著 51 对。

| A | B | 差值 | p(t) | p(Holm) | 原始显著 | 校正后显著 |
|---|---|---:|---:|---:|---|---|
| clip_adapter_cifar_val | coop_cifar_val | +2.19 | 0.0028 | 0.0896 | 是 | 否 |
| clip_adapter_cifar_val | linear_probe | +3.44 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_cifar_val | lora_abl_a32_val | -3.39 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_cifar_val | lora_abl_a8_val | -2.75 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_cifar_val | lora_abl_mlp_val | -2.88 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_cifar_val | lora_abl_outproj_val | -1.56 | 0.0024 | 0.0792 | 是 | 否 |
| clip_adapter_cifar_val | lora_abl_r16_val | -3.53 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_cifar_val | lora_abl_r2_val | -2.32 | 0.0001 | 0.0073 | 是 | 是 |
| clip_adapter_cifar_val | lora_abl_r4_val | -2.63 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_cifar_val | lora_cifar_textF_val | -3.09 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_cifar_val | lora_head_random_val | -1.22 | 0.0041 | 0.1148 | 是 | 否 |
| clip_adapter_cifar_val | lora_head_textft1e4_val | -3.84 | 0.0000 | 0.0000 | 是 | 是 |
| coop_cifar_val | linear_probe | +1.25 | 0.0473 | 0.4917 | 是 | 否 |
| coop_cifar_val | lora_abl_a32_val | -5.59 | 0.0001 | 0.0073 | 是 | 是 |
| coop_cifar_val | lora_abl_a8_val | -4.94 | 0.0001 | 0.0073 | 是 | 是 |
| coop_cifar_val | lora_abl_mlp_val | -5.08 | 0.0001 | 0.0073 | 是 | 是 |
| coop_cifar_val | lora_abl_outproj_val | -3.75 | 0.0015 | 0.0570 | 是 | 否 |
| coop_cifar_val | lora_abl_r16_val | -5.72 | 0.0001 | 0.0073 | 是 | 是 |
| coop_cifar_val | lora_abl_r2_val | -4.51 | 0.0003 | 0.0171 | 是 | 是 |
| coop_cifar_val | lora_abl_r4_val | -4.82 | 0.0002 | 0.0124 | 是 | 是 |
| coop_cifar_val | lora_cifar_textF_val | -5.28 | 0.0001 | 0.0073 | 是 | 是 |
| coop_cifar_val | lora_head_random_val | -3.41 | 0.0011 | 0.0484 | 是 | 是 |
| coop_cifar_val | lora_head_textft1e2_val | -1.55 | 0.0397 | 0.4764 | 是 | 否 |
| coop_cifar_val | lora_head_textft1e4_val | -6.03 | 0.0002 | 0.0124 | 是 | 是 |
| linear_probe | lora_abl_a32_val | -6.84 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_abl_a8_val | -6.19 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_abl_mlp_val | -6.33 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_abl_outproj_val | -5.01 | 0.0001 | 0.0073 | 是 | 是 |
| linear_probe | lora_abl_r16_val | -6.97 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_abl_r2_val | -5.76 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_abl_r4_val | -6.07 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_cifar_textF_val | -6.53 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_head_random_val | -4.66 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_head_textft1e2_val | -2.80 | 0.0011 | 0.0484 | 是 | 是 |
| linear_probe | lora_head_textft1e4_val | -7.28 | 0.0000 | 0.0000 | 是 | 是 |
| lora_abl_a32_val | lora_abl_a8_val | +0.65 | 0.0032 | 0.0930 | 是 | 否 |
| lora_abl_a32_val | lora_abl_mlp_val | +0.51 | 0.0030 | 0.0930 | 是 | 否 |
| lora_abl_a32_val | lora_abl_outproj_val | +1.83 | 0.0020 | 0.0720 | 是 | 否 |
| lora_abl_a32_val | lora_abl_r2_val | +1.08 | 0.0011 | 0.0484 | 是 | 是 |
| lora_abl_a32_val | lora_abl_r4_val | +0.77 | 0.0001 | 0.0073 | 是 | 是 |
| lora_abl_a32_val | lora_cifar_textF_val | +0.30 | 0.0002 | 0.0124 | 是 | 是 |
| lora_abl_a32_val | lora_head_random_val | +2.17 | 0.0002 | 0.0124 | 是 | 是 |
| lora_abl_a32_val | lora_head_textft1e2_val | +4.03 | 0.0003 | 0.0171 | 是 | 是 |
| lora_abl_a32_val | lora_head_textft1e4_val | -0.44 | 0.0131 | 0.2489 | 是 | 否 |
| lora_abl_a8_val | lora_abl_outproj_val | +1.19 | 0.0200 | 0.3298 | 是 | 否 |
| lora_abl_a8_val | lora_abl_r16_val | -0.78 | 0.0044 | 0.1148 | 是 | 否 |
| lora_abl_a8_val | lora_abl_r2_val | +0.43 | 0.0447 | 0.4917 | 是 | 否 |
| lora_abl_a8_val | lora_cifar_textF_val | -0.34 | 0.0245 | 0.3675 | 是 | 否 |
| lora_abl_a8_val | lora_head_random_val | +1.53 | 0.0010 | 0.0450 | 是 | 是 |
| lora_abl_a8_val | lora_head_textft1e2_val | +3.39 | 0.0007 | 0.0357 | 是 | 是 |
| lora_abl_a8_val | lora_head_textft1e4_val | -1.09 | 0.0049 | 0.1176 | 是 | 否 |
| lora_abl_mlp_val | lora_abl_outproj_val | +1.32 | 0.0092 | 0.1840 | 是 | 否 |
| lora_abl_mlp_val | lora_abl_r16_val | -0.64 | 0.0045 | 0.1148 | 是 | 否 |
| lora_abl_mlp_val | lora_abl_r2_val | +0.57 | 0.0464 | 0.4917 | 是 | 否 |
| lora_abl_mlp_val | lora_cifar_textF_val | -0.21 | 0.0282 | 0.3948 | 是 | 否 |
| lora_abl_mlp_val | lora_head_random_val | +1.66 | 0.0003 | 0.0171 | 是 | 是 |
| lora_abl_mlp_val | lora_head_textft1e2_val | +3.52 | 0.0003 | 0.0171 | 是 | 是 |
| lora_abl_mlp_val | lora_head_textft1e4_val | -0.95 | 0.0013 | 0.0520 | 是 | 否 |
| lora_abl_outproj_val | lora_abl_r16_val | -1.96 | 0.0021 | 0.0720 | 是 | 否 |
| lora_abl_outproj_val | lora_abl_r4_val | -1.06 | 0.0194 | 0.3298 | 是 | 否 |
| lora_abl_outproj_val | lora_cifar_textF_val | -1.53 | 0.0049 | 0.1176 | 是 | 否 |
| lora_abl_outproj_val | lora_head_textft1e2_val | +2.20 | 0.0074 | 0.1554 | 是 | 否 |
| lora_abl_outproj_val | lora_head_textft1e4_val | -2.28 | 0.0009 | 0.0441 | 是 | 是 |
| lora_abl_r16_val | lora_abl_r2_val | +1.21 | 0.0009 | 0.0441 | 是 | 是 |
| lora_abl_r16_val | lora_abl_r4_val | +0.90 | 0.0000 | 0.0000 | 是 | 是 |
| lora_abl_r16_val | lora_cifar_textF_val | +0.44 | 0.0013 | 0.0520 | 是 | 否 |
| lora_abl_r16_val | lora_head_random_val | +2.31 | 0.0001 | 0.0073 | 是 | 是 |
| lora_abl_r16_val | lora_head_textft1e2_val | +4.17 | 0.0004 | 0.0212 | 是 | 是 |
| lora_abl_r16_val | lora_head_textft1e4_val | -0.31 | 0.0358 | 0.4654 | 是 | 否 |
| lora_abl_r2_val | lora_cifar_textF_val | -0.77 | 0.0066 | 0.1452 | 是 | 否 |
| lora_abl_r2_val | lora_head_random_val | +1.10 | 0.0132 | 0.2489 | 是 | 否 |
| lora_abl_r2_val | lora_head_textft1e2_val | +2.96 | 0.0030 | 0.0930 | 是 | 否 |
| lora_abl_r2_val | lora_head_textft1e4_val | -1.52 | 0.0020 | 0.0720 | 是 | 否 |
| lora_abl_r4_val | lora_cifar_textF_val | -0.46 | 0.0008 | 0.0400 | 是 | 是 |
| lora_abl_r4_val | lora_head_random_val | +1.41 | 0.0009 | 0.0441 | 是 | 是 |
| lora_abl_r4_val | lora_head_textft1e2_val | +3.27 | 0.0011 | 0.0484 | 是 | 是 |
| lora_abl_r4_val | lora_head_textft1e4_val | -1.21 | 0.0009 | 0.0441 | 是 | 是 |
| lora_cifar_textF_val | lora_head_random_val | +1.87 | 0.0002 | 0.0124 | 是 | 是 |
| lora_cifar_textF_val | lora_head_textft1e2_val | +3.73 | 0.0004 | 0.0212 | 是 | 是 |
| lora_cifar_textF_val | lora_head_textft1e4_val | -0.75 | 0.0017 | 0.0629 | 是 | 否 |
| lora_head_random_val | lora_head_textft1e2_val | +1.86 | 0.0042 | 0.1148 | 是 | 否 |
| lora_head_random_val | lora_head_textft1e4_val | -2.62 | 0.0001 | 0.0073 | 是 | 是 |
| lora_head_textft1e2_val | lora_head_textft1e4_val | -4.48 | 0.0001 | 0.0073 | 是 | 是 |

## flowers102

共 15 对比较；原始 p<0.05 显著 13 对；Holm 校正后仍显著 12 对。

| A | B | 差值 | p(t) | p(Holm) | 原始显著 | 校正后显著 |
|---|---|---:|---:|---:|---|---|
| clip_adapter_flowers_val50 | coop_flowers_val40 | +1.00 | 0.0077 | 0.0315 | 是 | 是 |
| clip_adapter_flowers_val50 | linear_probe | +1.54 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_flowers_val50 | lora_flowers_random_val | -2.82 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_flowers_val50 | lora_flowers_textF_val | +2.37 | 0.0001 | 0.0008 | 是 | 是 |
| coop_flowers_val40 | lora_flowers_random_val | -3.82 | 0.0000 | 0.0000 | 是 | 是 |
| coop_flowers_val40 | lora_flowers_textF_val | +1.37 | 0.0024 | 0.0144 | 是 | 是 |
| coop_flowers_val40 | lora_flowers_textft1e4_val | -0.83 | 0.0169 | 0.0507 | 是 | 否 |
| linear_probe | lora_flowers_random_val | -4.36 | 0.0000 | 0.0000 | 是 | 是 |
| linear_probe | lora_flowers_textF_val | +0.84 | 0.0063 | 0.0315 | 是 | 是 |
| linear_probe | lora_flowers_textft1e4_val | -1.36 | 0.0001 | 0.0008 | 是 | 是 |
| lora_flowers_random_val | lora_flowers_textF_val | +5.19 | 0.0000 | 0.0000 | 是 | 是 |
| lora_flowers_random_val | lora_flowers_textft1e4_val | +2.99 | 0.0000 | 0.0000 | 是 | 是 |
| lora_flowers_textF_val | lora_flowers_textft1e4_val | -2.20 | 0.0000 | 0.0000 | 是 | 是 |

## dtd

共 36 对比较；原始 p<0.05 显著 27 对；Holm 校正后仍显著 14 对。

| A | B | 差值 | p(t) | p(Holm) | 原始显著 | 校正后显著 |
|---|---|---:|---:|---:|---|---|
| clip_adapter_dtd_val20 | coop_dtd_val20 | +5.22 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_dtd_val20 | coop_dtd_val40 | +3.55 | 0.0001 | 0.0034 | 是 | 是 |
| clip_adapter_dtd_val20 | linear_probe | +3.38 | 0.0008 | 0.0232 | 是 | 是 |
| clip_adapter_dtd_val20 | lora_dtd_textF_val | +1.82 | 0.0173 | 0.2595 | 是 | 否 |
| clip_adapter_dtd_val20 | lora_dtd_textft1e2_val | +1.54 | 0.0141 | 0.2256 | 是 | 否 |
| clip_adapter_dtd_val50 | coop_dtd_val20 | +5.34 | 0.0000 | 0.0000 | 是 | 是 |
| clip_adapter_dtd_val50 | coop_dtd_val40 | +3.67 | 0.0001 | 0.0034 | 是 | 是 |
| clip_adapter_dtd_val50 | linear_probe | +3.50 | 0.0014 | 0.0350 | 是 | 是 |
| clip_adapter_dtd_val50 | lora_dtd_textF_val | +1.94 | 0.0094 | 0.1598 | 是 | 否 |
| clip_adapter_dtd_val50 | lora_dtd_textft1e2_val | +1.66 | 0.0201 | 0.2814 | 是 | 否 |
| coop_dtd_val20 | coop_dtd_val40 | -1.67 | 0.0024 | 0.0528 | 是 | 否 |
| coop_dtd_val20 | linear_probe | -1.84 | 0.0052 | 0.0988 | 是 | 否 |
| coop_dtd_val20 | lora_dtd_random_val | -5.93 | 0.0004 | 0.0124 | 是 | 是 |
| coop_dtd_val20 | lora_dtd_textF_val | -3.40 | 0.0009 | 0.0252 | 是 | 是 |
| coop_dtd_val20 | lora_dtd_textft1e2_val | -3.68 | 0.0014 | 0.0350 | 是 | 是 |
| coop_dtd_val20 | lora_dtd_textft1e4_val | -5.13 | 0.0002 | 0.0064 | 是 | 是 |
| coop_dtd_val40 | lora_dtd_random_val | -4.26 | 0.0021 | 0.0483 | 是 | 是 |
| coop_dtd_val40 | lora_dtd_textF_val | -1.73 | 0.0039 | 0.0780 | 是 | 否 |
| coop_dtd_val40 | lora_dtd_textft1e2_val | -2.01 | 0.0218 | 0.2834 | 是 | 否 |
| coop_dtd_val40 | lora_dtd_textft1e4_val | -3.46 | 0.0010 | 0.0260 | 是 | 是 |
| linear_probe | lora_dtd_random_val | -4.09 | 0.0009 | 0.0252 | 是 | 是 |
| linear_probe | lora_dtd_textF_val | -1.56 | 0.0072 | 0.1296 | 是 | 否 |
| linear_probe | lora_dtd_textft1e2_val | -1.84 | 0.0371 | 0.3710 | 是 | 否 |
| linear_probe | lora_dtd_textft1e4_val | -3.29 | 0.0004 | 0.0124 | 是 | 是 |
| lora_dtd_random_val | lora_dtd_textF_val | +2.52 | 0.0274 | 0.3014 | 是 | 否 |
| lora_dtd_random_val | lora_dtd_textft1e2_val | +2.25 | 0.0249 | 0.2988 | 是 | 否 |
| lora_dtd_textF_val | lora_dtd_textft1e4_val | -1.73 | 0.0027 | 0.0567 | 是 | 否 |
