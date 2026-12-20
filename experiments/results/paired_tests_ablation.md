# 配对显著性检验（同 seed 对比）

- 来源：validation_cifar.csv, validation_flowers.csv、linear_probe.csv
- 差值 = A − B（百分点）；bootstrap 按 seed 重采样 20,000 次，报 95% 百分位 CI；
  配对 t 检验（df=n−1）、Wilcoxon 精确检验；n=5 时 Wilcoxon 的 p 下限是 0.0625。
- 判定：bootstrap CI 不含 0 且配对 t 的 p<0.05 → 显著（非参数检验只能作参考）。

| 数据集 | A | B | n | 差值 A−B | bootstrap 95% CI | 配对 t | p(t) | p(Wilcoxon) | 显著 |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| cifar100 | lora_abl_a32_val | lora_abl_a8_val | 5 | +0.65 | [+0.47, +0.82] | +6.34 | 0.0032 | 0.0625 | 是 |
| cifar100 | lora_abl_a32_val | lora_abl_mlp_val | 5 | +0.51 | [+0.35, +0.64] | +6.41 | 0.0030 | 0.0625 | 是 |
| cifar100 | lora_abl_a32_val | lora_abl_outproj_val | 5 | +1.83 | [+1.42, +2.32] | +7.18 | 0.0020 | 0.0625 | 是 |
| cifar100 | lora_abl_a32_val | lora_abl_r16_val | 5 | -0.13 | [-0.22, -0.05] | -2.71 | 0.0536 | 0.0625 | 否 |
| cifar100 | lora_abl_a32_val | lora_abl_r2_val | 5 | +1.08 | [+0.86, +1.30] | +8.32 | 0.0011 | 0.0625 | 是 |
| cifar100 | lora_abl_a32_val | lora_abl_r4_val | 5 | +0.77 | [+0.70, +0.85] | +18.23 | 0.0001 | 0.0625 | 是 |
| cifar100 | lora_abl_a32_val | lora_cifar_textF_val | 5 | +0.30 | [+0.26, +0.35] | +12.56 | 0.0002 | 0.0625 | 是 |
| cifar100 | lora_abl_a8_val | lora_abl_mlp_val | 5 | -0.14 | [-0.34, +0.02] | -1.34 | 0.2499 | 0.3125 | 否 |
| cifar100 | lora_abl_a8_val | lora_abl_outproj_val | 5 | +1.19 | [+0.65, +1.74] | +3.74 | 0.0200 | 0.0625 | 是 |
| cifar100 | lora_abl_a8_val | lora_abl_r16_val | 5 | -0.78 | [-1.01, -0.55] | -5.79 | 0.0044 | 0.0625 | 是 |
| cifar100 | lora_abl_a8_val | lora_abl_r2_val | 5 | +0.43 | [+0.21, +0.72] | +2.89 | 0.0447 | 0.0625 | 是 |
| cifar100 | lora_abl_a8_val | lora_abl_r4_val | 5 | +0.12 | [-0.05, +0.29] | +1.25 | 0.2788 | 0.4375 | 否 |
| cifar100 | lora_abl_a8_val | lora_cifar_textF_val | 5 | -0.34 | [-0.51, -0.18] | -3.52 | 0.0245 | 0.0625 | 是 |
| cifar100 | lora_abl_mlp_val | lora_abl_outproj_val | 5 | +1.32 | [+0.86, +1.81] | +4.72 | 0.0092 | 0.0625 | 是 |
| cifar100 | lora_abl_mlp_val | lora_abl_r16_val | 5 | -0.64 | [-0.83, -0.45] | -5.75 | 0.0045 | 0.0625 | 是 |
| cifar100 | lora_abl_mlp_val | lora_abl_r2_val | 5 | +0.57 | [+0.22, +0.92] | +2.85 | 0.0464 | 0.0625 | 是 |
| cifar100 | lora_abl_mlp_val | lora_abl_r4_val | 5 | +0.26 | [+0.08, +0.44] | +2.47 | 0.0692 | 0.1250 | 否 |
| cifar100 | lora_abl_mlp_val | lora_cifar_textF_val | 5 | -0.21 | [-0.31, -0.09] | -3.37 | 0.0282 | 0.1250 | 是 |
| cifar100 | lora_abl_outproj_val | lora_abl_r16_val | 5 | -1.96 | [-2.49, -1.52] | -7.04 | 0.0021 | 0.0625 | 是 |
| cifar100 | lora_abl_outproj_val | lora_abl_r2_val | 5 | -0.75 | [-1.29, -0.25] | -2.71 | 0.0534 | 0.1250 | 否 |
| cifar100 | lora_abl_outproj_val | lora_abl_r4_val | 5 | -1.06 | [-1.59, -0.60] | -3.78 | 0.0194 | 0.0625 | 是 |
| cifar100 | lora_abl_outproj_val | lora_cifar_textF_val | 5 | -1.53 | [-2.04, -1.08] | -5.64 | 0.0049 | 0.0625 | 是 |
| cifar100 | lora_abl_r16_val | lora_abl_r2_val | 5 | +1.21 | [+0.96, +1.42] | +8.76 | 0.0009 | 0.0625 | 是 |
| cifar100 | lora_abl_r16_val | lora_abl_r4_val | 5 | +0.90 | [+0.82, +0.98] | +19.78 | 0.0000 | 0.0625 | 是 |
| cifar100 | lora_abl_r16_val | lora_cifar_textF_val | 5 | +0.44 | [+0.34, +0.53] | +8.06 | 0.0013 | 0.0625 | 是 |
| cifar100 | lora_abl_r2_val | lora_abl_r4_val | 5 | -0.31 | [-0.49, -0.09] | -2.67 | 0.0556 | 0.1250 | 否 |
| cifar100 | lora_abl_r2_val | lora_cifar_textF_val | 5 | -0.77 | [-1.03, -0.51] | -5.19 | 0.0066 | 0.0625 | 是 |
| cifar100 | lora_abl_r4_val | lora_cifar_textF_val | 5 | -0.46 | [-0.56, -0.38] | -9.02 | 0.0008 | 0.0625 | 是 |
