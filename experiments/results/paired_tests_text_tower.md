# 配对显著性检验（同 seed 对比）

- 来源：validation_cifar.csv, validation_flowers.csv, validation_dtd.csv, validation_text_lora.csv、linear_probe.csv
- 差值 = A − B（百分点）；bootstrap 按 seed 重采样 20,000 次，报 95% 百分位 CI；
  配对 t 检验（df=n−1）、Wilcoxon 精确检验；n=5 时 Wilcoxon 的 p 下限是 0.0625。
- 判定：bootstrap CI 不含 0 且配对 t 的 p<0.05 → 显著（非参数检验只能作参考）。

| 数据集 | A | B | n | 差值 A−B | bootstrap 95% CI | 配对 t | p(t) | p(Wilcoxon) | 显著 |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| cifar100 | lora_cifar_dual_text_val | lora_cifar_textF_val | 5 | +0.40 | [+0.27, +0.49] | +5.85 | 0.0043 | 0.0625 | 是 |
| cifar100 | lora_cifar_dual_text_val | lora_cifar_texttower_val | 5 | +3.66 | [+3.43, +3.90] | +27.10 | 0.0000 | 0.0625 | 是 |
| cifar100 | lora_cifar_textF_val | lora_cifar_texttower_val | 5 | +3.26 | [+3.01, +3.47] | +24.34 | 0.0000 | 0.0625 | 是 |
| flowers102 | lora_flowers_dual_text_val | lora_flowers_textF_val | 5 | +3.67 | [+3.40, +3.93] | +23.72 | 0.0000 | 0.0625 | 是 |
| flowers102 | lora_flowers_dual_text_val | lora_flowers_texttower_val | 5 | +0.06 | [-0.14, +0.28] | +0.51 | 0.6384 | 1.0000 | 否 |
| flowers102 | lora_flowers_textF_val | lora_flowers_texttower_val | 5 | -3.61 | [-3.97, -3.31] | -18.58 | 0.0000 | 0.0625 | 是 |
| dtd | lora_dtd_dual_text_val | lora_dtd_textF_val | 5 | +2.85 | [+2.03, +3.79] | +5.70 | 0.0047 | 0.0625 | 是 |
| dtd | lora_dtd_dual_text_val | lora_dtd_texttower_val | 5 | +0.67 | [+0.16, +1.07] | +2.59 | 0.0604 | 0.1250 | 否 |
| dtd | lora_dtd_textF_val | lora_dtd_texttower_val | 5 | -2.18 | [-2.99, -1.39] | -4.71 | 0.0092 | 0.0625 | 是 |
