# 配对显著性检验（同 seed 对比）

- 来源：validation_cifar.csv, validation_flowers.csv、linear_probe.csv
- 差值 = A − B（百分点）；bootstrap 按 seed 重采样 20,000 次，报 95% 百分位 CI；
  配对 t 检验（df=n−1）、Wilcoxon 精确检验；n=5 时 Wilcoxon 的 p 下限是 0.0625。
- 判定：bootstrap CI 不含 0 且配对 t 的 p<0.05 → 显著（非参数检验只能作参考）。

| 数据集 | A | B | n | 差值 A−B | bootstrap 95% CI | 配对 t | p(t) | p(Wilcoxon) | 显著 |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| cifar100 | linear_probe | lora_cifar_textF_val | 5 | -6.53 | [-6.81, -6.34] | -47.12 | 0.0000 | 0.0625 | 是 |
| cifar100 | linear_probe | lora_head_random_val | 5 | -4.66 | [-4.85, -4.48] | -42.01 | 0.0000 | 0.0625 | 是 |
| cifar100 | linear_probe | lora_head_textft1e2_val | 5 | -2.80 | [-3.34, -2.14] | -8.31 | 0.0011 | 0.0625 | 是 |
| cifar100 | linear_probe | lora_head_textft1e4_val | 5 | -7.28 | [-7.50, -7.11] | -65.23 | 0.0000 | 0.0625 | 是 |
| cifar100 | lora_cifar_textF_val | lora_head_random_val | 5 | +1.87 | [+1.63, +2.10] | +13.44 | 0.0002 | 0.0625 | 是 |
| cifar100 | lora_cifar_textF_val | lora_head_textft1e2_val | 5 | +3.73 | [+3.16, +4.30] | +11.08 | 0.0004 | 0.0625 | 是 |
| cifar100 | lora_cifar_textF_val | lora_head_textft1e4_val | 5 | -0.75 | [-0.95, -0.60] | -7.50 | 0.0017 | 0.0625 | 是 |
| cifar100 | lora_head_random_val | lora_head_textft1e2_val | 5 | +1.86 | [+1.31, +2.41] | +5.86 | 0.0042 | 0.0625 | 是 |
| cifar100 | lora_head_random_val | lora_head_textft1e4_val | 5 | -2.62 | [-2.89, -2.35] | -16.41 | 0.0001 | 0.0625 | 是 |
| cifar100 | lora_head_textft1e2_val | lora_head_textft1e4_val | 5 | -4.48 | [-5.06, -3.97] | -14.24 | 0.0001 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | coop_flowers_val40 | 5 | +1.00 | [+0.65, +1.35] | +4.95 | 0.0077 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | linear_probe | 5 | +1.54 | [+1.47, +1.58] | +44.79 | 0.0000 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | lora_flowers_random_val | 5 | -2.82 | [-2.94, -2.69] | -39.68 | 0.0000 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | lora_flowers_textF_val | 5 | +2.37 | [+2.14, +2.61] | +17.64 | 0.0001 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | lora_flowers_textft1e4_val | 5 | +0.17 | [+0.07, +0.32] | +2.31 | 0.0822 | 0.0625 | 否 |
| flowers102 | coop_flowers_val40 | linear_probe | 5 | +0.54 | [+0.18, +0.91] | +2.50 | 0.0669 | 0.1250 | 否 |
| flowers102 | coop_flowers_val40 | lora_flowers_random_val | 5 | -3.82 | [-4.09, -3.48] | -20.45 | 0.0000 | 0.0625 | 是 |
| flowers102 | coop_flowers_val40 | lora_flowers_textF_val | 5 | +1.37 | [+0.98, +1.67] | +6.82 | 0.0024 | 0.0625 | 是 |
| flowers102 | coop_flowers_val40 | lora_flowers_textft1e4_val | 5 | -0.83 | [-1.23, -0.49] | -3.94 | 0.0169 | 0.0625 | 是 |
| flowers102 | linear_probe | lora_flowers_random_val | 5 | -4.36 | [-4.49, -4.22] | -55.75 | 0.0000 | 0.0625 | 是 |
| flowers102 | linear_probe | lora_flowers_textF_val | 5 | +0.84 | [+0.56, +1.11] | +5.25 | 0.0063 | 0.0625 | 是 |
| flowers102 | linear_probe | lora_flowers_textft1e4_val | 5 | -1.36 | [-1.50, -1.21] | -16.63 | 0.0001 | 0.0625 | 是 |
| flowers102 | lora_flowers_random_val | lora_flowers_textF_val | 5 | +5.19 | [+4.88, +5.50] | +28.93 | 0.0000 | 0.0625 | 是 |
| flowers102 | lora_flowers_random_val | lora_flowers_textft1e4_val | 5 | +2.99 | [+2.77, +3.25] | +21.87 | 0.0000 | 0.0625 | 是 |
| flowers102 | lora_flowers_textF_val | lora_flowers_textft1e4_val | 5 | -2.20 | [-2.38, -2.05] | -23.15 | 0.0000 | 0.0625 | 是 |
