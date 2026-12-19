# 配对显著性检验（同 seed 对比）

- 来源：validation_cifar.csv, validation_flowers.csv、linear_probe.csv
- 差值 = A − B（百分点）；bootstrap 按 seed 重采样 20,000 次，报 95% 百分位 CI；
  配对 t 检验（df=n−1）、Wilcoxon 精确检验；n=5 时 Wilcoxon 的 p 下限是 0.0625。
- 判定：bootstrap CI 不含 0 且配对 t 的 p<0.05 → 显著（非参数检验只能作参考）。

| 数据集 | A | B | n | 差值 A−B | bootstrap 95% CI | 配对 t | p(t) | p(Wilcoxon) | 显著 |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| cifar100 | clip_adapter_cifar_val | clip_adapter_cifar_val50 | 3 | +0.22 | [-0.01, +0.56] | +1.24 | 0.3404 | 0.5000 | 否 |
| cifar100 | clip_adapter_cifar_val | coop_cifar_val | 5 | +2.19 | [+1.56, +2.75] | +6.52 | 0.0028 | 0.0625 | 是 |
| cifar100 | clip_adapter_cifar_val | coop_cifar_val50 | 3 | +2.74 | [+2.22, +3.36] | +8.21 | 0.0145 | 0.2500 | 是 |
| cifar100 | clip_adapter_cifar_val | linear_probe | 5 | +3.44 | [+3.15, +3.75] | +19.60 | 0.0000 | 0.0625 | 是 |
| cifar100 | clip_adapter_cifar_val | lora_cifar_textF_val | 5 | -3.09 | [-3.24, -2.94] | -38.01 | 0.0000 | 0.0625 | 是 |
| cifar100 | clip_adapter_cifar_val50 | coop_cifar_val | 3 | +1.85 | [+1.10, +2.58] | +4.33 | 0.0494 | 0.2500 | 是 |
| cifar100 | clip_adapter_cifar_val50 | coop_cifar_val50 | 3 | +2.52 | [+2.23, +2.80] | +15.31 | 0.0042 | 0.2500 | 是 |
| cifar100 | clip_adapter_cifar_val50 | linear_probe | 3 | +3.31 | [+2.58, +3.89] | +8.59 | 0.0133 | 0.2500 | 是 |
| cifar100 | clip_adapter_cifar_val50 | lora_cifar_textF_val | 3 | -3.31 | [-3.69, -3.07] | -17.22 | 0.0034 | 0.2500 | 是 |
| cifar100 | coop_cifar_val | coop_cifar_val50 | 3 | +0.67 | [+0.22, +1.13] | +2.55 | 0.1255 | 0.2500 | 否 |
| cifar100 | coop_cifar_val | linear_probe | 5 | +1.25 | [+0.48, +2.02] | +2.83 | 0.0473 | 0.1250 | 是 |
| cifar100 | coop_cifar_val | lora_cifar_textF_val | 5 | -5.28 | [-5.92, -4.68] | -14.64 | 0.0001 | 0.0625 | 是 |
| cifar100 | coop_cifar_val50 | linear_probe | 3 | +0.79 | [-0.22, +1.36] | +1.56 | 0.2596 | 0.5000 | 否 |
| cifar100 | coop_cifar_val50 | lora_cifar_textF_val | 3 | -5.83 | [-6.49, -5.30] | -16.68 | 0.0036 | 0.2500 | 是 |
| cifar100 | linear_probe | lora_cifar_textF_val | 5 | -6.53 | [-6.81, -6.34] | -47.12 | 0.0000 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val | clip_adapter_flowers_val50 | 3 | -0.33 | [-0.38, -0.28] | -11.43 | 0.0076 | 0.2500 | 是 |
| flowers102 | clip_adapter_flowers_val | coop_flowers_val | 3 | +2.49 | [+1.76, +3.23] | +5.86 | 0.0279 | 0.2500 | 是 |
| flowers102 | clip_adapter_flowers_val | coop_flowers_val40 | 3 | +0.68 | [+0.07, +1.25] | +1.98 | 0.1857 | 0.2500 | 否 |
| flowers102 | clip_adapter_flowers_val | linear_probe | 3 | +1.24 | [+1.18, +1.28] | +41.74 | 0.0006 | 0.2500 | 是 |
| flowers102 | clip_adapter_flowers_val | lora_flowers_random_val | 3 | -3.11 | [-3.29, -2.98] | -33.81 | 0.0009 | 0.2500 | 是 |
| flowers102 | clip_adapter_flowers_val | lora_flowers_textF_val | 3 | +2.02 | [+1.76, +2.42] | +9.88 | 0.0101 | 0.2500 | 是 |
| flowers102 | clip_adapter_flowers_val50 | coop_flowers_val | 3 | +2.82 | [+2.09, +3.61] | +6.40 | 0.0235 | 0.2500 | 是 |
| flowers102 | clip_adapter_flowers_val50 | coop_flowers_val40 | 5 | +1.00 | [+0.65, +1.37] | +4.95 | 0.0077 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | linear_probe | 5 | +1.54 | [+1.47, +1.58] | +44.79 | 0.0000 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | lora_flowers_random_val | 5 | -2.82 | [-2.94, -2.69] | -39.68 | 0.0000 | 0.0625 | 是 |
| flowers102 | clip_adapter_flowers_val50 | lora_flowers_textF_val | 5 | +2.37 | [+2.14, +2.61] | +17.64 | 0.0001 | 0.0625 | 是 |
| flowers102 | coop_flowers_val | coop_flowers_val40 | 3 | -1.81 | [-1.98, -1.69] | -20.72 | 0.0023 | 0.2500 | 是 |
| flowers102 | coop_flowers_val | linear_probe | 3 | -1.25 | [-2.05, -0.51] | -2.81 | 0.1070 | 0.2500 | 否 |
| flowers102 | coop_flowers_val | lora_flowers_random_val | 3 | -5.60 | [-6.21, -4.83] | -13.78 | 0.0052 | 0.2500 | 是 |
| flowers102 | coop_flowers_val | lora_flowers_textF_val | 3 | -0.47 | [-1.36, +0.00] | -1.06 | 0.4018 | 0.5000 | 否 |
| flowers102 | coop_flowers_val40 | linear_probe | 5 | +0.54 | [+0.18, +0.91] | +2.50 | 0.0669 | 0.1250 | 否 |
| flowers102 | coop_flowers_val40 | lora_flowers_random_val | 5 | -3.82 | [-4.09, -3.48] | -20.45 | 0.0000 | 0.0625 | 是 |
| flowers102 | coop_flowers_val40 | lora_flowers_textF_val | 5 | +1.37 | [+0.98, +1.67] | +6.82 | 0.0024 | 0.0625 | 是 |
| flowers102 | linear_probe | lora_flowers_random_val | 5 | -4.36 | [-4.49, -4.22] | -55.75 | 0.0000 | 0.0625 | 是 |
| flowers102 | linear_probe | lora_flowers_textF_val | 5 | +0.84 | [+0.56, +1.11] | +5.25 | 0.0063 | 0.0625 | 是 |
| flowers102 | lora_flowers_random_val | lora_flowers_textF_val | 5 | +5.19 | [+4.88, +5.50] | +28.93 | 0.0000 | 0.0625 | 是 |
