# 95% 置信区间（按 seed，t 分布）

- 数据来源：validation_cifar.csv, validation_flowers.csv、linear_probe.csv、zero_shot.csv
- 统计：mean ± t(0.975, n-1) · s/√n，单位为百分点

| 数据集 | 方法 | n | Top-1 | 95% CI | 逐 seed |
|---|---|---:|---:|---|---|
| cifar100 | clip_adapter_cifar_val | 5 | 78.21 ± 0.27 | ±0.33 | 78.36 78.06 78.12 78.60 77.92 |
| cifar100 | clip_adapter_cifar_val50 | 3 | 77.96 ± 0.36 | ±0.90 | 78.26 78.07 77.56 |
| cifar100 | coop_cifar_val | 5 | 76.02 ± 0.80 | ±0.99 | 76.39 76.97 74.98 76.33 75.43 |
| cifar100 | coop_cifar_val50 | 3 | 75.44 ± 0.59 | ±1.48 | 75.73 75.84 74.76 |
| cifar100 | linear_probe | 5 | 74.77 ± 0.27 | ±0.33 | 74.37 74.62 74.98 74.96 74.91 |
| cifar100 | lora_cifar_textF_val | 5 | 81.30 ± 0.13 | ±0.16 | 81.43 81.14 81.25 81.43 81.26 |
| cifar100 | zero_shot | 1 | 75.75 ± 0.00 | ±0.00 | 75.75 |
| flowers102 | clip_adapter_flowers_val | 3 | 93.55 ± 0.09 | ±0.22 | 93.46 93.56 93.64 |
| flowers102 | clip_adapter_flowers_val50 | 5 | 93.79 ± 0.13 | ±0.16 | 93.84 93.89 93.92 93.66 93.66 |
| flowers102 | coop_flowers_val | 3 | 91.07 ± 0.79 | ±1.96 | 90.23 91.80 91.17 |
| flowers102 | coop_flowers_val40 | 5 | 92.79 ± 0.48 | ±0.60 | 92.21 93.49 92.93 92.84 92.50 |
| flowers102 | linear_probe | 5 | 92.26 ± 0.11 | ±0.13 | 92.28 92.31 92.36 92.08 92.26 |
| flowers102 | lora_flowers_random_val | 5 | 96.61 ± 0.19 | ±0.24 | 96.44 96.63 96.93 96.58 96.49 |
| flowers102 | lora_flowers_textF_val | 5 | 91.42 ± 0.33 | ±0.41 | 91.59 91.80 91.22 91.53 90.97 |
| flowers102 | zero_shot | 1 | 70.40 ± 0.00 | ±0.00 | 70.40 |
