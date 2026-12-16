| method | shots | targets | r | head_init | freeze_head | normalize | epochs | n | Top-1 | Top-5 | Params | Train(s) | sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| linear_probe | 16 | - | - | - | - | yes | - | 3 | 74.66 ± 0.31 | 94.12 ± 0.13 | 51,300 | 0.8 | linear_probe.csv |
| linear_probe | full | - | - | - | - | yes | - | 1 | 84.57 | 97.58 | 51,300 | 96.6 | linear_probe.csv |
| lora_alpha16 | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 26.4 | ablation_alpha.csv |
| lora_alpha32 | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.53 ± 0.16 | 96.66 ± 0.21 | 884,736 | 201.5 | ablation_alpha.csv |
| lora_alpha8 | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.00 ± 0.24 | 96.57 ± 0.05 | 884,736 | 24.6 | ablation_alpha.csv |
| lora_both | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 24.7 | ablation_placement.csv |
| lora_mlp | 16 | c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.05 ± 0.43 | 96.68 ± 0.10 | 737,280 | 22.7 | ablation_placement.csv |
| lora_out_proj | 16 | out_proj | 8.0 | text | True | True | 5.0 | 3 | 80.13 ± 0.36 | 96.35 ± 0.06 | 147,456 | 19.0 | ablation_placement.csv |
| lora_r16 | 16 | out_proj+c_fc+c_proj | 16.0 | text | True | True | 5.0 | 3 | 81.55 ± 0.25 | 96.75 ± 0.16 | 1,769,472 | 25.4 | ablation_rank.csv |
| lora_r2 | 16 | out_proj+c_fc+c_proj | 2.0 | text | True | True | 5.0 | 3 | 80.53 ± 0.61 | 96.42 ± 0.12 | 221,184 | 22.9 | ablation_rank.csv |
| lora_r4 | 16 | out_proj+c_fc+c_proj | 4.0 | text | True | True | 5.0 | 3 | 80.98 ± 0.40 | 96.59 ± 0.02 | 442,368 | 23.7 | ablation_rank.csv |
| lora_r8 | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 25.1 | ablation_rank.csv |
| lora_random | 16 | out_proj+c_fc+c_proj | 8.0 | random | False | no | 30.0 | 3 | 49.84 ± 1.32 | 77.32 ± 1.27 | 936,036 | 192.1 | lora.csv |
| lora_random_5ep | 16 | out_proj+c_fc+c_proj | 8.0 | random | False | True | 5.0 | 3 | 79.90 ± 0.06 | 96.16 ± 0.16 | 936,036 | 24.2 | ablation_head.csv |
| lora_random_norm | 16 | out_proj+c_fc+c_proj | 8.0 | random | False | yes | 30.0 | 1 | 69.24 | 91.18 | 936,036 | 152.3 | lora_norm_check.csv |
| lora_shots1 | 1 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 77.16 ± 0.56 | 94.98 ± 0.23 | 884,736 | 2.4 | ablation_shots.csv |
| lora_shots16 | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 31.1 | ablation_shots.csv |
| lora_shots2 | 2 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 77.15 ± 0.14 | 95.13 ± 0.06 | 884,736 | 5.6 | ablation_shots.csv |
| lora_shots4 | 4 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 78.36 ± 0.48 | 95.81 ± 0.32 | 884,736 | 12.5 | ablation_shots.csv |
| lora_shots8 | 8 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 80.01 ± 0.51 | 96.26 ± 0.11 | 884,736 | 16.2 | ablation_shots.csv |
| lora_text_frozen | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 28.0 | ablation_head.csv |
| lora_text_ft1e2 | 16 | out_proj+c_fc+c_proj | 8.0 | text | False | True | 5.0 | 3 | 76.38 ± 0.92 | 94.16 ± 0.68 | 936,036 | 24.8 | ablation_head.csv |
| lora_text_ft1e4 | 16 | out_proj+c_fc+c_proj | 8.0 | text | False | True | 5.0 | 3 | 81.83 ± 0.25 | 96.89 ± 0.12 | 936,036 | 28.9 | ablation_head.csv |
| lora_text_head | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | yes | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 26.5 | lora_text_head.csv |
| lora_text_head_30ep | 16 | out_proj+c_fc+c_proj | 8.0 | text | True | yes | 30.0 | 1 | 81.24 | 96.56 | 884,736 | 365.7 | lora_text_head_check.csv |
| zero_shot | - | - | - | - | - | yes | - | 1 | 75.75 | 93.78 | 0 | 0.0 | zero_shot.csv |
