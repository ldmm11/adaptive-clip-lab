| dataset | method | shots | targets | r | head_init | freeze_head | normalize | epochs | n | Top-1 | Top-5 | Params | Train(s) | sources |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cifar100 | clip_adapter_20ep | 16 | visual_adapter | - | text | True | True | 20.0 | 3 | 77.97 ± 0.38 | 94.90 ± 0.22 | 131,712 | 1.5 | clip_adapter.csv |
| cifar100 | clip_adapter_50ep | 16 | visual_adapter | - | text | True | True | 50.0 | 3 | 77.82 ± 0.36 | 94.79 ± 0.45 | 131,712 | 3.6 | clip_adapter.csv |
| cifar100 | clip_adapter_5ep | 16 | visual_adapter | - | text | True | True | 5.0 | 3 | 78.51 ± 0.07 | 95.68 ± 0.08 | 131,712 | 0.3 | clip_adapter.csv |
| cifar100 | clip_adapter_cifar_val | 16 | visual_adapter | - | text | True | True | 20.0 | 5 | 78.21 ± 0.27 | 94.97 ± 0.25 | 131,712 | 1.5 | clip_adapter_val.csv |
| cifar100 | clip_adapter_cifar_val50 | 16 | visual_adapter | - | text | True | True | 50.0 | 3 | 77.96 ± 0.36 | 94.68 ± 0.29 | 131,712 | 6.7 | clip_adapter_val.csv |
| cifar100 | coop_cifar_val | 16 | prompt | - | text_prompt | - | True | 20.0 | 5 | 76.02 ± 0.80 | 94.44 ± 0.35 | 8,192 | 55.2 | coop_val.csv |
| cifar100 | coop_cifar_val50 | 16 | prompt | - | text_prompt | - | True | 50.0 | 3 | 75.44 ± 0.59 | 94.13 ± 0.14 | 8,192 | 219.2 | coop_val.csv |
| cifar100 | coop_ctx16_20ep | 16 | prompt | - | text_prompt | - | True | 20.0 | 3 | 76.39 ± 0.66 | 94.55 ± 0.27 | 8,192 | 48.4 | coop.csv |
| cifar100 | coop_ctx16_50ep | 16 | prompt | - | text_prompt | - | True | 50.0 | 3 | 75.42 ± 0.50 | 94.17 ± 0.63 | 8,192 | 120.0 | coop.csv |
| cifar100 | coop_ctx16_5ep | 16 | prompt | - | text_prompt | - | True | 5.0 | 3 | 72.28 ± 0.48 | 92.37 ± 0.33 | 8,192 | 12.0 | coop.csv |
| cifar100 | coop_sgd_20ep | 16 | prompt | - | text_prompt | - | True | 20.0 | 3 | 75.75 ± 0.35 | 94.50 ± 0.19 | 8,192 | 47.6 | coop.csv |
| cifar100 | coop_sgd_50ep | 16 | prompt | - | text_prompt | - | True | 50.0 | 3 | 75.49 ± 0.66 | 94.19 ± 0.36 | 8,192 | 120.1 | coop.csv |
| cifar100 | linear_probe | 16 | - | - | - | - | yes | - | 5 | 74.77 ± 0.27 | 94.21 ± 0.18 | 51,300 | 0.9 | linear_probe.csv |
| cifar100 | linear_probe | full | - | - | - | - | yes | - | 1 | 84.57 | 97.58 | 51,300 | 96.6 | linear_probe.csv |
| cifar100 | lora_alpha16 | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 26.4 | ablation_alpha.csv |
| cifar100 | lora_alpha32 | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.53 ± 0.16 | 96.66 ± 0.21 | 884,736 | 201.5 | ablation_alpha.csv |
| cifar100 | lora_alpha8 | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.00 ± 0.24 | 96.57 ± 0.05 | 884,736 | 24.6 | ablation_alpha.csv |
| cifar100 | lora_both | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 24.7 | ablation_placement.csv |
| cifar100 | lora_cifar_textF_val | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 10.0 | 5 | 81.30 ± 0.13 | 96.60 ± 0.23 | 884,736 | 252.5 | lora_text_head_val.csv |
| cifar100 | lora_mlp | 16 | c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.05 ± 0.43 | 96.68 ± 0.10 | 737,280 | 22.7 | ablation_placement.csv |
| cifar100 | lora_out_proj | 16 | out_proj | 8 | text | True | True | 5.0 | 3 | 80.13 ± 0.36 | 96.35 ± 0.06 | 147,456 | 19.0 | ablation_placement.csv |
| cifar100 | lora_r16 | 16 | out_proj+c_fc+c_proj | 16 | text | True | True | 5.0 | 3 | 81.55 ± 0.25 | 96.75 ± 0.16 | 1,769,472 | 25.4 | ablation_rank.csv |
| cifar100 | lora_r2 | 16 | out_proj+c_fc+c_proj | 2 | text | True | True | 5.0 | 3 | 80.53 ± 0.61 | 96.42 ± 0.12 | 221,184 | 22.9 | ablation_rank.csv |
| cifar100 | lora_r4 | 16 | out_proj+c_fc+c_proj | 4 | text | True | True | 5.0 | 3 | 80.98 ± 0.40 | 96.59 ± 0.02 | 442,368 | 23.7 | ablation_rank.csv |
| cifar100 | lora_r8 | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 25.1 | ablation_rank.csv |
| cifar100 | lora_random | 16 | out_proj+c_fc+c_proj | 8 | random | False | no | 30.0 | 3 | 49.84 ± 1.32 | 77.32 ± 1.27 | 936,036 | 192.1 | lora.csv |
| cifar100 | lora_random_5ep | 16 | out_proj+c_fc+c_proj | 8 | random | False | True | 5.0 | 3 | 79.90 ± 0.06 | 96.16 ± 0.16 | 936,036 | 24.2 | ablation_head.csv |
| cifar100 | lora_random_norm | 16 | out_proj+c_fc+c_proj | 8 | random | False | yes | 30.0 | 1 | 69.24 | 91.18 | 936,036 | 152.3 | lora_norm_check.csv |
| cifar100 | lora_shots1 | 1 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 77.16 ± 0.56 | 94.98 ± 0.23 | 884,736 | 2.4 | ablation_shots.csv |
| cifar100 | lora_shots16 | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 31.1 | ablation_shots.csv |
| cifar100 | lora_shots2 | 2 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 77.15 ± 0.14 | 95.13 ± 0.06 | 884,736 | 5.6 | ablation_shots.csv |
| cifar100 | lora_shots4 | 4 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 78.36 ± 0.48 | 95.81 ± 0.32 | 884,736 | 12.5 | ablation_shots.csv |
| cifar100 | lora_shots8 | 8 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 80.01 ± 0.51 | 96.26 ± 0.11 | 884,736 | 16.2 | ablation_shots.csv |
| cifar100 | lora_text_frozen | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 28.0 | ablation_head.csv |
| cifar100 | lora_text_ft1e2 | 16 | out_proj+c_fc+c_proj | 8 | text | False | True | 5.0 | 3 | 76.38 ± 0.92 | 94.16 ± 0.68 | 936,036 | 24.8 | ablation_head.csv |
| cifar100 | lora_text_ft1e4 | 16 | out_proj+c_fc+c_proj | 8 | text | False | True | 5.0 | 3 | 81.83 ± 0.25 | 96.89 ± 0.12 | 936,036 | 28.9 | ablation_head.csv |
| cifar100 | lora_text_head | 16 | out_proj+c_fc+c_proj | 8 | text | True | yes | 5.0 | 3 | 81.42 ± 0.23 | 96.68 ± 0.11 | 884,736 | 26.5 | lora_text_head.csv |
| cifar100 | lora_text_head_30ep | 16 | out_proj+c_fc+c_proj | 8 | text | True | yes | 30.0 | 1 | 81.24 | 96.56 | 884,736 | 365.7 | lora_text_head_check.csv |
| flowers102 | clip_adapter_flowers_20ep | 16 | visual_adapter | - | text | True | True | 20.0 | 3 | 92.77 ± 0.26 | 99.18 ± 0.11 | 131,712 | 1.2 | clip_adapter.csv |
| flowers102 | clip_adapter_flowers_5ep | 16 | visual_adapter | - | text | True | True | 5.0 | 3 | 85.03 ± 0.52 | 96.98 ± 0.17 | 131,712 | 0.4 | clip_adapter.csv |
| flowers102 | clip_adapter_flowers_val | 16 | visual_adapter | - | text | True | True | 30.0 | 3 | 93.55 ± 0.09 | 99.30 ± 0.06 | 131,712 | 1.4 | clip_adapter_val.csv |
| flowers102 | clip_adapter_flowers_val50 | 16 | visual_adapter | - | text | True | True | 50.0 | 5 | 93.79 ± 0.13 | 99.26 ± 0.09 | 131,712 | 2.5 | clip_adapter_val.csv |
| flowers102 | coop_flowers_20ep | 16 | prompt | - | text_prompt | - | True | 20.0 | 3 | 90.70 ± 0.85 | 98.81 ± 0.21 | 8,192 | 76.2 | coop.csv |
| flowers102 | coop_flowers_val | 16 | prompt | - | text_prompt | - | True | 20.0 | 3 | 91.07 ± 0.79 | 98.86 ± 0.24 | 8,192 | 75.8 | coop_val.csv |
| flowers102 | coop_flowers_val40 | 16 | prompt | - | text_prompt | - | True | 40.0 | 5 | 92.79 ± 0.48 | 99.12 ± 0.25 | 8,192 | 145.7 | coop_val.csv |
| flowers102 | linear_probe | 16 | - | - | - | - | yes | - | 5 | 92.26 ± 0.11 | 98.13 ± 0.10 | 51,300 | 0.8 | linear_probe.csv |
| flowers102 | lora_flowers_random | 16 | out_proj+c_fc+c_proj | 8 | random | False | True | 5.0 | 3 | 95.80 ± 0.43 | 99.40 ± 0.08 | 937,062 | 83.5 | lora_flowers.csv |
| flowers102 | lora_flowers_random_val | 16 | out_proj+c_fc+c_proj | 8 | random | False | True | 10.0 | 5 | 96.61 ± 0.19 | 99.65 ± 0.08 | 937,062 | 410.7 | lora_flowers_val.csv |
| flowers102 | lora_flowers_text | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 5.0 | 3 | 84.63 ± 8.70 | 96.19 ± 2.41 | 884,736 | 90.0 | lora_flowers.csv |
| flowers102 | lora_flowers_textF_val | 16 | out_proj+c_fc+c_proj | 8 | text | True | True | 10.0 | 5 | 91.42 ± 0.33 | 98.57 ± 0.07 | 884,736 | 269.1 | lora_flowers_val.csv |
| flowers102 | lora_flowers_text_ft1e4 | 16 | out_proj+c_fc+c_proj | 8 | text | False | True | 5.0 | 3 | 89.84 ± 5.98 | 98.19 ± 1.54 | 937,062 | 89.1 | lora_flowers.csv |
