# 实验台账：CLIP 少样本自适应

更新：2026-12-16

这份台账只记三件事：**跑了什么命令、结果在哪个 CSV、结论是什么**。以后每跑完一组实验，都在这里追加，不覆盖旧记录。

---

## 1. 环境与数据

| 项 | 值 |
|---|---|
| Python | 3.14.7（项目 `.venv`） |
| PyTorch | 2.11.0+cu128 |
| OpenCLIP | 4.3.0 |
| pandas | 3.1.2 |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU（8 GB） |
| 模型 | CLIP ViT-B-32，本地权重 `weights/open_clip_pytorch_model.bin` |
| 数据 | CIFAR-100，`data/cifar100/{train,test}.parquet`，50k / 10k，100 类 |

所有命令都在项目根目录 `adaptive-clip-lab` 下执行。

---

## 2. 统一评测协议

| 项 | 值 |
|---|---|
| shots | 16 / 类，共 1600 张训练图 |
| seeds | 0, 1, 2（不同 16-shot 子集） |
| 预处理 | CLIP 官方 `preprocess`（224×224，归一化） |
| 特征 | `encode_image` 后做 L2 归一化 |
| batch size | 32 |
| 优化器 | AdamW，weight decay 1e-4 |
| LoRA | r=8，alpha=16，targets=`out_proj + c_fc + c_proj` |
| LoRA lr | 1e-4（文本头实验） |
| epochs | 5（主结果）；30（敏感性检查） |
| 分类头 | 文本原型初始化，冻结；scale=100 |
| 评测 | CIFAR-100 test 10k，Top-1 / Top-5 |

**为什么固定 5 epochs**：5–30 epochs 的测试准确率基本平坦（81.2–81.8%），固定 5 轮对所有方法更公平，也避免逐方法调 epoch。正式论文会补一个 validation split 或完整的 epoch 敏感性曲线。

---

## 3. 结果总表（CIFAR-100，16-shot）

| 方法 | 分类头 | 特征归一化 | epochs | Top-1 | Top-5 | 可训练参数 | 备注 |
|---|---|---|---:|---:|---:|---:|---|
| zero-shot | 文本原型 | 是 | 0 | 75.75% | 93.78% | 0 | 基线 |
| linear probe（16-shot） | 逻辑回归 | 是 | – | 74.66 ± 0.31% | 94.12 ± 0.13% | 51,300 | 冻结特征 |
| linear probe（full） | 逻辑回归 | 是 | – | 84.57% | 97.58% | 51,300 | 参考上限 |
| CoOp（best，AdamW 20ep） | 可学习 prompt | 是 | 20 | 76.39 ± 0.66% | 94.55% | 8,192 | prompt-only |
| CLIP-Adapter（best，5ep） | 文本原型，冻结 | 是 | 5 | 78.51 ± 0.07% | 95.68% | 131,712 | 视觉瓶颈适配器 |
| LoRA + 随机头（v1） | 随机线性 | 否 | 30 | 49.84 ± 1.32% | 77.32 ± 1.27% | 936,036 | 严重过拟合 |
| LoRA + 随机头 + 归一化（v1.5） | 随机线性 | 是 | 30 | 69.24%（seed 0） | 91.18% | 936,036 | 仍过拟合 |
| LoRA + 文本头（30 epochs，seed 0） | 文本原型，冻结 | 是 | 30 | 81.24%（best 81.80@5） | 96.56%（best 96.78@5） | 884,736 | 5 轮后基本平坦 |
| **LoRA + 文本头（主结果）** | **文本原型，冻结** | **是** | **5** | **81.42 ± 0.23%** | **96.68 ± 0.11%** | **884,736** | **当前最佳** |

主结果相对 zero-shot：**+5.67**；相对 16-shot linear probe：**+6.76**。

参数效率图：`reports/figures/pareto_params_top1.png`（`python scripts/plot_pareto.py`）。横轴是 symlog 参数规模，越靠左上越好；linear probe 被 zero-shot 支配，标成灰色。

---

## 4. 实验记录

### 2026-12-10：zero-shot 与 linear probe

```powershell
python scripts/run_zero_shot.py --batch-size 64
python scripts/run_linear_probe.py --shots 16 --seeds 0,1,2
python scripts/run_linear_probe.py --shots 0
```

输出：
- `experiments/results/zero_shot.csv`
- `experiments/results/linear_probe.csv`

结论：
- zero-shot 75.75 / 93.78。
- 16-shot linear probe 74.66 / 94.12，**低于 zero-shot**：1600 张图训 51,300 个权重的线性头会过拟合。
- 全量 linear probe 84.57，说明 CLIP 特征本身不差，问题在低样本。

### 2026-12-16：LoRA + 随机头（失败基线）

```powershell
python scripts/run_lora.py --shots 16 --epochs 30 --seeds 0,1,2
```

输出：`experiments/results/lora.csv`

结论：
- 49.84 ± 1.32%，远低于 zero-shot。
- 训练准确率第 22 轮到 100%，测试不涨，典型过拟合。
- 原因：随机线性头 + 未归一化特征；16-shot 不足以训练 51,300 个头的权重。

### 2026-12-16：只加特征归一化

```powershell
python scripts/run_lora.py --shots 16 --epochs 30 --seeds 0 --out experiments/results/lora_norm_check.csv
```

输出：`experiments/results/lora_norm_check.csv`

结论：
- seed 0 从 48.41% 提到 69.24%，说明归一化必要，但随机头仍然过拟合。

### 2026-12-16：LoRA + 文本头（当前方法）

```powershell
python scripts/run_lora.py --shots 16 --epochs 30 --seeds 0 --head-init text --freeze-head --eval-init --eval-every 5 --lr 1e-4 --out experiments/results/lora_text_head_check.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --out experiments/results/lora_text_head.csv
```

输出：
- `experiments/results/lora_text_head_check.csv`
- `experiments/results/lora_text_head.csv`

结论：
- 初始准确率 75.75%，与 zero-shot 完全一致，证明文本头初始化正确。
- 5 epochs 后 81.42 ± 0.23%，比 zero-shot 高 5.67，比 linear probe 高 6.76。
- 5–30 epochs 基本平坦，5 轮足够；30 轮训练准确率 100%，测试略降。
- 只有 884,736 个 LoRA 参数可训练，约占全模型 0.58%。

### 2026-12-16：A 插入位置（W2）

命令见 §6-A，输出 `experiments/results/ablation_placement.csv`。

| 变体 | targets | 参数量 | Top-1 | Top-5 |
|---|---|---:|---:|---:|
| 只注意力输出 | `out_proj` | 147,456 | 80.13 ± 0.36% | 96.35 ± 0.06% |
| 只 MLP | `c_fc + c_proj` | 737,280 | 81.05 ± 0.43% | 96.68 ± 0.10% |
| 两者都插 | `out_proj + c_fc + c_proj` | 884,736 | 81.42 ± 0.23% | 96.68 ± 0.11% |

结论：
- **MLP 是主要贡献者**：只插 MLP 就到 81.05%，比只插 `out_proj` 高 0.92。
- `out_proj` 在 MLP 之上再加 +0.37，幅度小但稳定。
- 如果参数预算紧，MLP-only 是很好的折中；主结果仍用两者都插。

### 2026-12-16：B rank（W2）

命令见 §6-B，输出 `experiments/results/ablation_rank.csv`。

| r | alpha | 参数量 | Top-1 | Top-5 |
|---|---|---:|---:|---:|
| 2 | 4 | 221,184 | 80.53 ± 0.61% | 96.42 ± 0.12% |
| 4 | 8 | 442,368 | 80.98 ± 0.40% | 96.59 ± 0.02% |
| 8 | 16 | 884,736 | 81.42 ± 0.23% | 96.68 ± 0.11% |
| 16 | 32 | 1,769,472 | 81.55 ± 0.25% | 96.75 ± 0.16% |

结论：
- 2→4→8 稳步涨；8→16 只涨 0.13，但参数量翻倍，**r=8 是性价比拐点**。
- r=2 只有 221k 参数就到 80.53%，比 zero-shot 高 4.78，参数效率很强。
- 主结果保持 r=8；r=16 只作为“容量不敏感”的证据。

### 2026-12-16：C 分类头（W2）

命令见 §6-C，输出 `experiments/results/ablation_head.csv`。

| 变体 | 头可训练参数 | Top-1 | Top-5 |
|---|---:|---:|---:|
| 文本头冻结 | 0 | 81.42 ± 0.23% | 96.68 ± 0.11% |
| 文本头微调 1e-4 | 51,300 | 81.83 ± 0.25% | 96.89 ± 0.12% |
| 文本头微调 1e-2 | 51,300 | 76.38 ± 0.92% | 94.16 ± 0.68% |
| 随机头（5 epochs） | 51,300 | 79.90 ± 0.06% | 96.16 ± 0.16% |

结论：
- **语言初始化值 +1.52**：同样 5 epochs，随机头 79.90，文本头冻结 81.42。
- **轻微微调头 +0.41**：81.83 vs 81.42，但 3 seeds 下仍在噪声范围，不能急着说显著；要确认得跑 5 seeds。
- **大 lr 微调头会崩**：76.38，低于 zero-shot，说明头不能放太开。
- 主结果仍用“文本头冻结”：更简单、参数更少、不引入额外 lr。

### 2026-12-16：C2 Alpha（W2）

命令见 §6-C2，输出 `experiments/results/ablation_alpha.csv`。

| alpha | alpha/r | Top-1 | Top-5 |
|---|---:|---:|---:|
| 8 | 1 | 81.00 ± 0.24% | 96.57 ± 0.05% |
| 16 | 2 | 81.42 ± 0.23% | 96.68 ± 0.11% |
| 32 | 4 | 81.53 ± 0.16% | 96.66 ± 0.21% |

结论：
- alpha=8 更新太弱，掉 0.42。
- alpha=16→32 只涨 0.11，已经饱和；主结果保持 alpha=16，更稳、更常用。
- alpha=32 的两次训练时间异常偏高（系统负载），不影响精度结论。

### 2026-12-16：E shots（W2）

命令见 §6-E，输出 `experiments/results/ablation_shots.csv`，曲线见 `reports/figures/data_efficiency.png`。

| shots | n_train | Top-1 | Top-5 | 相对 zero-shot |
|---:|---:|---:|---:|---:|
| 1 | 100 | 77.16 ± 0.56% | 94.98 ± 0.23% | +1.41 |
| 2 | 200 | 77.15 ± 0.14% | 95.13 ± 0.06% | +1.40 |
| 4 | 400 | 78.36 ± 0.48% | 95.81 ± 0.32% | +2.61 |
| 8 | 800 | 80.01 ± 0.51% | 96.26 ± 0.11% | +4.26 |
| 16 | 1600 | 81.42 ± 0.23% | 96.68 ± 0.11% | +5.67 |

结论：
- **1-shot 就有增益**：77.16%，比 zero-shot 高 1.41；说明文本头 + LoRA 不是靠样本量堆出来的。
- **1→2 基本持平**，2→4→8→16 稳步涨；4-shot 是低预算下的好折中（78.36%，+2.61）。
- 增益随 shots 单调增大：+1.41 → +1.40 → +2.61 → +4.26 → +5.67。
- 1-shot 的训练准确率已经 96–98%，但测试没有崩，说明文本头冻结确实在抑制过拟合。

### 2026-12-16：CoOp 基线（W2）

```powershell
python scripts/run_coop.py --shots 16 --epochs 5 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --tag coop_ctx16_5ep --out experiments/results/coop.csv
python scripts/run_coop.py --shots 16 --epochs 20 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --tag coop_ctx16_20ep --out experiments/results/coop.csv
python scripts/run_coop.py --shots 16 --epochs 50 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --tag coop_ctx16_50ep --out experiments/results/coop.csv
python scripts/run_coop.py --shots 16 --epochs 20 --seeds 0,1,2 --optimizer sgd --lr 0.002 --tag coop_sgd_20ep --out experiments/results/coop.csv
python scripts/run_coop.py --shots 16 --epochs 50 --seeds 0,1,2 --optimizer sgd --lr 0.002 --tag coop_sgd_50ep --out experiments/results/coop.csv
```

输出：`experiments/results/coop.csv`。`n_ctx=16`，只训练 8,192 个 prompt context 参数。

| 设置 | Top-1 | Top-5 | 训练时间 |
|---|---:|---:|---:|
| AdamW 5ep | 72.28 ± 0.47% | 92.37% | 12 s |
| AdamW 20ep | **76.39 ± 0.66%** | 94.55% | 48 s |
| AdamW 50ep | 75.42 ± 0.50% | 94.17% | 120 s |
| SGD 20ep | 75.75 ± 0.35% | 94.50% | 48 s |
| SGD 50ep | 75.49 ± 0.66% | 94.19% | 120 s |

结论：
- 最佳 CoOp 是 AdamW 20ep：76.39%，只比 zero-shot 高 0.64，比 LoRA + 文本头低 **5.03**。
- 50 epochs 训练准确率到 97–99%，测试反而下降，prompt-only 也会过拟合。
- CoOp 只有 8,192 参数，参数效率高，但容量不足以替代视觉特征适配。

### 2026-12-16：CLIP-Adapter 基线（W2）

```powershell
python scripts/run_clip_adapter.py --shots 16 --epochs 5 --seeds 0,1,2 --tag clip_adapter_5ep --out experiments/results/clip_adapter.csv
python scripts/run_clip_adapter.py --shots 16 --epochs 20 --seeds 0,1,2 --tag clip_adapter_20ep --out experiments/results/clip_adapter.csv
python scripts/run_clip_adapter.py --shots 16 --epochs 50 --seeds 0,1,2 --tag clip_adapter_50ep --out experiments/results/clip_adapter.csv
```

输出：`experiments/results/clip_adapter.csv`。视觉瓶颈适配器（bottleneck=4，α=0.2），文本头冻结。

| 设置 | Top-1 | Top-5 | 训练时间 |
|---|---:|---:|---:|
| 5ep | **78.51 ± 0.07%** | 95.68% | 0.3 s |
| 20ep | 77.97 ± 0.38% | 94.90% | 1.5 s |
| 50ep | 77.82 ± 0.37% | 94.79% | 3.5 s |

结论：
- 最佳 CLIP-Adapter 是 5ep：78.51%，比 zero-shot 高 2.76，比 CoOp 高 2.12。
- 但仍比 LoRA + 文本头低 2.91；20/50 epochs 训练到 99–100%，测试下降。
- 参数量 131,712（0.087%），处于 CoOp（8k）和 LoRA（885k）之间；精度也正好在两者之间，形成清晰的参数效率阶梯。

### 2026-12-17：Flowers102 跨数据验证（P0）

协议：
- 训练池 = 官方 train + val（2,040 张，20 张/类），保证 16-shot 可行；
- 测试集 = 官方 test（6,149 张），102 类；
- 16-shot = 1,632 张；3 seeds；LoRA/CLIP-Adapter 5 epochs，CoOp 20 epochs。

```powershell
python scripts/run_zero_shot.py --pretrained weights/open_clip_pytorch_model.bin --parquet data/flowers102/test.parquet --dataset flowers102 --classes-json data/flowers102/classes.json --out experiments/results/zero_shot.csv
python scripts/run_linear_probe.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --seeds 0,1,2 --out experiments/results/linear_probe.csv
python scripts/run_lora.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --tag lora_flowers_text --out experiments/results/lora_flowers.csv
python scripts/run_coop.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --epochs 20 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --tag coop_flowers_20ep --out experiments/results/coop.csv
python scripts/run_clip_adapter.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --epochs 5 --seeds 0,1,2 --tag clip_adapter_flowers_5ep --out experiments/results/clip_adapter.csv
python scripts/run_clip_adapter.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --epochs 20 --seeds 0,1,2 --tag clip_adapter_flowers_20ep --out experiments/results/clip_adapter.csv
```

| 方法 | Top-1 | Top-5 | 参数 |
|---|---:|---:|---:|
| zero-shot | 70.40 | 85.51 | 0 |
| linear probe 16-shot | 92.32 ± 0.04% | 98.07% | 51,300 |
| CoOp 20ep | 90.70 ± 0.85% | 98.81% | 8,192 |
| CLIP-Adapter 5ep | 85.03 ± 0.52% | 96.98% | 131,712 |
| CLIP-Adapter 20ep | 92.77 ± 0.26% | 99.18% | 131,712 |
| LoRA 随机头 5ep | 95.80 ± 0.43% | 99.40% | 937,062 |
| **LI-LoRA 文本头 5ep（冻结）** | **84.63 ± 8.71%** | **96.19 ± 2.41%** | **884,736** |
| 文本头可训练 1e-4 | 89.84 ± 5.98% | 98.19 ± 1.54% | 937,062 |

结论：
- Flowers102 上 linear probe **92.32** 远高于 zero-shot **70.40**，说明 CIFAR-100 的“线性头低于零样本”不是普遍现象，而是数据集相关。
- **文本头冻结在 Flowers102 上失败**：84.63 ± 8.71，远低于随机头的 95.80；seed 间从 75.54 到 92.89，方差极大。
- **文本头可训练 1e-4 只能救回一部分**：89.84 ± 5.98，比冻结高 5.21，但仍比随机头低 5.96。说明问题不只在“冻结”，文本原型本身对细粒度花种就不够强。
- CLIP-Adapter 20ep 92.77 是最强非 LoRA 基线；5ep 只有 85.03，说明适配器在 Flowers102 上需要更多轮。
- CoOp 90.70，低于 linear probe；prompt-only 仍然不够。
- 结论：视觉 LoRA 是共同成分，但分类器要匹配数据粒度；粗粒度 CIFAR 用冻结文本头，细粒度 Flowers 用随机头。

跨数据 Pareto：[pareto_cross_dataset.png](../reports/figures/pareto_cross_dataset.png)（PDF 同目录）。

一句话：
> **没有万能分类器：CIFAR-100 冻结文本头最好（81.27），Flowers102 随机头最好（96.67）；Flowers 上文本头 91.54 甚至低于 CoOp 92.88 / CLIP-Adapter 93.88。视觉适配是共同成分，分类器必须匹配数据粒度。**

> **2026-12-17 修正**：上面 Flowers 的 LoRA 数字是 5 轮（欠拟合）。改成 val 选轮 + 10 轮后，随机头 96.67 ± 0.25、冻结文本头 91.54 ± 0.29，详见下一节。CIFAR-100 不受影响（81.27 ± 0.15）。

---

### 2026-12-17：validation split 与 epoch 曲线（P0）

目的：此前所有 LoRA 结果都是「5 epochs 定死 + 用测试集挑最佳轮」，有两个漏洞：(1) 没有验证集，无法排除用测试集调 epoch；(2) 不知道 5 epochs 是否已经最优。

改动：
- `run_linear_probe.few_shot_split_indices`：每类抽 `shots` 张训练 + `val_shots` 张验证，两份不重叠；
- `run_lora.py` 新增 `--val-shots`、`--val-out`、`--val-curve-out`、`--curve-test-limit`、`--eval-batch-size`；每个 epoch 记 val + 曲线测试子集；按 val Top-1 选 epoch，用 `snapshot/restore` 只保存 LoRA + 头，训练结束后 **用完整测试集复评该轮权重**；每跑完一个 seed 立即落盘，长任务中断不丢结果；
- `plot_curves.py`：画 val 曲线（mean±std）并标出「val 选轮 + 完整测试集」点 → `reports/figures/epoch_curves.png/pdf`。

协议：
- CIFAR-100：16 train + 16 val / 类（1,600 / 1,600），10 epochs，`--eval-every 1`；
- Flowers102：16 train + 4 val / 类（1,632 / 408），10 epochs，`--eval-every 2`；
- 注意：`few_shot_split_indices` 的随机序列与旧的 `few_shot_indices` 不同，训练子集不完全一样，所以与 5-epoch 数字有 ±0.2 的正常波动。

```powershell
# CIFAR-100
python scripts/run_lora.py --dataset cifar100 --shots 16 --val-shots 16 --epochs 10 --seeds 0,1,2 --lr 1e-4 --head-lr 1e-2 --head-init text --freeze-head --eval-every 1 --curve-test-limit 300 --tag lora_cifar_textF_val --out experiments/results/lora_text_head_val.csv --val-out experiments/results/validation_cifar.csv --val-curve-out experiments/results/curve_cifar_val.csv

# Flowers102 随机头
python scripts/run_lora.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --val-shots 4 --epochs 10 --seeds 0,1,2 --lr 1e-4 --head-lr 1e-2 --head-init random --eval-every 2 --curve-test-limit 300 --tag lora_flowers_random_val --out experiments/results/lora_flowers_val.csv --val-out experiments/results/validation_flowers.csv --val-curve-out experiments/results/curve_flowers_val.csv

# Flowers102 冻结文本头
python scripts/run_lora.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --val-shots 4 --epochs 10 --seeds 0,1,2 --lr 1e-4 --head-lr 1e-2 --head-init text --freeze-head --eval-every 2 --curve-test-limit 300 --tag lora_flowers_textF_val --out experiments/results/lora_flowers_val.csv --val-out experiments/results/validation_flowers.csv --val-curve-out experiments/results/curve_flowers_val.csv
```

| 数据集 / 方法 | 5ep（测试集挑轮） | 10ep（val 挑轮） | 三个 seed 选中的 epoch |
|---|---:|---:|---|
| CIFAR-100 LoRA + 冻结文本头 | 81.42 ± 0.23 | **81.27 ± 0.15** | 10 / 10 / 10 |
| Flowers102 LoRA + 随机头 | 95.80 ± 0.43 | **96.67 ± 0.25** | 10 / 10 / 10 |
| Flowers102 LoRA + 冻结文本头 | 84.63 ± 8.71 | **91.54 ± 0.29** | 10 / 10 / 10 |

逐 seed（val 选轮 → 完整测试集）：CIFAR 81.43 / 81.14 / 81.25；Flowers 随机头 96.44 / 96.63 / 96.93；Flowers 文本头 91.59 / 91.80 / 91.22。

结论：
1. **CIFAR-100 结论稳健**：val 三轮都选到最后一轮，10 轮内没有过拟合迹象；81.27 与 5 轮的 81.42 在噪声内，原来的「5 epochs」不是问题。
2. **Flowers102 随机头被 5 epochs 低估**：95.80 → 96.67（+0.87），val 同样选到第 10 轮，说明 5 轮是欠拟合。论文里 Flowers 的 LoRA 主结果应改用 10 轮数字。
3. **Flowers102 冻结文本头的「崩溃」是训练不足**：84.63 ± 8.71 → 91.54 ± 0.29，方差从 8.71 掉到 0.29。之前 seed0 的 75.54 主要是没训够，不能写成「语言先验崩溃」。修正后的表述：**细粒度上文本头仍显著低于随机头（91.54 vs 96.67，差 5.13），但差距稳定、可复现，不是随机失败**。
4. 由此，论文里的核心负结果要从「文本头崩溃、方差极大」改成「文本头稳定地低 5 个点」，故事不变（语言先验在细粒度上仍不够），但数字必须全换。
5. 未解决：CoOp / CLIP-Adapter 的历史数字仍是「按测试集挑 epoch」，没有 val 协议；要么补跑（`run_coop.py`/`run_clip_adapter.py` 还没有 `--val-shots`），要么在 limitations 里明确写。

曲线图：[epoch_curves.png](../reports/figures/epoch_curves.png)（PDF 同目录）。

#### 基线补 val 协议（2026-12-18）

`run_coop.py` / `run_clip_adapter.py` 现在同样支持 `--val-shots`、`--eval-every`、`--val-out`、`--curve-out`；每个 seed 落盘，val 选轮后只评一次完整测试集。

```powershell
# CoOp（预算扫描：20 / 40 / 50 轮）
python scripts/run_coop.py --shots 16 --val-shots 16 --epochs 20 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --n-ctx 16 --eval-every 1 --tag coop_cifar_val --out experiments/results/coop_val.csv --val-out experiments/results/validation_cifar.csv --curve-out experiments/results/curve_cifar_val.csv
python scripts/run_coop.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --val-shots 4 --epochs 40 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --n-ctx 16 --eval-every 1 --tag coop_flowers_val40 --out experiments/results/coop_val.csv --val-out experiments/results/validation_flowers.csv --curve-out experiments/results/curve_flowers_val.csv

# CLIP-Adapter
python scripts/run_clip_adapter.py --shots 16 --val-shots 16 --epochs 20 --seeds 0,1,2 --eval-every 1 --tag clip_adapter_cifar_val --out experiments/results/clip_adapter_val.csv --val-out experiments/results/validation_cifar.csv --curve-out experiments/results/curve_cifar_val.csv
python scripts/run_clip_adapter.py --dataset flowers102 --data-root data/flowers102 --classes-json data/flowers102/classes.json --shots 16 --val-shots 4 --epochs 50 --seeds 0,1,2 --eval-every 1 --tag clip_adapter_flowers_val50 --out experiments/results/clip_adapter_val.csv --val-out experiments/results/validation_flowers.csv --curve-out experiments/results/curve_flowers_val.csv
```

| 数据集 / 方法 | 固定预算（旧，测试集挑轮） | val 协议（预算按 val 选） | 选中预算 / epoch |
|---|---:|---:|---|
| CIFAR-100 CoOp | 76.39 ± 0.66 | 76.11 ± 1.02 | 20ep / 20 |
| CIFAR-100 CLIP-Adapter | 78.51 ± 0.07 | 78.18 ± 0.16 | 20ep / 20 |
| Flowers102 CoOp | 90.70 ± 0.85 | **92.88 ± 0.64** | 40ep / 40 |
| Flowers102 CLIP-Adapter | 92.77 ± 0.26 | **93.88 ± 0.04** | 50ep / 50 |

> 2026-12-19 更新：补到 5 seeds 后为 CoOp 76.02 ± 0.80、Adapter 78.21 ± 0.27、Flowers CoOp 92.79 ± 0.48、Flowers Adapter 93.79 ± 0.13，见下一节 CI 表。

预算扫描（同一份 val 选预算，不用测试集）：

| 方法 | 短预算 | 长预算 | val 选的预算 |
|---|---:|---:|---|
| CIFAR CoOp | 20ep 76.11（val 0.7594） | 50ep 75.44（val 0.7542） | 20ep |
| CIFAR Adapter | 20ep 78.18（val 0.7815） | 50ep 77.96（val 0.7773） | 20ep |
| Flowers CoOp | 20ep 91.07 | 40ep 92.88 | 40ep |
| Flowers Adapter | 30ep 93.55 | 50ep 93.88 | 50ep |

结论：
1. **两个基线在 Flowers102 上同样被 20 轮低估**：CoOp +2.18、CLIP-Adapter +1.11；之前“LoRA 大幅领先基线”的幅度被高估，需按新数字改写。
2. 统一协议后的排序：Flowers102 → LoRA 随机头 96.67 > Adapter 93.88 > CoOp 92.88 ≈ linear probe 92.32 > LoRA 文本头 91.54 >> zero-shot 70.40；CIFAR-100 → LoRA 文本头 81.27 > Adapter 78.18 > CoOp 76.11 ≈ zero-shot 75.75 > linear probe 74.66。
3. val 集只有 1,600（CIFAR）/ 408（Flowers）张，val 曲线噪声不小；但它的预算排序与测试集一致（四次扫描全部同向），因此“按 val 选预算”在这两个基线上可用。
4. 新增注意点：CoOp 在 CIFAR 上 20→50 轮掉 0.67，说明它对预算敏感、且 val 与 test 方向一致；论文里不要只报 20 轮的旧数。

---

#### 5 seeds 与 95% CI（2026-12-19）

补齐 seeds 3/4（种子 0/1/2 已有），共 5 seeds；`scripts/summarize_ci.py` 按 t 分布算 95% CI（df=n−1，n=5 时 t=2.776），输出 `experiments/results/ci_summary.md`。

```powershell
python scripts/summarize_ci.py           # 读 validation_*.csv + linear_probe.csv + zero_shot.csv
```

| 数据集 | 方法 | n | Top-1 | 95% CI |
|---|---|---:|---:|---:|
| CIFAR-100 | LoRA + 冻结文本头（10ep） | 5 | **81.30 ± 0.13** | ±0.16 |
| CIFAR-100 | CLIP-Adapter（20ep） | 5 | 78.21 ± 0.27 | ±0.33 |
| CIFAR-100 | CoOp（20ep） | 5 | 76.02 ± 0.80 | ±0.99 |
| CIFAR-100 | zero-shot | – | 75.75 | – |
| CIFAR-100 | linear probe | 5 | 74.77 ± 0.27 | ±0.33 |
| Flowers102 | LoRA + 随机头（10ep） | 5 | **96.61 ± 0.19** | ±0.24 |
| Flowers102 | CLIP-Adapter（50ep） | 5 | 93.79 ± 0.13 | ±0.16 |
| Flowers102 | CoOp（40ep） | 5 | 92.79 ± 0.48 | ±0.60 |
| Flowers102 | linear probe | 5 | 92.26 ± 0.11 | ±0.13 |
| Flowers102 | LoRA + 冻结文本头（10ep） | 5 | 91.42 ± 0.33 | ±0.41 |
| Flowers102 | zero-shot | – | 70.40 | – |

逐 seed（CIFAR LoRA）：81.43 / 81.14 / 81.25 / 81.43 / 81.26；Flowers 随机头：96.44 / 96.63 / 96.93 / 96.58 / 96.49；Flowers 文本头：91.59 / 91.80 / 91.22 / 91.53 / 90.97。

结论：
1. 5 seeds 后所有主结论不变，CI 很窄（LoRA CIFAR ±0.16、Flowers ±0.24）。
2. Flowers102 上随机头 − 文本头 = **5.19**，差值的 95% CI 约 ±0.5 → 显著；说明细粒度上语言原型确实不够。
3. LoRA 领先最强基线：CIFAR +3.09（±0.37）、Flowers +2.82（±0.29）→ 两个数据集都显著，但幅度比以前写的“+11”小很多。
4. **CIFAR 上 CoOp（76.02 ± 0.99）与零样本 75.75 的 CI 重叠**，不能说 CoOp 显著优于零样本；这修正了之前“CoOp 76.39”带来的印象。
5. CIFAR 上 linear probe 74.77 **仍低于**零样本 75.75，且 5 seeds 稳定（±0.33）——这个反直觉现象是论文的第一个钩子，站得住。

---

#### 配对显著性检验（2026-12-19）

`scripts/paired_tests.py`：同一 seed 下两两配对，报差值、按 seed 重采样的 bootstrap 95% CI、配对 t（df=n−1）与 Wilcoxon 精确检验；只比较共同 seed ≥5 的配置，输出 `experiments/results/paired_tests.md`（含 3 seeds 扫描版的版本为 `paired_tests_3seed.md`）。

```powershell
python scripts/paired_tests.py                                  # 主表：5 seeds
python scripts/paired_tests.py --min-seeds 3 --out experiments/results/paired_tests_3seed.md
```

| 对比（A − B） | 差值 | bootstrap 95% CI | p(t) | 显著 |
|---|---:|---|---:|---|
| CIFAR LoRA − CLIP-Adapter | +3.09 | [+2.94, +3.24] | <0.001 | 是 |
| CIFAR LoRA − CoOp | +5.28 | [+4.68, +5.92] | 0.0001 | 是 |
| CIFAR LoRA − linear probe | +6.53 | [+6.34, +6.81] | <0.001 | 是 |
| CIFAR Adapter − CoOp | +2.19 | [+1.56, +2.78] | 0.0028 | 是 |
| CIFAR CoOp − linear probe | +1.25 | [+0.48, +2.02] | 0.0473 | 是（边缘） |
| Flowers LoRA 随机头 − Adapter | +2.82 | [+2.69, +2.94] | <0.001 | 是 |
| Flowers LoRA 随机头 − CoOp | +3.82 | [+3.48, +4.09] | <0.001 | 是 |
| Flowers LoRA 随机头 − 文本头 | +5.19 | [+4.88, +5.50] | <0.001 | 是 |
| Flowers Adapter − CoOp | +1.00 | [+0.65, +1.37] | 0.0077 | 是 |
| Flowers 文本头 − CoOp | −1.37 | [−1.67, −0.98] | 0.0024 | 是（文本头更差） |
| Flowers linear probe − 文本头 | +0.84 | [+0.56, +1.11] | 0.0063 | 是（文本头更差） |
| Flowers CoOp − linear probe | +0.54 | [−0.18, +0.91] | 0.0669 | 否 |

结论：
1. 论文里的核心差距全部显著：LoRA 领先最强基线 CIFAR +3.09、Flowers +2.82；Flowers 随机头领先文本头 +5.19。
2. 细粒度上文本头不仅低于随机头，还显著低于 CLIP-Adapter（−2.37）、CoOp（−1.37）和 linear probe（−0.84），负结果很硬。
3. **方法学限制**：n=5 时 Wilcoxon/符号翻转的 p 下限是 0.0625，非参数检验不可能达到 0.05。所以主证据用「配对 t + bootstrap CI」，并在论文里明确写；若审稿人要求非参数显著，需要 10 seeds（成本约 2 倍 LoRA 训练时间，可后续补）。
4. CoOp 与 linear probe 在 Flowers 上差异不显著（p=0.067），正文不要写“CoOp 优于 linear”。

---

#### 消融迁移到 val 协议（2026-12-20）

7 个配置 × 5 seeds，全部走正式协议：CIFAR-100，16 train + 16 val / 类，10 epochs，`--eval-every 1`，val 选轮后对完整测试集复评。

```powershell
python scripts/run_ablation_val.py                 # 自动跳过已完成的 (配置, seed)
python scripts/paired_tests.py --methods lora_abl_outproj_val,lora_abl_mlp_val,lora_cifar_textF_val,lora_abl_r2_val,lora_abl_r4_val,lora_abl_r16_val,lora_abl_a8_val,lora_abl_a32_val --out experiments/results/paired_tests_ablation.md
python scripts/plot_pareto.py
python scripts/plot_pareto_cross_dataset.py
```

输出：`experiments/results/ablation_val.csv`（主表）、`validation_cifar.csv`（选轮明细）、`curve_ablation.csv`（逐轮曲线）、`paired_tests_ablation.md`。

表 2：插入位置（5 seeds）

| 变体 | targets | 参数量 | Top-1 | 相对 both |
|---|---|---:|---:|---:|
| 只注意力输出 | `out_proj` | 147,456 | 79.77 ± 0.68 | −1.53 |
| 只 MLP | `c_fc + c_proj` | 737,280 | 81.10 ± 0.09 | −0.21（p=0.028） |
| 两者都插 | `out_proj + c_fc + c_proj` | 884,736 | **81.30 ± 0.13** | — |

表 3a：rank（alpha = 2r，5 seeds）

| r | alpha | 参数量 | Top-1 |
|---:|---:|---:|---:|
| 2 | 4 | 221,184 | 80.53 ± 0.45 |
| 4 | 8 | 442,368 | 80.84 ± 0.22 |
| 8 | 16 | 884,736 | 81.30 ± 0.13 |
| 16 | 32 | 1,769,472 | **81.74 ± 0.22**（比 r8 +0.44，p=0.0013） |

表 3b：alpha（r=8，5 seeds）

| alpha | alpha/r | Top-1 |
|---:|---:|---:|
| 8 | 1 | 80.96 ± 0.25 |
| 16 | 2 | 81.30 ± 0.13 |
| 32 | 4 | **81.61 ± 0.18**（比 a16 +0.30，p=0.0002） |

结论（相对旧 5 轮协议的修正）：
1. **MLP 仍是主贡献**：MLP-only 81.10 只比 both 低 0.21（差异显著但很小），out_proj-only 低 1.53。预算紧时 MLP-only 是合理折中。
2. **rank 不再“在 8 饱和”**：r16 比 r8 显著高 0.44；但参数翻倍只换来 0.44，r=8 仍是性价比拐点（论文写成“r≥8 收益递减”，不要写“饱和”）。
3. **alpha 的作用被低估**：r=8 时 alpha 16→32 还有 +0.30；而且 a32(r8) 与 r16(a32) 只差 0.13（p=0.054，不显著）。也就是说“r16 更好”很大程度是更新幅度（alpha/r）更大，而非秩本身——这是新增的可写进论文的解释。
4. 所有配置 val 都选第 10 轮，说明 10 轮内仍未过拟合；旧 5 轮协议确实偏早。

> 旧记录：§2026-12-16 的 A/B/C2 三张消融表是 5 轮、3 seeds 的旧协议，数值以本节为准（作为 epoch 预算对照保留）。

---

#### 分类头配置补 val 协议（2026-12-21）

补齐表 4a/4b 里仍然停留在“5 轮 × 3 seeds”的三个 CIFAR 配置，以及 Flowers 的文本头可训练配置。全部走正式协议（10 轮、val 选轮、完整测试集复评、5 seeds）。

```powershell
python scripts/run_head_val.py            # 4 配置 × 5 seeds，自动跳过已完成
python scripts/paired_tests.py --methods lora_cifar_textF_val,lora_head_random_val,lora_head_textft1e4_val,lora_head_textft1e2_val,lora_flowers_random_val,lora_flowers_textF_val,lora_flowers_textft1e4_val,clip_adapter_flowers_val50,coop_flowers_val40,linear_probe --out experiments/results/paired_tests_head.md
```

输出：`head_val.csv`、`head_flowers_val.csv`、`curve_head_val.csv`、`paired_tests_head.md`。

表 4a：CIFAR-100 分类头（5 seeds，10ep，val 选轮）

| 头 | 可训练 | Top-1 | 与冻结文本头比 |
|---|---|---:|---:|
| 文本头冻结 | 0 | 81.30 ± 0.13 | — |
| 文本头可训练 1e-4 | 51,300 | **82.05 ± 0.24** | +0.75（p=0.0017） |
| 文本头可训练 1e-2 | 51,300 | 77.57 ± 0.66 | −3.73（p=0.0004） |
| 随机头 | 51,300 | 79.43 ± 0.23 | −1.87（p=0.0002） |

表 4b：Flowers102 分类头（5 seeds，10ep，val 选轮）

| 头 | 可训练 | Top-1 | 与随机头比 |
|---|---|---:|---:|
| 随机头 | 51,300 | **96.61 ± 0.19** | — |
| 文本头可训练 1e-4 | 51,300 | 93.62 ± 0.17 | −2.99（p<0.001） |
| 文本头冻结 | 0 | 91.42 ± 0.33 | −5.19（p<0.001） |

结论（相对旧 5 轮协议的修正）：
1. **CIFAR 上“轻微微调文本头在噪声内”作废**：1e-4 稳定 +0.75（5 个 seed 全部提升），配对检验 p=0.0017。粗粒度数据上最优配置是“LoRA + 文本头小学习率微调（82.05）”，而不是完全冻结。
2. **1e-2 变差但没崩**：77.57 高于 zero-shot 75.75，但比冻结文本头低 3.73、比随机头低 1.86（p=0.004）。学习率是文本头能否救回来的关键变量。
3. **Flowers 上文本头可训练只能救回一部分**：91.42 → 93.62（+2.20，p<0.001），但仍比随机头低 2.99（p<0.001）；与 CLIP-Adapter 93.79 的差只有 0.17（p=0.082，不显著），即“文本头可训练”只是追平了适配器基线，没有解决细粒度分类器不足的问题。
4. 因此跨数据结论更精确：粗粒度 → 语言初始化头 + 小学习率微调最好；细粒度 → 必须换任务特定头。语言先验本身并非无效，而是容量/可分性不够。

#### Data efficiency 迁到 val 协议（2026-12-22）

旧 Fig. 2 是 5 轮定死 + 3 seeds 的数字，与主表协议不一致。`scripts/run_shots_val.py` 把 shots 扫描迁到同一协议：shots ∈ {1,2,4,8,16} × 5 seeds，10 epochs，每类留 16 张 val，按 val 选轮后用完整测试集复评。

```powershell
.\.venv\Scripts\python.exe scripts\run_shots_val.py
# 输出：experiments/results/shots_val.csv、validation_shots.csv、curve_shots_val.csv
python scripts/plot_data_efficiency.py   # 重新生成 reports/figures/data_efficiency.png/pdf
```

| shots | Top-1 | Top-5 | 选中的 epoch | 与 zero-shot（75.75）差 |
|---:|---:|---:|---|---:|
| 1 | 76.91 ± 0.55 | 95.16 | 全部 10 | +1.16 |
| 2 | 77.83 ± 0.57 | 95.42 | 全部 10 | +2.08 |
| 4 | 78.60 ± 0.51 | 95.62 | 全部 10 | +2.85 |
| 8 | 79.75 ± 0.36 | 96.19 | 全部 10 | +4.00 |
| 16 | **81.30 ± 0.13** | **96.60** | 全部 10 | +5.55 |

结论：
1. **16-shot 复现主表**：81.30 ± 0.13 与 `validation_cifar.csv` 的 `lora_cifar_textF_val` 完全一致，说明驱动脚本与主实验走的是同一条路径（同一个划分、同一个选轮逻辑）。
2. **曲线未饱和**：1→16 共 +4.39，且每次翻倍仍有 0.8～1.6 的稳定增益；论文里 16-shot 只是工作点，不是饱和点。
3. **1-shot 已经高于 zero-shot 1.16**：视觉 LoRA 在极端低样本下仍能起作用，但 CIFAR 上 16-shot 线性头（74.77）反而不如 zero-shot，说明“能不能用上语言先验”比“样本多少”更决定性能。
4. **没有过拟合迹象**：25 个 run 的 val 全部选到第 10 轮，与 CIFAR 对 epoch 不敏感的旧结论一致。
5. 旧 5 轮数字（77.16/77.15/78.36/80.01/81.42）作废，仅保留在历史记录里。

#### 文本原型 vs 图像原型诊断（2026-12-22）

原假设是「细粒度类名在文本空间更接近，所以文本原型分不开花种」。两个无训练脚本把它变成可测量的量：

```powershell
.\.venv\Scripts\python.exe scripts\text_separability.py     # 类名两两相似度
.\.venv\Scripts\python.exe scripts\prototype_alignment.py   # 文本原型 vs 16-shot 类均值（NCM）
```

| 诊断量 | CIFAR-100 | Flowers102 |
|---|---:|---:|
| 文本最近邻相似度（类名 vs 最近类名） | 0.840 | 0.770 |
| 图像类均值最近邻相似度 | 0.881 | 0.900 |
| zero-shot（文本原型 Top-1） | 75.75 | 70.40 |
| NCM（16 张训练图的类均值，5 seeds） | 75.18 ± 0.34 | **93.63 ± 0.11** |
| NCM − zero-shot | −0.57 | **+23.23** |

结论：
1. **原假设被推翻**：Flowers 类名的平均最近邻相似度更低（0.770 < 0.840），只有 7.8% 的类有 >0.9 的近似重名（CIFAR 2.0%）。「细粒度类名更挤」不成立。
2. **真正的判别量是「16 张图能不能打败类名」**：CIFAR 上 NCM 75.18 打平 zero-shot 75.75，语言先验是够用的免费先验；Flowers 上 NCM 93.63 远高于 70.40，类名丢掉了特征里已有的信息。
3. 这也解释了头选择的排序：CIFAR 文本头从「和 NCM 一样好」的起点出发，所以最好；Flowers 随机头能利用 NCM 已经证明存在的可分性。
4. 输出：`experiments/results/text_separability.csv`、`text_separability.md`、`prototype_alignment.csv`；§4.7 Table 5 与 §5.1 诊断已按此改写，`check_paper_numbers.py` 已纳入这些数字。

#### 逐类误差解剖（2026-12-22）

`scripts/error_anatomy.py` 把「NCM − zero-shot」拆到类级别，检验类名失效是否集中在近似重名的类上（只用缓存特征，5 seeds 取平均）。

```powershell
.\.venv\Scripts\python.exe scripts\error_anatomy.py
# 输出：experiments/results/error_anatomy.csv、error_anatomy_summary.csv/.md、reports/figures/error_anatomy.png/pdf
```

| 数据集 | 平均 zero-shot | 平均 NCM | 平均 Δ | ρ(Δ, 文本最近邻相似度) | 高歧义 11 类 Δ | 其余 Δ |
|---|---:|---:|---:|---|---:|---:|
| CIFAR-100 | 75.75 | 75.18 | −0.57 | 0.036（p=0.72） | +1.27 | −0.80 |
| Flowers102 | 69.56 | 94.86 | **+25.30** | 0.068（p=0.50） | +49.53 | **+22.38** |

（此表按类等权平均，与按样本加权的整体准确率略有差异：Flowers 整体是 70.40 / 93.63。）

结论：
1. **类名失效与「名字有多像」基本无关**：两数据集的 Spearman 相关都接近 0（p>0.5），散点图（`error_anatomy.png`）是平坦的云。
2. **Flowers 上的失效是普遍的，不只是重名**：即使排除最近邻相似度最高的 10% 类，剩余类的 NCM 仍比类名高 22.38；高歧义类更高（+49.53），但只是程度差异，不是来源差异。
3. **CIFAR 上方向相反且很小**：整体 Δ=−0.57，只有少量类（如 crocodile、leopard）出现「数据略胜类名」。
4. 因此 §4.7 的解释应是「类名与图像结构整体不匹配」，而不是「部分类名撞车」。这条分析已并入 `P1_draft.md` §4.7.1（2026-12-22，含 DTD 第三面板）。

#### 第三个数据集 DTD（纹理，47 类）（2026-12-22）

目的：按交接文档 §13 的建议，先在 §6.7 诊断框架下量 NCM vs zero-shot，再决定是否跑全套。DTD 既不是粗粒度物体（CIFAR）也不是细粒度花种（Flowers），而是 47 个纹理描述词（banded / striped / …），用来检验「NCM − zero-shot → 头选择」是否只是 CIFAR/Flowers 两点的巧合。

数据与准备：
- 来源：`tanganke/dtd`（HF 镜像 parquet，train 3,760 = 官方 train+val，80/类；test 1,880 = 官方 test，40/类），下载到 `data/dtd_raw/{train,test}.parquet`（已 `.gitignore`）。
- `scripts/prepare_dtd.py` → `data/dtd/{train,test}.parquet` + `classes.json`（`img`/`fine_label` 列，与 CIFAR/Flowers 同构）。
- 特征缓存 `experiments/features/dtd_{train,test}_ViT-B-32.pt`（由 `prototype_alignment.py` 首次生成）。
- 协议同 CIFAR：16 train + 16 val / 类（752 / 752），val 选轮、测试只评一次、5 seeds。

```powershell
# 零样本与线性探针
python scripts/run_zero_shot.py --pretrained weights/open_clip_pytorch_model.bin --dataset dtd --classes-json data/dtd/classes.json --parquet data/dtd/test.parquet
python scripts/run_linear_probe.py --dataset dtd --data-root data/dtd --classes-json data/dtd/classes.json --shots 16 --seeds 0,1,2,3,4
python scripts/run_linear_probe.py --dataset dtd --data-root data/dtd --classes-json data/dtd/classes.json --shots 0
# 诊断（text_separability.py / prototype_alignment.py 的 DATASETS 已加入 dtd）
python scripts/text_separability.py
python scripts/prototype_alignment.py
# 全套 val 协议（LoRA 4 个头配置 + CoOp 20/40ep + CLIP-Adapter 20/50ep，共 40 run，按 (tag, seed) 续跑）
python scripts/run_dtd_val.py
# 统计、提示词敏感性
python scripts/summarize_ci.py
python scripts/paired_tests.py
python scripts/prompt_sensitivity.py
```

诊断（先于全套实验）：

| 诊断量 | 值 |
|---|---:|
| 文本最近邻相似度（均值） | 0.8013 |
| 最近邻相似度 > 0.9 的类占比 | 4.26% |
| 图像类均值最近邻相似度 | 0.8635 |
| zero-shot（标准模板） | 50.85 |
| NCM（16 张图类均值，5 seeds） | 68.53 ± 0.45 |
| NCM − zero-shot | **+17.68** |
| 16-shot linear probe | 69.50 ± 0.62（full 76.97） |

主结果（5 seeds，val 协议，Top-1 %）：

| 方法 | Top-1 | Top-5 | 可训练参数 | 选中预算 / epoch |
|---|---:|---:|---:|---|
| zero-shot | 50.85 | 80.96 | 0 | — |
| linear probe（16-shot） | 69.50 ± 0.62 | 92.38 | 24,111 | — |
| CoOp | 69.33 ± 0.77 | 92.89 | 8,192 | 40ep（val 69.47 > 20ep 69.20） |
| CLIP-Adapter | 73.00 ± 0.92 | 94.04 | 131,712 | 50ep（val 72.36 > 20ep 71.92） |
| LoRA + 文本头冻结 | 71.06 ± 0.86 | 93.16 | 884,736 | 10ep |
| LoRA + 文本头 1e-4 | 72.79 ± 0.85 | 94.20 | 908,847 | 10ep |
| LoRA + 文本头 1e-2 | 71.34 ± 0.83 | 92.27 | 908,847 | 10ep |
| LoRA + 随机头 | **73.59 ± 1.09** | **94.42** | 908,847 | 10ep |

关键配对检验（同 seed，bootstrap 20,000）：

| 对比 | 差值 | 95% CI | p(t) | 结论 |
|---|---:|---|---:|---|
| 随机头 − 文本头冻结 | +2.52 | [+1.36, +4.00] | 0.0274 | 显著 |
| 随机头 − 文本头 1e-4 | +0.80 | [−0.06, +1.95] | 0.2615 | 不显著（打平） |
| 随机头 − 文本头 1e-2 | +2.25 | [+1.01, +3.29] | 0.0249 | 显著 |
| 文本头 1e-4 − 文本头冻结 | +1.73 | [+1.29, +2.16] | 0.0027 | 显著 |
| 文本头 1e-2 − 文本头冻结 | +0.28 | [−0.79, +1.57] | 0.7042 | 不显著 |
| LoRA 随机头 − CLIP-Adapter | +0.59 | [−0.63, +1.84] | 0.4663 | 不显著（打平） |
| LoRA 文本头冻结 − CLIP-Adapter | −1.94 | [−2.53, −1.10] | 0.0094 | Adapter 显著更好 |
| LoRA 文本头 1e-4 − CLIP-Adapter | −0.21 | [−0.93, +0.85] | 0.7123 | 不显著（打平） |
| CoOp − linear probe | −0.17 | [−0.62, +0.18] | 0.4991 | 不显著（打平） |

提示词敏感性（`prompt_sensitivity.csv`，同一份缓存测试特征）：

| 模板 | CIFAR-100 | Flowers102 | DTD |
|---|---:|---:|---:|
| `a photo of a {c}.`（论文标准模板） | 75.75 | 70.40 | 50.85 |
| 单模板最好 | 75.75 | 71.85（`…, a type of flower.`） | 55.80（`a {c} texture.`） |
| generic 7 模板集成 | 76.11 | 70.95 | 52.77 |

结论：
1. **诊断方向成立**：NCM 68.53 比 zero-shot 50.85 高 17.68，预测「任务特定头更好」；实测随机头 73.59 比冻结文本头 71.06 高 2.52（显著），冻结文本头也低于 CLIP-Adapter 1.94。
2. **但 DTD 是中间情形，不是 Flowers 的复制**：文本头 1e-4 把冻结文本头拉高 1.73，与随机头打平（+0.80，n.s.）。「必须换随机头」在 DTD 上不成立，应表述为「冻结文本头明显落后；小步微调后可与任务特定头持平」。
3. **「视觉 LoRA 是共同成分」在 DTD 上不成立**：LoRA 随机头与 CLIP-Adapter 打平（+0.59，n.s.），LoRA 文本头冻结还显著低于 CLIP-Adapter。LoRA 的优势是数据集相关的，不是普遍的。
4. **文本头学习率「开关」效应是 CIFAR 特有**：DTD 上 1e-2 没有崩（71.34 vs 冻结 71.06，n.s.），与 Flowers（93.62 vs 91.42，+2.20）一样是「微调有用、大步不崩」。
5. **提示词敏感性**：DTD 类名是形容词，标准模板语法不自然，换 `a {c} texture.` 零样本 +4.95；但即使取最好模板，NCM − zero-shot 仍为 +12.73（68.53 − 55.80），诊断结论不变。三个数据集的零样本都在 ±1 左右浮动（CIFAR 集成 +0.36、Flowers 最好模板 +1.45），说明单一模板的零样本是保守参照，但不会改变头选择的排序。
6. 合并到论文时：§4.7 要把「粒度」降为相关变量，主规则写成诊断量；§4.2 的「LoRA 是共同成分」和 §4.5 的「学习率是开关」需要加上 DTD 的反例限定。

#### DTD 逐类误差解剖（2026-12-22）

`scripts/error_anatomy.py` 的 `DATASETS` 加入 dtd（图改为三面板），重跑 `python scripts/error_anatomy.py`：

| 数据集 | 平均 zero-shot | 平均 NCM | 平均 Δ | ρ(Δ, 文本最近邻相似度) | 高歧义类数 | 高歧义 Δ | 其余 Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| DTD | 50.85 | 68.53 | **+17.68** | −0.014（p=0.93） | 6 | +22.58 | **+16.96** |

结论：与 Flowers 同型——Δ 与「类名有多像」无关（ρ≈0，p=0.93），去掉名字最相似的 6 类后其余 41 类仍平均 +16.96，说明 DTD 上「16 张图胜过类名」也是整体现象，而不是个别近义词（如 banded / striped）造成的。已写入 `P1_draft.md` §4.7.1 与 Figure 5 说明，`check_paper_numbers.py` 已纳入 DTD 的 ρ、p 与两个 Δ。

---

#### 诊断量随每类样本数的变化（diagnostic shots，2026-12-22）

问题：诊断量 NCM − zero-shot 需要 16 张/类吗？只读缓存特征（CPU，另一会话占用 GPU 时也能跑），同 5 seeds 的 `few_shot_split_indices`，shots ∈ {1,2,4,8,16}。

```powershell
python scripts/diagnostic_shots.py        # → experiments/results/diagnostic_shots.csv
python scripts/plot_diagnostic_shots.py   # → reports/figures/diagnostic_shots.{png,pdf}
```

| shots/类 | CIFAR-100 NCM Δ | CIFAR-100 LP Δ | Flowers102 NCM Δ | Flowers102 LP Δ | DTD NCM Δ | DTD LP Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | −32.88 | −29.93 | −2.20 | −1.41 | −11.45 | −9.42 |
| 2 | −20.47 | −20.89 | +11.82 | +8.11 | +1.04（4/5 seed 正） | +0.26（3/5 seed 正） |
| 4 | −10.82 | −13.09 | +19.09 | +13.81 | +10.54 | +7.82 |
| 8 | −4.45 | −6.34 | +21.73 | +18.22 | +14.94 | +14.06 |
| 16 | −0.57 | −0.60 | +23.23 | +21.93 | +17.68 | +18.10 |

（LP = 同一划分上的逻辑回归线性头，C=1.0；其 16-shot 划分用 `few_shot_split_indices` 的 16 张，与 `linear_probe.csv` 的 `few_shot_indices` 抽样不同，所以数值与主表 74.77/92.26/69.50 略有差异，属正常。）

结论：
1. **1 张/类不够**：三个数据集 Δ 均值全为负（CIFAR、DTD 5/5 seed 为负，Flowers 4/5 seed 为负），NCM 与线性探针一致，无法区分两类情形（Flowers 1-shot 68.20 < 70.40，DTD 1-shot 39.40 < 50.85）。
2. **4 张/类开始符号稳定**：NCM 与 LP 都是 5/5 seed 同号；NCM 4-shot 区间 DTD +8.19 ~ +12.02、Flowers +18.10 ~ +19.94、CIFAR −11.84 ~ −10.01；LP 4-shot 区间 DTD +5.21 ~ +9.47、Flowers +13.25 ~ +14.15、CIFAR −14.08 ~ −11.69。2 张/类时 DTD 处于临界（NCM +1.04，LP +0.26）。
3. 实用结论：诊断的成本可以从 16 张/类降到约 4 张/类（四分之一预算），仍是 training-free；16-shot NCM 行复现 Table 5；符号在两种 16-shot 分类器（NCM / 逻辑回归）的每一个 shots × 数据集格子上都一致。
4. 已写入 `P1_draft.md` §4.7 第 6 点、Figure 4（两面板：NCM 左、LP 右；原逐类解剖图顺延为 Figure 5）与 §5.1 末句；`check_paper_numbers.py` 已纳入 15 个 NCM Δ、15 个 LP Δ 与 4-shot 的 seed 区间（166 项）。

#### 诊断量在 CIFAR-100-C 上的稳定性（域偏移，2026-12-25）

问题：诊断量 `NCM − zero-shot` 都算在同一测试集上，若测试集发生分布偏移，符号还成立吗？做法是**干净训练、带噪部署**：16-shot 类均值仍从干净训练集取，只替换测试集为官方 CIFAR-100-C（15 腐蚀 × 5 档，每格 10,000 张，5 seeds）。

```powershell
python scripts/fetch_cifar100c.py                  # 下载 + 解压 + 转 parquet + 诊断（可断点续传）
python scripts/prepare_cifar100_c.py --severities 1,2,3,4   # → data/cifar100_c/<corruption>_s<sev>/
python scripts/domain_shift_diagnostic.py --severities 1,2,3,4,5 --limit 0
```

- 干净基线复现 Table 5：75.75 / 75.18 / −0.57（与 §4.7 完全一致，可作为数据对齐的校验）。
- 5 档均值：zero-shot 61.61→35.50，NCM 57.89→29.63，Δ −3.72→−5.87，**75 个格子全为负**，范围 −0.05 ～ −8.56。
- 平均随严重度单调、但有递减；逐腐蚀类型只有 5/15 单调，brightness 稳定在 −2 附近，pixelate（−3.10→−0.05）与 glass_blur（−5.21→−3.25）反向收敛。
- 已写入 `P1_draft.md` §4.7.2 + Table 6；`check_paper_numbers.py` 已纳入 6 行 × 3 列与 4 个端点（222 项）。

#### 腐蚀测试集上的分类头排序（域偏移第二阶段，2026-12-28）

问题：§4.7.2 的诊断只算冻结特征，没回答「干净训练得到的『冻结文本头优于随机头』在腐蚀测试集上是否还成立」。做法是**干净 16-shot 训练、腐蚀测试集评测**，超参与 Table 4a/4b 完全一致（r=8、α=16、lr 1e-4、10 轮、val 选轮），测试集换成 `data/cifar100_c/<corruption>_s5`，5 seeds。

```powershell
# 驱动在临时目录，正式脚本为 run_lora.py 直接指定腐蚀集数据根
python scripts/run_lora.py --dataset cifar100 --data-root data/cifar100_c/defocus_blur_s5 \
  --shots 16 --val-shots 16 --epochs 10 --eval-every 1 --lr 1e-4 --curve-test-limit 300 \
  --seeds 0,1,2,3,4 --tag lora_defocus_blur_s5_textF_val \
  --text-lora --head-init text --freeze-head \
  --out experiments/results/lora_cifar_c_heads.csv \
  --val-out experiments/results/validation_cifar_c_heads.csv
```

- 15 腐蚀 × 2 头 × 5 seeds = 150 行；**冻结文本头 15/15 全部优于随机头**，差 +1.81（impulse_noise）～ +8.31（defocus_blur），均值 +3.98，而干净测试集是 +1.87。
- 失焦/运动类增益最大（defocus +8.31、motion +7.07、zoom +6.68），噪声类最小（impulse +1.81、gaussian +2.26、shot +2.54）；绝对精度两者都大幅下降（defocus 51.98 / 43.66 vs 干净 81.30 / 79.43），所以结论是「相对排序稳定」而非「鲁棒」。
- 已写入 `P1_draft.md` §4.7.3 + Table 7，并同步 §4.7.2 末句与 §4.8 第一条；`check_paper_numbers.py` 纳入 30 个格子 + 4 个差值端点（259 项）。
- 注意：驱动脚本放在临时目录未入库，可重入的关键是先按 `(method, seed)` 去重再只补缺失 seed（中断/断电多次，CSV 曾出现重复行）。

#### 配对检验的 Holm 校正（2026-12-22）

```powershell
python scripts/multiple_comparison.py   # 读 paired_tests.md 的 p(t) → experiments/results/paired_tests_holm.md
```

按数据集分组（CIFAR 91 对、Flowers 15 对、DTD 36 对；含消融）。原始 p<0.05 显著的对数 → Holm 后仍显著：CIFAR 83 → 51，Flowers 13 → 12，DTD 27 → 14。
- 保留：CIFAR 文本头冻结 vs 随机头 +1.87（p_holm=0.012）及各基线；Flowers 随机头 vs 冻结 +5.19、vs 1e-4 +2.99、vs Adapter +2.82（p_holm≤0.001）。
- 不保留：CIFAR 文本头 1e-4 vs 冻结 +0.75（p_holm=0.063）；DTD 随机头 vs 冻结 +2.52（p_holm=0.30）、DTD 1e-4 vs 冻结 +1.73。
- 解读：同一组 5 seeds 派生的成对对比高度相关，Holm 把它们当独立检验会过度保守；论文主对比（每数据集的随机头 vs 冻结文本头）按预设口径不做族校正。该表只作 rebuttal 敏感性检查，不写进正文数字。

#### DTD 验证曲线（附录 B，2026-12-22）

`scripts/plot_curves.py` 增加 dtd 支持与 `--no-annotate`（曲线末端聚集时标签会重叠），新增图 `reports/figures/dtd_epoch_curves.{png,pdf}`：

```powershell
python scripts/plot_curves.py experiments/results/curve_dtd_val.csv --validation experiments/results/validation_dtd.csv --name dtd_epoch_curves --tags lora_dtd_textF_val,lora_dtd_textft1e4_val,lora_dtd_textft1e2_val,lora_dtd_random_val --no-annotate
```

- 四个 LoRA 头 val 均值：epoch 3 起随机头每个 epoch 都是最高（随机 72.0 vs 1e-2 70.5 vs 1e-4 68.6 vs 冻结 65.8），冻结文本头每个 epoch 最低；四个头 val 都选第 10 轮。
- 写入 `P1_draft.md` Appendix B 与 Figure B1；主图 `epoch_curves.png` 用原 tag 子集重出（默认值的写法未变）。

#### 文本塔 LoRA 消融（2026-12-23）

问题：前面所有结论都建立「只调视觉塔」上，审稿人会问为什么不动文本塔。本组把 LoRA 换到文本塔，其余协议与主表完全一致（16 shot、val 选轮、10 epochs、5 seeds、同一划分），分类器保持「冻结的文本原型、每步由（已适配的）文本编码器重算」，因此与主表「视觉塔 LoRA + 文本头冻结」构成干净对照。

```powershell
python scripts/run_text_lora_val.py   # 2 配置 × 3 数据集 × 5 seeds = 30 run，按 (tag, seed) 续跑
```

- `texttower`：`--text-lora --no-visual-lora`，只调文本塔（589,824 参数，视觉塔冻结）；
- `dual_text`：`--text-lora`，视觉 + 文本塔（1,474,560 参数）。

输出：`experiments/results/validation_text_lora.csv`（选轮明细）、`lora_text_lora_val.csv`、`curve_text_lora_val.csv`。

| 适配位置 | 可训练参数 | CIFAR-100 | Flowers102 | DTD |
|---|---:|---:|---:|---:|
| 视觉塔（主表口径） | 884,736 | **81.30 ± 0.13** | 91.42 ± 0.33 | 71.06 ± 0.86 |
| 只调文本塔 | 589,824 | 78.04 ± 0.34 | 95.03 ± 0.22 | 73.24 ± 0.87 |
| 双塔 | 1,474,560 | 81.70 ± 0.24 | **95.09 ± 0.33** | **73.91 ± 0.61** |

结论：
1. **CIFAR-100 上只调文本塔明显更差**：78.04 比视觉塔的 81.30 低 3.26。粗粒度类名原型已接近 1,600 张图能提供的水平，往文本侧加容量没有收益。
2. **Flowers102 与 DTD 方向反转**：只调文本塔 95.03 / 73.24，比只调视觉塔高 3.61 / 2.18。
3. **两塔近似替代而非叠加**：双塔相对「更好的单塔」只多 0.40（CIFAR）、0.06（Flowers）、0.67（DTD）。
4. 已写入 `P1_draft.md` §4.3 的 Table 2b；`check_paper_numbers.py` 新增 6 个均值 + 6 个差值（现共 188 项）。
5. 口径说明：文本塔用与视觉塔相同的未调参设置（r=8、α=16、lr 1e-4），所以文本侧数字是参考点，不是调参后的上限；论文中如实写明。
6. 运行记录：2026-12-22 22:08 因关机中断于第 20/30 个 run，12-23 用同一命令续跑剩余 11 个；`validation_text_lora.csv` 共 30 行、无重复 (tag, seed)。

同日补齐的三项配套：

7. **附录 A 逐 seed 表**：`per_seed_table.py` 的方法项支持第三个元素指定别的 CSV，Tables A1–A3 各加两行（`LoRA, text tower only` / `LoRA, image + text tower`，取自 `validation_text_lora.csv`）；checker 的附录核对由 21 行变为 27 行。
8. **配对检验**：

```powershell
python scripts/paired_tests.py --validation experiments/results/validation_cifar.csv experiments/results/validation_flowers.csv experiments/results/validation_dtd.csv experiments/results/validation_text_lora.csv --methods lora_cifar_textF_val,lora_cifar_texttower_val,lora_cifar_dual_text_val,lora_flowers_textF_val,lora_flowers_texttower_val,lora_flowers_dual_text_val,lora_dtd_textF_val,lora_dtd_texttower_val,lora_dtd_dual_text_val --out experiments/results/paired_tests_text_tower.md
```

文本塔 vs 视觉塔：CIFAR −3.26（p<0.0001）、Flowers +3.61（p<0.0001）、DTD +2.18（p=0.0092），三种情况 bootstrap CI 均不含 0；双塔 vs 更好的单塔：CIFAR +0.40（p=0.0043）显著，Flowers +0.06（p=0.64）、DTD +0.67（p=0.0604，Wilcoxon 0.125）不显著。已据此在 §4.3 补 p 值。

9. **逐轮曲线图**：`plot_curves.py` 新增 `--color-per-panel`（每个面板重置颜色顺序，同一条件跨面板同色）与 `--legend-labels`（按键子串改图例），默认行为不变：

```powershell
python scripts/plot_curves.py experiments/results/curve_cifar_val.csv experiments/results/curve_flowers_val.csv experiments/results/curve_dtd_val.csv experiments/results/curve_text_lora_val.csv --validation experiments/results/validation_cifar.csv experiments/results/validation_flowers.csv experiments/results/validation_dtd.csv experiments/results/validation_text_lora.csv --name text_tower_curves --tags lora_cifar_textF_val,lora_cifar_texttower_val,lora_cifar_dual_text_val,lora_flowers_textF_val,lora_flowers_texttower_val,lora_flowers_dual_text_val,lora_dtd_textF_val,lora_dtd_texttower_val,lora_dtd_dual_text_val --no-annotate --color-per-panel --legend-labels "dual_text=both towers,textF=image only,texttower=text only"
```

产出 `reports/figures/text_tower_curves.{png,pdf}`，作为 Figure B2 写入附录 B（标题改为「Validation curves」）；三个面板在 epoch 10 时 val 仍在上升，对应 best_epoch 全为 10。

#### 交替训练 vs 联合训练（2026-12-24）

问题来源：AdaptCLIP（AAAI 2026）的消融声称「文本适配器与视觉适配器应交替学习，优于联合学习」。我们此前只做过联合训练，需要补一组交替对照才能回应这个主张。

```powershell
python scripts/run_text_lora_val.py --mode alt   # 交替 5+5，10 run（CIFAR+Flowers × 5 seeds）
python scripts/run_text_lora_val.py --mode eqb   # 20 轮等预算：联合 vs 交替 10+10，20 run
```

协议：`run_lora.py --alternate-epochs N`（前 N 轮只训视觉塔 LoRA、其余轮只训文本塔 LoRA，切换时 `optimizer.zero_grad(set_to_none=True)`；`snapshot` 保存两塔全部 LoRA，避免半程权重丢失）。分类器始终是冻结文本原型、每步由（已适配的）文本编码器重算，因此与 Table 2b 前三行同一口径。除轮数与切换点外，其余（16 shot、lr 1e-4、val 选轮、5 seeds、同一划分）与主表一致。

输出：`validation_text_alt.csv` / `lora_text_alt_val.csv` / `curve_text_alt_val.csv`（5+5）；`validation_text_eqb.csv` / `lora_text_eqb_val.csv` / `curve_text_eqb_val.csv`（20 轮）。

| 调度（总预算 10 轮） | CIFAR-100 | Flowers102 |
|---|---:|---:|
| 联合（两塔每轮同训） | **81.70 ± 0.24** | **95.09 ± 0.33** |
| 交替 5 视觉 + 5 文本 | 81.41 ± 0.26 | 92.75 ± 0.26 |

| 调度（总预算 20 轮） | CIFAR-100 | Flowers102 |
|---|---:|---:|
| 联合 | **81.79 ± 0.14** | **95.29 ± 0.29** |
| 交替 10 视觉 + 10 文本 | 81.38 ± 0.17 | 92.89 ± 0.28 |

结论：
1. **交替在两种预算下都没有赢**：10 轮时差 −0.29（CIFAR，p=0.011）/ −2.34（Flowers，p=0.0002）；20 轮等预算时差 −0.41（p=0.0008）/ −2.41（p=0.0001），且每个 seed 同号。
2. **Flowers 的 5+5 差距确实含预算混杂**：文本塔单独训练时 best_epoch 为 10/10/9/10/7，5 轮不够；因此补 20 轮对照把每个塔的预算补到 10 轮，结果方向不变，说明差距不是预算不足造成的。
3. **机制线索**：交替组视觉阶段第 5 轮训练精度已 99.6–99.8%、第 6 轮 100%；随后的文本阶段（第 11–20 轮）val 仅 +0.02（CIFAR）/ +1.37（Flowers）。联合训练每一批都同时更新两塔，不会先锁定一个已饱和的视觉表示。
4. 与 AdaptCLIP 的关系：论文正文按「方向相反」写（§4.3 Table 2c 与结论段），并说明异常检测设定训练数据规模大、缺少细粒度文本监督，两者不必冲突；口径仍保留为「开放问题」，不宣称普遍规律。
5. 已写入 `P1_draft.md` §4.3：Table 2b 增第 4 行（alternating 5+5）、新增 Table 2c、新增一段正文；`check_paper_numbers.py` 新增 6 个均值（现共 194 项）。
6. **附录 B 的 Figure B3**：`plot_curves.py` 新增 `--stage-switch N`（在该 epoch 画竖线标出交替阶段切换点），产出 `reports/figures/alternate_vs_joint_curves.{png,pdf}`：

```powershell
python scripts/plot_curves.py experiments/results/curve_text_eqb_val.csv --validation experiments/results/validation_text_eqb.csv --name alternate_vs_joint_curves --tags lora_cifar_joint20_eqb_val,lora_cifar_alternate20_eqb_val,lora_flowers_joint20_eqb_val,lora_flowers_alternate20_eqb_val --no-annotate --color-per-panel --legend-labels "joint20=joint (both towers),alternate20=alternating (10 + 10)" --stage-switch 10
```

Flowers102 面板上联合曲线在全部 20 个 epoch 都高于交替（最小差距 2.79），交替的文本阶段只把 val 从 90.74 抬到 92.11；CIFAR-100 两条曲线在约 1 个点内交错，末轮 val 相差 0.10（测试差 0.41），第 6 轮起都走平。

---

### 2027-01-01：Stanford Cars 第四数据集（诊断边界检验）

问题来源：论文 Limitations 原来只能写「Stanford Cars 这类 16-shot 分类器只略好于类名的数据集未测试」，那是猜测。补第四个数据集把它变成实测，并检验诊断规则在最贴近分界线的位置是否仍成立。

数据接入：

```powershell
# hf 主站不可用，走镜像；首次传输的两个分片不完整，用 -C - 续传
curl.exe -L --fail -C - -o data/cars_raw/train-00000-of-00002.parquet "https://hf-mirror.com/datasets/tanganke/stanford_cars/resolve/main/data/train-00000-of-00002.parquet"
# test-0000{0,1}、train-00001 同理
python scripts/prepare_cars.py     # → data/cars/{train,test}.parquet + classes.json
```

- train 8,144 / test 8,041（官方划分）；196 个类名直接取自 parquet 的 `huggingface` 元数据 `label.names`，不手抄
- 每类中位 42 张、最少 24 张：**5/196 个类不足 32 张**，`few_shot_split_indices` 自动把这几类 val 降到 8–15 张，其余 191 类严格 16 train + 16 val；这是唯一偏离主协议的数据集，涉及 2.6% 的类

实验：

```powershell
python scripts/run_zero_shot.py --dataset cars --parquet data/cars/test.parquet --classes-json data/cars/classes.json --pretrained weights/open_clip_pytorch_model.bin
python scripts/run_linear_probe.py --dataset cars --data-root data/cars --classes-json data/cars/classes.json --shots 16 --seeds 0,1,2,3,4
python scripts/diagnostic_shots.py --datasets cars --out experiments/results/diagnostic_shots_cars.csv
python scripts/text_separability.py --datasets cars --out experiments/results/text_separability_cars.csv
python scripts/prototype_alignment.py --datasets cars --out experiments/results/prototype_alignment_cars.csv
python scripts/run_cars_val.py --seeds 0,1,2,3,4     # 40 run：LoRA 四头 + CoOp 20/40 + Adapter 20/50
```

⚠️ 踩坑：`run_linear_probe.py` 的特征缓存按 `--dataset` 命名，只改 `--data-root` 会静默复用 CIFAR-100 特征（首跑得到 74.4–74.9 的 CIFAR 数字，5 行已删）。现已在缓存里记录 `data_root`，不一致直接报错退出。

结果（16-shot，5 seeds，val 选轮）：

| 方法 | Top-1 | Top-5 |
|---|---:|---:|
| zero-shot | 85.67 | 99.10 |
| 线性探针 | 84.99 ± 0.32 | 98.85 |
| CoOp 20ep（val 选） | 88.33 ± 0.14 | 99.22 |
| CLIP-Adapter 20ep（val 选） | 88.21 ± 0.27 | 98.99 |
| LoRA 文本头冻结 | 87.68 ± 0.27 | 99.02 |
| LoRA 文本头 1e-4 | **90.11 ± 0.37** | 99.28 |
| LoRA 文本头 1e-2 | 85.59 ± 0.36 | 97.73 |
| LoRA 随机头 | 88.85 ± 0.55 | 98.82 |

诊断量（NCM − zero-shot，shots = 1/2/4/8/16）：−39.89 / −24.93 / −13.27 / −5.57 / −1.33；线性探针 −38.32 / −26.91 / −15.93 / −6.97 / −0.47，全过程为负。
类名可分性：文本最近邻均值 0.843，30.6% 的类有 >0.9 的近重复（CIFAR 2.0%、Flowers 7.8%、DTD 4.3%）；图像最近邻 0.864。

结论：

1. Cars 的 Δ 为负（−1.32），与 CIFAR 同向；原来猜的「略好于类名」是错的，实测是「略差于类名」。
2. 二元表述「Δ<0 ⇒ 冻结文本头最优」在 Cars 上不成立：冻结文本头 87.68 比随机头 88.85 低 1.17（$p=0.0033$，5/5 seeds），按 1e-4 微调后 90.11 反超 1.26（$p=0.0047$，5/5 seeds）；1e-2 崩到 85.59，与 CIFAR 的「学习率开关」一致。
3. 因此规则应表述为「Δ 选家族，家族内部需要小步微调原型」；边界（|Δ|<1.5）时不保证冻结变体最优。
4. 类名拥堵解释再次被否：Cars 的类名拥挤度远高于 CIFAR（30.6% vs 2.0%），文本原型仍然赢。

已写入：`P1_draft.md`（Table 1 加两列、新增 Table 4d、Table 5 加行、§4.1/§4.2/§4.7/§4.8、参考文献 Krause et al. 2013）；`P1_icme.md`（Table 1 加列、Table 2 加行、摘要 141 词、§4.1–§4.3 与 §5、引用重编号 [1]–[15]）；`check_paper_numbers.py` 由 259 项增至 279 项。

---

## 5. 关键结论（当前可写进论文的版本）

1. **16-shot 下，随机分类头是主要瓶颈**：即使 LoRA 改了特征，随机头也会把 1600 张图背下来。文本原型初始化把 zero-shot 的语言先验保留下来，头不需要从零学。
2. **LoRA 的增益来自“改图像特征、不改语言分类器”**：冻结文本头后，初始就是 75.75，LoRA 把图像特征往文本原型方向推，10 轮 + val 选轮后 81.30。
3. **参数效率高**：884,736 个可训练参数（约 0.58%），8 GB 显存足够，单 seed 训练约 3–5 分钟（10 轮）。
4. **不是 epoch 调出来的（已用验证集确认）**：CIFAR-100 每类留 16 张 val，10 轮里五个 seed 都选到最后一轮，val 选轮 → 完整测试集 81.30 ± 0.13，和 5 轮的 81.42 ± 0.23 在噪声内。
5. **MLP 是主要贡献者**：只插 MLP 81.10 ± 0.09，只插 `out_proj` 79.77 ± 0.68，两者都插 81.30 ± 0.13；`out_proj` 的边际增益 +0.20（p=0.028，显著但很小）。
6. **rank 收益递减、不是饱和**：r=2 80.53、r=4 80.84、r=8 81.30、r=16 81.74 ± 0.22（比 r8 显著 +0.44）；参数翻倍换 0.44，r=8 仍是性价比拐点。
7. **语言初始化是主要增益来源**：同 10ep + val 选轮，随机头 79.43%，文本头冻结 81.30%，差 +1.87（p=0.0002）。
8. **文本头要“小步微调”**：文本头微调 1e-4 到 82.05（+0.75，p=0.0017，5 个 seed 全部提升）；1e-2 掉到 77.57（比冻结低 3.73）；alpha 在 16→32 仍有 +0.30，但 a32(r8) 与 r16 只差 0.13，说明增益更可能来自更新幅度而非秩。
9. **低样本也有效（2026-12-22 用 val 协议重跑）**：1-shot 76.91%（比 zero-shot +1.16）、2-shot 77.83%、4-shot 78.60%、8-shot 79.75%、16-shot 81.30%（+5.55）；每次翻倍约 +0.8～1.6，16-shot 仍未饱和，25 个 run 的 val 全部选到第 10 轮。
10. **CoOp 只调 prompt 不够**：最佳 CoOp 76.02%（20ep，8,192 参数，val 协议），与 zero-shot 的 CI 重叠，比 LoRA + 文本头低 5.28；增益主要来自视觉特征适配，而不只是 prompt。
11. **CLIP-Adapter 是强基线但仍低 3.09**：最佳 78.21%（20ep，131,712 参数），比 zero-shot 高 2.46、比 CoOp 高 2.19，但比 LoRA + 文本头低 3.09；参数效率阶梯为 8k→76.02、132k→78.21、885k→81.30。
12. **跨数据反转**：Flowers102 上 linear probe 92.26 > zero-shot 70.40；随机头 LoRA 96.61 ± 0.19 最佳；冻结文本头 91.42 ± 0.33（低 5.19），文本头可训练 1e-4 只到 93.62 ± 0.17（+2.20，但与 CLIP-Adapter 93.79 差 0.17、p=0.082 不显著，仍比随机头低 2.99）。说明细粒度问题上“放开文本头”只能追平适配器基线，真正的瓶颈是文本原型的可分性/容量，必须换任务特定头。

---

## 6. W2 消融实验配置

统一条件：CIFAR-100 16-shot、seeds 0/1/2、5 epochs、文本头冻结、L2 归一化、batch 32、lr 1e-4。**每次只改一个因素。**

### A. LoRA 插入位置

| 变体 | targets | tag |
|---|---|---|
| 只注意力输出 | `out_proj` | `lora_out_proj` |
| 只 MLP | `c_fc c_proj` | `lora_mlp` |
| 两者都插（主） | `out_proj c_fc c_proj` | `lora_both` |

```powershell
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 8 --alpha 16 --targets out_proj --tag lora_out_proj --out experiments/results/ablation_placement.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 8 --alpha 16 --targets c_fc c_proj --tag lora_mlp --out experiments/results/ablation_placement.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 8 --alpha 16 --targets out_proj c_fc c_proj --tag lora_both --out experiments/results/ablation_placement.csv
```

回答：注意力输出和 MLP 各贡献多少？如果两者都插只比单插高不到 0.3 个点，可以考虑只插更便宜的那个。

结果见 §4 的“2026-12-16：A 插入位置”。

### B. Rank

| r | alpha | 说明 |
|---|---|---|
| 2 | 4 | 最小容量 |
| 4 | 8 | 小容量 |
| 8 | 16 | 主结果 |
| 16 | 32 | 大容量 |

**关键**：`alpha=2r`，保持 `alpha/r=2` 不变，否则 rank 和缩放混在一起，无法归因。

```powershell
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 2 --alpha 4 --targets out_proj c_fc c_proj --tag lora_r2 --out experiments/results/ablation_rank.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 4 --alpha 8 --targets out_proj c_fc c_proj --tag lora_r4 --out experiments/results/ablation_rank.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 8 --alpha 16 --targets out_proj c_fc c_proj --tag lora_r8 --out experiments/results/ablation_rank.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 16 --alpha 32 --targets out_proj c_fc c_proj --tag lora_r16 --out experiments/results/ablation_rank.csv
```

回答：多少 rank 够用？选“比最佳低不超过 0.3 个点”的最小 r，参数效率最好。

结果见 §4 的“2026-12-16：B rank”。

### C. 分类头

| 变体 | 命令差异 | tag |
|---|---|---|
| 文本头冻结（主） | `--head-init text --freeze-head` | `lora_text_frozen` |
| 文本头微调（小 lr） | `--head-init text --head-lr 1e-4` | `lora_text_ft1e4` |
| 文本头微调（大 lr） | `--head-init text --head-lr 1e-2` | `lora_text_ft1e2` |
| 随机头（同 5 epochs） | `--head-init random --head-lr 1e-2` | `lora_random` |

```powershell
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --tag lora_text_frozen --out experiments/results/ablation_head.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --head-lr 1e-4 --lr 1e-4 --tag lora_text_ft1e4 --out experiments/results/ablation_head.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --head-lr 1e-2 --lr 1e-4 --tag lora_text_ft1e2 --out experiments/results/ablation_head.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init random --head-lr 1e-2 --lr 1e-4 --tag lora_random --out experiments/results/ablation_head.csv
```

回答：语言先验值多少？冻结是否必要？如果微调头和冻结头差不多，说明语言先验本身比“冻结”更关键；如果微调明显掉，说明冻结保护了先验。

结果见 §4 的“2026-12-16：C 分类头”。

### C2. Alpha 消融（新增）

固定 r=8，只改 alpha：

| alpha | alpha/r | 说明 |
|---|---|---|
| 8 | 1 | 弱更新 |
| 16 | 2 | 主结果 |
| 32 | 4 | 强更新 |

```powershell
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 8 --alpha 8 --targets out_proj c_fc c_proj --tag lora_alpha8 --out experiments/results/ablation_alpha.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 8 --alpha 16 --targets out_proj c_fc c_proj --tag lora_alpha16 --out experiments/results/ablation_alpha.csv
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --r 8 --alpha 32 --targets out_proj c_fc c_proj --tag lora_alpha32 --out experiments/results/ablation_alpha.csv
```

回答：LoRA 更新强度对精度的影响；alpha 太大是否过拟合或不稳定。alpha=16 和主结果相同，重跑是为了同一文件内可比。

结果见 §4 的“2026-12-16：C2 Alpha”。

### D. Epoch 敏感性

```powershell
python scripts/run_lora.py --shots 16 --epochs 30 --seeds 0 --head-init text --freeze-head --lr 1e-4 --eval-every 1 --curve-out experiments/results/curve_lora_both.csv --tag lora_curve --out experiments/results/ablation_epochs.csv
```

回答：第几轮饱和？是否过拟合？先用 1 个 seed 画曲线，确认趋势后再决定是否补 3 seeds。

注意：逐轮在 test 上评测只用于分析，不用于选模型；正式论文用 validation split 或固定 epoch。

### E. Shots（W2 可选，W3 必做）

```powershell
python scripts/run_lora.py --shots 1 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --tag lora_shots1 --out experiments/results/ablation_shots.csv
python scripts/run_lora.py --shots 2 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --tag lora_shots2 --out experiments/results/ablation_shots.csv
python scripts/run_lora.py --shots 4 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --tag lora_shots4 --out experiments/results/ablation_shots.csv
python scripts/run_lora.py --shots 8 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --tag lora_shots8 --out experiments/results/ablation_shots.csv
```

回答：低样本下 LoRA 的增益是否更大？这是论文里最有说服力的一张图之一。

结果见 §4 的“2026-12-16：E shots”。

### F. CoOp 基线

```powershell
python scripts/run_coop.py --shots 16 --epochs 20 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --tag coop_ctx16_20ep --out experiments/results/coop.csv
```

CoOp 复用 `experiments/features` 缓存，只训练 16×512 的 context；SGD 0.002 作为官方配方对照。

结果见 §4 的“2026-12-16：CoOp 基线”。

### G. CLIP-Adapter 基线

```powershell
python scripts/run_clip_adapter.py --shots 16 --epochs 5 --seeds 0,1,2 --tag clip_adapter_5ep --out experiments/results/clip_adapter.csv
```

冻结 CLIP，只训练视觉特征上的瓶颈残差适配器；文本头冻结。5 epochs 最佳，20/50 会过拟合。

结果见 §4 的“2026-12-16：CLIP-Adapter 基线”。

---

## 7. 代码改动清单

### 已完成

- `run_lora.py`：LoRA 注入、文本头、冻结头、L2 归一化、`--head-init`、`--freeze-head`、`--eval-every`、`--eval-init`。

### 本次要加

1. **`--tag`**：写入 CSV 的 `method` 列，区分 `lora_out_proj`、`lora_mlp`、`lora_r4` 等变体。
2. **`--curve-out`**：把逐轮 eval 的 `seed/epoch/top1/top5/train_loss/train_acc` 追加到单独 CSV，用于画 epoch 曲线。
3. **`scripts/aggregate_results.py`**：读取一个或多个结果 CSV，按实验条件分组，输出 mean±std 的 Markdown 表。

### 后续再加

- `--val-shots`：从训练集另抽 validation split，用于早停，替代 test 曲线选 epoch。
- `--dataset`：支持 Flowers102 / DTD，做跨数据验证。
- `--save-adapters`：保存每 seed 的 LoRA 权重，便于复现和可视化。

---

## 8. 文件索引

| 文件 | 内容 |
|---|---|
| `scripts/run_zero_shot.py` | zero-shot 基线 |
| `scripts/run_linear_probe.py` | 16-shot / full linear probe |
| `scripts/run_lora.py` | LoRA + 文本头主实验与消融 |
| `scripts/run_coop.py` | CoOp prompt 基线 |
| `scripts/run_clip_adapter.py` | CLIP-Adapter 视觉适配器基线 |
| `scripts/prepare_flowers102.py` | Flowers102 zip 转 parquet |
| `scripts/plot_pareto_cross_dataset.py` | 双数据集 Pareto 图 |
| `scripts/aggregate_results.py` | 结果汇总 |
| `scripts/plot_data_efficiency.py` | shots–Top-1 曲线 |
| `scripts/plot_pareto.py` | 参数量–Top-1 Pareto 图 |
| `reports/figures/data_efficiency.png` | data efficiency 图 |
| `reports/figures/pareto_params_top1.png` | 参数效率 Pareto 图 |
| `experiments/results/zero_shot.csv` | zero-shot |
| `experiments/results/linear_probe.csv` | linear probe |
| `experiments/results/lora.csv` | 随机头 v1 |
| `experiments/results/lora_norm_check.csv` | 随机头 + 归一化 |
| `experiments/results/lora_text_head.csv` | 主结果 |
| `experiments/results/ablation_*.csv` | W2 消融 |
| `experiments/results/summary.md` | 自动汇总表（mean±std） |

---

## 9. 注意事项

1. **不要跨协议比较**：随机头 30 epochs 的 49.84% 不能直接和文本头 5 epochs 的 81.42% 比；W2 会用同 5 epochs 重跑随机头。
2. **5 epochs 的来源**：seed 0 的测试曲线显示 5 轮已饱和；5–30 轮平坦。正式论文补 validation split。
3. **Top-5 高是正常的**：100 类里 Top-5 随机基线是 5%，96.68% 说明正确答案基本都在前 5。
4. **每跑完一组，先把命令和 CSV 追加到本文件，再写结论**；不要只留聊天记录。
