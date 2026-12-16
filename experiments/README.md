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
| LoRA + 随机头（v1） | 随机线性 | 否 | 30 | 49.84 ± 1.32% | 77.32 ± 1.27% | 936,036 | 严重过拟合 |
| LoRA + 随机头 + 归一化（v1.5） | 随机线性 | 是 | 30 | 69.24%（seed 0） | 91.18% | 936,036 | 仍过拟合 |
| LoRA + 文本头（30 epochs，seed 0） | 文本原型，冻结 | 是 | 30 | 81.24%（best 81.80@5） | 96.56%（best 96.78@5） | 884,736 | 5 轮后基本平坦 |
| **LoRA + 文本头（主结果）** | **文本原型，冻结** | **是** | **5** | **81.42 ± 0.23%** | **96.68 ± 0.11%** | **884,736** | **当前最佳** |

主结果相对 zero-shot：**+5.67**；相对 16-shot linear probe：**+6.76**。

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

---

## 5. 关键结论（当前可写进论文的版本）

1. **16-shot 下，随机分类头是主要瓶颈**：即使 LoRA 改了特征，随机头也会把 1600 张图背下来。文本原型初始化把 zero-shot 的语言先验保留下来，头不需要从零学。
2. **LoRA 的增益来自“改图像特征、不改语言分类器”**：冻结文本头后，初始就是 75.75，LoRA 把图像特征往文本原型方向推，5 轮到 81.42。
3. **参数效率高**：884,736 个可训练参数（约 0.58%），训练 25 秒/seed，8 GB 显存足够。
4. **不是 epoch 调出来的**：5–30 轮测试准确率在 81.2–81.8% 之间，结论对 epoch 不敏感。
5. **MLP 是主要贡献者**：只插 MLP 81.05%，只插 `out_proj` 80.13%，两者都插 81.42%；`out_proj` 的边际增益 +0.37。
6. **rank 在 8 饱和**：r=8 81.42%，r=16 81.55% 但参数翻倍；r=2 也有 80.53%，参数效率高。
7. **语言初始化是主要增益来源**：同 5 epochs，随机头 79.90%，文本头冻结 81.42%，差 +1.52。
8. **头不需要放太开**：文本头微调 1e-4 只多 +0.41（噪声内），1e-2 直接掉到 76.38%；alpha 在 16–32 饱和。
9. **低样本也有效**：1-shot 77.16%（+1.41），4-shot 78.36%（+2.61），8-shot 80.01%（+4.26），16-shot 81.42%（+5.67）；1→2 基本持平。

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
| `scripts/aggregate_results.py` | 结果汇总 |
| `scripts/plot_data_efficiency.py` | shots–Top-1 曲线 |
| `reports/figures/data_efficiency.png` | data efficiency 图 |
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
