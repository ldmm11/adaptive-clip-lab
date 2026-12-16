# adaptive-clip-lab

**研究主题**：《面向多模态智能体的自适应表示与高效检索方法研究》

CLIP 少样本适配 + 跨模态检索自适应重排的统一实验底座。

- P1：任务条件化的 CLIP 参数高效适配
- P2：成本感知的跨模态检索自适应重排

## 快速开始

```powershell
# 零样本
python scripts/run_zero_shot.py --pretrained weights/open_clip_pytorch_model.bin

# 线性探针（全量 / 16-shot）
python scripts/run_linear_probe.py --shots 0
python scripts/run_linear_probe.py --shots 16
```

权重与 CIFAR-100 parquet 已从 ModelScope 下载到本地，不需要再走 HF。

## 当前结果（CIFAR-100，ViT-B/32）

| 方法 | Top-1 | Top-5 | 成本 |
|---|---:|---:|---|
| zero-shot | 75.75% | 93.78% | 2.59 ms/img，740 MB |
| linear probe（full） | 84.57% | 97.58% | fit 97 s |
| linear probe（16-shot） | 74.66 ± 0.25% | 94.12 ± 0.13% | 3 seeds |

发现：16-shot linear probe 低于 zero-shot，说明少样本下冻结特征 + 线性头不够，需要 PEFT 对照。

## 目录

- `configs/`：实验配置
- `src/`：数据、模型、引擎、分析
- `scripts/`：可执行入口
- `experiments/results/`：结果 CSV（不进 Git）
- `reports/`：周报、论文卡片、图

## 实验记录

所有数字写入 `experiments/results/*.csv`，并在周报中引用 exp_id。
