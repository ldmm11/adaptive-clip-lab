# P1 论文提纲：When Does the Language Prior Help?

> 版本：2026-12-22（正文初稿完成版）  
> 目标：ICIC / PRCV / CVPR-ICCV Workshop（8 页左右，以官网 deadline 为准）  
> 定位：**empirical study + diagnostic**，不宣称普遍最优，不宣称“首次”。  
> **数值口径**：以 `reports/P1_draft.md` 与 `python scripts/check_paper_numbers.py` 为准。本文件里带日期的历史小节保留了当时的旧数字（74.66 / 92.32 / ±0.29 / CoOp 90.70 / Adapter 92.77），只作过程记录，不要引用。

---

## 当前状态（2027-01-01，投稿口径见 `reports/P1_icme.md`）

- **投稿版（ICME 2027）**：`reports/P1_icme.md`（4 页正文）+ `reports/P1_icme_appendix.md`（2 页附录），由 `scripts/build_icme.py` 编译成 `reports/submission/P1_icme.pdf` 与 `P1_icme_appendix.pdf`。6 页上限含图表与参考文献；US Letter、10pt Times（newtx）、IEEEtran conference 模板；摘要 141 词（要求 100–150）；引用为 IEEE 编号制 [1]–[14]。
- **压缩取舍**：正文保留主结果、分类器选择、两数诊断、域偏移四条主线；消融（插入位置 / rank / alpha / 文本塔 / 交替训练）、15 行腐蚀表、数据效率、参数预算、逐类解剖、提示词敏感性与 limitations 移入附录。
- **源版本与基准**：压缩前全文快照 `reports/archive/P1_draft_full_2026-12-29.md`；`reports/P1_draft.md` 仍是数字关卡的唯一基准（仍是 Author, Year 引用，未同步编号制），两版内容改动需同步到主稿再压缩。
- **数字关卡**：`python scripts/check_paper_numbers.py` 校验主稿 279 项；`python scripts/check_paper_numbers.py --cross-check` 校验 ICME 正文/附录里的每个小数都能溯源到主稿，防手抄漂移。
- **第四数据集（2027-01-01）**：Stanford Cars（196 类，train 8,144 / test 8,041）已接入，zero-shot 85.67、16-shot 线性探针 84.99、NCM 84.35（Δ −1.32），LoRA 微调文本头 90.11 最优。它是边界情形：诊断选中文本家族，但冻结原型输给随机头 1.17，须按 1e-4 微调才反超 1.26，因此规则表述改为「选家族 + 家族内小步微调」。台账见 `experiments/README.md`。
- 已并入：DTD 第三数据集（诊断 + 40 个 val run + 提示词敏感性 + 逐类解剖 + 附录 B 验证曲线）、诊断量 shots 扫描（Figure 4）、模拟审稿与 rebuttal 素材（`reports/review_simulation.md`）、Holm 校正敏感性检查（`experiments/results/paired_tests_holm.md`）、text-tower LoRA 消融（只调文本塔 78.04 / 双塔 81.70，见 ICME 附录 A）。
- 未做：10 seeds；第四个数据集（Stanford Cars 等）；第二个 backbone；Flowers 文本头 η=1e-2。
- 本文件 §7 的 P0/P1 清单保留历史状态，逐项完成情况以 `experiments/README.md` 台账为准。

---

## 0. 一句话故事

16-shot 下，CIFAR-100 线性头（74.77%）低于零样本（75.75%），文本原型头 + 视觉 LoRA 最强（冻结 81.30%，1e-4 微调 82.05%，val 选轮 / 10 轮）；Flowers102 反转，线性头（92.26%）远高于零样本（70.40%），随机头 + 视觉 LoRA 最强（96.61%），文本原型头只有 91.42%（1e-4 微调 93.62%）。视觉 LoRA 是共同成分，分类器必须匹配数据粒度。

> 数字纪律（2026-12-17）：LoRA 的正式数字一律用 **10 epochs + 验证集选轮 + 完整测试集复评** 的版本（`validation_cifar.csv` / `validation_flowers.csv`）；旧的 5 轮数字只作为「epoch 预算敏感性」的对照。Flowers 冻结文本头从 84.63 ± 8.71 修正为 91.42 ± 0.29，原先「崩溃」的说法作废。

---

## 1. 题目备选

**推荐**：

> **When Does the Language Prior Help? A Study of Few-Shot CLIP Adaptation**

备选：

1. Adapt Visual Features, Choose the Classifier: A Study of Few-Shot CLIP
2. Language Prior or Task-Specific Head? Few-Shot CLIP Across Coarse and Fine-Grained Datasets
3. Freeze or Fine-Tune the Classifier? Few-Shot CLIP with Visual LoRA

推荐理由：压力测试发现“语言先验”不是普遍优势，题目应该从“LI-LoRA 方法”改为“何时有用的诊断研究”。

---

## 2. 摘要草稿

**当前版本以 `reports/P1_draft.md` 的 `## Abstract` 为准**（2026-12-22，已含 NCM 诊断）。下面保留 2026-12-17 的旧稿作改写参考，其中 74.66 / 92.32 已是旧数字，不要引用：

> Contrastive vision-language models such as CLIP provide strong zero-shot classifiers, but how to adapt them to few-shot downstream tasks remains unclear. We study this question across coarse and fine-grained datasets and find that the benefit of a language-initialized classifier is highly dataset-dependent. On CIFAR-100, a 16-shot linear probe (74.66%) underperforms zero-shot CLIP (75.75%), and keeping the text classifier frozen while adapting the visual tower with LoRA works best (81.30%). On Flowers102, the relationship reverses: a linear probe reaches 92.32% versus 70.40% zero-shot, and a task-specific head with visual LoRA works best (96.61%), while a frozen text head reaches only 91.42% — below CoOp (92.79%) and CLIP-Adapter (93.79%). The gap is stable across seeds and is not an artifact of under-training. Visual adaptation is the common ingredient, but it only pays off with the right classifier; the optimal choice depends on task granularity. We provide systematic ablations, a parameter-efficiency Pareto analysis, a data-efficiency study, and practical guidance for choosing the classifier. Code and results are available.

---

## 3. 贡献（Introduction 末尾三条）

1. **Cross-dataset observation**：CIFAR-100 上线性头 < 零样本，Flowers102 上线性头 >> 零样本；语言初始化头的收益是数据集相关的，不能当成普遍规律。
2. **Visual adaptation**：视觉 LoRA 在两个数据集上都有效；真正的共同成分是“适配视觉表示”，而不是“冻结文本头”。
3. **Classifier choice**：粗粒度 CIFAR-100 用文本原型头最好（冻结 81.30，1e-4 微调 82.05），细粒度 Flowers102 用随机头最好（96.61）；冻结文本头在 Flowers102 上稳定低 5.19（91.42 ± 0.33），说明分类器要匹配数据粒度。
4. **Diagnostics**：插入位置、rank、alpha、shots、Pareto、data efficiency、**epoch 预算与验证集选轮**；给出“什么时候语言先验有用”的实证边界，以及一个无训练诊断（zero-shot vs 16-shot NCM），实测数据见 §4.7 的 Table 5。

---

## 4. 论文结构

### 4.1 Introduction（5 段）

1. **背景**：CLIP 的零样本分类器由类名文本构成；下游少样本常用线性头或 PEFT。
2. **两个冲突现象**：CIFAR-100 16-shot 线性头 74.77% < zero-shot 75.75%；Flowers102 线性头 92.26% >> zero-shot 70.40%。说明“线性头是否弱于零样本”不是普遍规律。
3. **研究问题**：语言初始化头什么时候有用？分类器和视觉适配应该如何选择？我们固定视觉 LoRA，比较冻结文本头、可训练文本头、随机头，跨粗/细粒度数据集。
4. **方法**：视觉 LoRA；CIFAR 用文本原型头（冻结 81.30%，1e-4 微调 82.05%），Flowers 用随机头（96.61%）；冻结文本头在 Flowers 上稳定落后 5.19 点（91.42%）。
5. **贡献**：cross-dataset observation、visual adaptation、classifier choice、diagnostics。

写作要点：
- 第一段就给出两个方向相反的数，制造张力。
- 不要把“冻结文本头”写成普遍方法；写成“在粗粒度数据上有效、在细粒度上失败”的条件性结论。

### 4.2 Related Work（4 小节）

1. **CLIP and zero-shot transfer**：CLIP 的双塔、对比预训练、zero-shot 分类；prompt engineering。
2. **Prompt learning**：CoOp、CoCoOp、MaPLe；只改文本侧，视觉塔冻结。
3. **Visual adapters**：CLIP-Adapter、Tip-Adapter、TPT；在视觉特征上加适配器/缓存/测试时优化。
4. **Parameter-efficient fine-tuning**：LoRA、Adapter、VPT；LoRA 的低秩更新和初始化。

定位句：
> 本文不提出新的 PEFT 家族，而是在同一协议下系统比较“改文本”和“改视觉”的位置，并指出语言初始化头的收益依赖数据粒度：粗粒度有效，细粒度可能失败。

必须引用：
- CLIP (Radford et al., 2021)
- LoRA (Hu et al., 2022)
- CoOp (Zhou et al., 2022)
- CLIP-Adapter (Gao et al., 2024)
- Tip-Adapter (Zhang et al., 2022)
- CoCoOp (Zhou et al., 2022)
- 可选：MaPLe、VPT、Adapter

### 4.3 Method（3 小节）

#### 3.1 Preliminaries

- 图像编码器 `f`，文本编码器 `g`；图像特征 `x = f(I)`，文本特征 `t_c = g(prompt(c))`。
- 零样本 logits：`ℓ_c = s · normalize(x) · normalize(t_c)`，`s = 100`（CLIP 的 logit scale）。
- 交叉熵训练。

#### 3.2 Visual LoRA with Two Classifier Choices

- 冻结 `f`、`g` 的全部原始参数。
- 在视觉塔每个 Transformer block 的 `out_proj`、`c_fc`、`c_proj` 注入 LoRA：
  `W' = W + (α/r) B A`，`B` 初始化为 0，`A` Kaiming；初始 `ΔW=0`。
- 只训练 36 对 LoRA 矩阵，共 884,736 参数（0.58%）。
- **分类器 A：文本原型头（LI-LoRA）**：100 个类原型 `t_c`；冻结时 81.30，1e-4 微调最好（82.05），1e-2 掉到 77.57。CIFAR-100 最佳。
- **分类器 B：任务特定线性头（随机初始化）**：52,326 参数；Flowers102 最佳（96.61）。
- 损失：`L = CE(s · normalize(f̃(I)) · W_cls^T, y)`；`W_cls` 是文本原型或线性头。
- 关键：视觉 LoRA 是共同成分；分类器是变量，不是固定设计。

#### 3.3 Design choices

- **CIFAR-100（粗粒度）**：文本头微调 1e-4 82.05，冻结文本头 81.30，随机头 79.43；语言先验有效，且小步微调还能再加一点。
- **Flowers102（细粒度）**：随机头 96.61，冻结文本头 91.42；语言先验弱但仍可用（不是崩溃）。
- **MLP 为主**：消融 A（5 seeds）；MLP 81.10，out_proj 79.77，both 81.30。
- **r≥8 收益递减**：r=8 81.30，r=16 81.74（+0.44 但参数翻倍）。
- **alpha 影响被低估**：alpha=8 80.96，16 81.30，32 81.61；a32(r8) 与 r16 只差 0.13。

### 4.4 Experiments（6 小节）

#### 4.1 Setup

- 数据集：CIFAR-100（100 类，50k 训练/10k 测试；16-shot=1,600）；Flowers102（102 类，训练池=train+val 2,040，测试=6,149；16-shot=1,632）。
- Backbone：CLIP ViT-B/32，冻结；图像 224×224。
- 训练：AdamW，lr 1e-4，batch 32，10 epochs；**5 seeds（0–4）**，报告 95% CI（t 分布，df=4，t=2.776）。
- **验证集协议**：LoRA 每类额外留 16 张（CIFAR）或 4 张（Flowers）做 val，与训练集不重叠；按 val Top-1 选 epoch，再用完整测试集复评该轮权重（每个 seed 一次完整测试集评测）。CoOp / CLIP-Adapter 已于 2026-12-18 迁到同一 val 协议（预算也用 val 选），linear probe 无 epoch 概念；所有方法共用同一套 seed 与划分，Limitations 不再需要为此道歉。
- 指标：Top-1/Top-5；可训练参数；训练时间。
- 分类器：冻结文本头、可训练文本头（1e-4/1e-2）、随机线性头。
- 基线：zero-shot、16-shot linear probe、CoOp（16 ctx，20ep）、CLIP-Adapter（bottleneck 4，α=0.2，5/20ep）。
- 所有方法共用同一套 16-shot 采样和测试集。

#### 4.2 Main results

表 1a：CIFAR-100 16-shot

| 方法 | Top-1 | Top-5 | 参数 |
|---|---:|---:|---:|
| zero-shot | 75.75 | 93.78 | 0 |
| linear probe（5 seeds） | 74.77 ± 0.27 | 94.21 | 51,300 |
| CoOp（20ep，val 选轮，5 seeds） | 76.02 ± 0.80 | 94.44 ± 0.35 | 8,192 |
| CLIP-Adapter（20ep，val 选轮，5 seeds） | 78.21 ± 0.27 | 94.97 ± 0.25 | 131,712 |
| LoRA + 冻结文本头（10ep，val 选轮，5 seeds）★ | **81.30 ± 0.13** | **96.60 ± 0.23** | **884,736** |

表 1b：Flowers102 16-shot

| 方法 | Top-1 | Top-5 | 参数 |
|---|---:|---:|---:|
| zero-shot | 70.40 | 85.51 | 0 |
| linear probe（5 seeds） | 92.26 ± 0.11 | 98.13 | 51,300 |
| CoOp（40ep，val 选轮，5 seeds） | 92.79 ± 0.48 | 99.12 ± 0.25 | 8,192 |
| CLIP-Adapter（50ep，val 选轮，5 seeds） | 93.79 ± 0.13 | 99.26 ± 0.09 | 131,712 |
| LoRA + 随机头（10ep，val 选轮，5 seeds）★ | **96.61 ± 0.19** | **99.65 ± 0.08** | **937,062** |
| LoRA + 冻结文本头（10ep，val 选轮，5 seeds）★ | 91.42 ± 0.33 | 98.57 ± 0.07 | 884,736 |
| LoRA + 随机头（5ep，旧） | 95.80 ± 0.43 | 99.40 | 937,062 |
| LoRA + 冻结文本头（5ep，旧，欠拟合） | 84.63 ± 8.71 | 96.19 | 884,736 |

文字要点：
- 两个数据集方向相反：CIFAR 线性头 74.77 < 零样本 75.75；Flowers 线性头 92.26 >> 零样本 70.40。
- 视觉 LoRA 在 CIFAR-100（82.05，文本头 1e-4）和 Flowers102（96.61，随机头）上都最强，但最佳分类器不同。
- 关键反差：Flowers102 上 LoRA + 冻结文本头 91.42 **低于** CoOp 92.79、CLIP-Adapter 93.79、linear probe 92.26——语言先验在细粒度上不只是“收益小”，而是会拖后腿。
- 因此论文的主张不是“LoRA 更好”，而是“视觉适配 + 匹配任务粒度的分类器”才好。
- 全量 linear probe 84.57% 仅作 CIFAR 参考上限，不与 16-shot 方法直接比较。
- 口径说明：★ 是严格协议（val 选轮 + 10ep）；消融表（表 2/3/4a）仍是 5ep 协议，与表 1 的 5ep 行可比。两套协议下方法排序一致（CIFAR 文本头 > 随机头；Flowers 随机头 > 文本头），但论文最终版应把消融也迁到 val 协议（P0 待办）。

#### 4.3 Ablation: where to adapt

表 2（5 seeds，val 选轮）：

| 变体 | 参数 | Top-1 | 相对 both |
|---|---:|---:|---:|
| out_proj only | 147,456 | 79.77 ± 0.68 | −1.53 |
| MLP only | 737,280 | 81.10 ± 0.09 | −0.21（p=0.028） |
| both | 884,736 | **81.30 ± 0.13** | — |

结论：MLP 是主贡献（MLP-only 只低 0.21）；out_proj 额外 +0.20，稳定但很小。

#### 4.4 Ablation: rank and alpha

表 3a（alpha=2r）：

| r | alpha | 参数 | Top-1 |
|---:|---:|---:|---:|
| 2 | 4 | 221,184 | 80.53 ± 0.45 |
| 4 | 8 | 442,368 | 80.84 ± 0.22 |
| 8 | 16 | 884,736 | 81.30 ± 0.13 |
| 16 | 32 | 1,769,472 | **81.74 ± 0.22** |

表 3b（r=8，只变 alpha）：

| alpha | alpha/r | Top-1 |
|---:|---:|---:|
| 8 | 1 | 80.96 ± 0.25 |
| 16 | 2 | 81.30 ± 0.13 |
| 32 | 4 | **81.61 ± 0.18** |

结论：
- r=16 比 r=8 显著高 0.44（p=0.0013），参数翻倍；r=8 仍是性价比拐点，表述用“收益递减”而不是“饱和”。
- alpha 16→32 还有 +0.30（p=0.0002）；a32(r8) 与 r16(a32) 只差 0.13（p=0.054），说明 r16 的优势主要来自更新幅度，而非秩本身。这一条要写进 Method 的讨论。

#### 4.5 Ablation: head initialization and freezing

表 4a：CIFAR-100（5 seeds，10ep，val 选轮）

| 头 | 可训练 | Top-1 | 与冻结文本头比 |
|---|---|---:|---:|
| 文本头冻结 | 0 | 81.30 ± 0.13 | — |
| 文本头微调 1e-4 | 51,300 | **82.05 ± 0.24** | +0.75（p=0.0017） |
| 文本头微调 1e-2 | 51,300 | 77.57 ± 0.66 | −3.73（p=0.0004） |
| 随机头 | 51,300 | 79.43 ± 0.23 | −1.87（p=0.0002） |

表 4b：Flowers102（5 seeds，10ep，val 选轮）

| 头 | 可训练 | Top-1 | 与随机头比 |
|---|---|---:|---:|
| 随机头 | 51,300 | **96.61 ± 0.19** | — |
| 文本头可训练 1e-4 | 51,300 | 93.62 ± 0.17 | −2.99（p<0.001） |
| 文本头冻结 | 0 | 91.42 ± 0.33 | −5.19（p<0.001） |

结论：
- CIFAR-100：语言初始化相对随机头 +1.87；文本头小幅微调（1e-4）再 +0.75，且 5 个 seed 全部提升，**不是噪声**；1e-2 反而 −3.73，学习率是关键变量。
- Flowers102：随机头比冻结文本头高 **+5.19**；文本头可训练只回到 93.62（+2.20），仍比随机头低 2.99，且与 CLIP-Adapter（93.79）差 0.17（p=0.082，打平）。
- 文本头在 Flowers 上不是“崩溃”，而是**稳定落后**：`epoch_curves.png` 上两条 val 曲线平行上升，差距全程存在，说明问题在文本原型本身，不在训练不稳定。
- 精确表述：细粒度任务上“放开文本头”只是追平视觉适配器基线，真正的瓶颈是文本原型容量/可分性；分类器必须匹配数据粒度。

#### 4.5.1 Epoch budget and validation-split selection（2026-12-17 新增）

动机：5 epochs 是拍的，而且旧结果用测试集挑最佳轮。现在每类留 val，按 val 选 epoch，用完整测试集复评。

| 数据集 / 方法 | 5ep（测试集挑轮） | 10ep（val 挑轮） | 选中 epoch |
|---|---:|---:|---|
| CIFAR-100 + 冻结文本头 | 81.42 ± 0.23 | 81.30 ± 0.13 | 5 个 seed 都选第 10 轮 |
| Flowers102 + 随机头 | 95.80 ± 0.43 | **96.61 ± 0.25** | 10/10/10 |
| Flowers102 + 冻结文本头 | 84.63 ± 8.71 | **91.42 ± 0.29** | 10/10/10 |

基线也用同一套协议（预算按 val 选，不看测试集）：

| 方法 | 固定预算（旧） | val 协议 | 选中 |
|---|---:|---:|---|
| CIFAR-100 CoOp | 76.39 ± 0.66（20ep，3 seeds） | 76.02 ± 0.80（5 seeds） | 20ep |
| CIFAR-100 CLIP-Adapter | 78.51 ± 0.07（5ep，3 seeds） | 78.21 ± 0.27（5 seeds） | 20ep |
| Flowers102 CoOp | 90.70 ± 0.85（20ep，3 seeds） | **92.79 ± 0.48**（5 seeds） | 40ep |
| Flowers102 CLIP-Adapter | 92.77 ± 0.26（20ep，3 seeds） | **93.79 ± 0.13**（5 seeds） | 50ep |

结论：
1. CIFAR-100 对 epoch 不敏感（val 五个 seed 都选到最后一轮，10 轮内无过拟合），5 轮结论成立。
2. Flowers102 两个头在 5 轮时都欠拟合：随机头 +0.87，文本头 +6.91 且方差从 ±8.71 降到 ±0.29。
3. **必须改的两处叙述**：(a) 删掉“文本头崩溃 / 方差极大”；(b) 论文里 Flowers 的 LoRA 数字统一换成 10 轮版本。
4. 剩下的口径问题：CoOp / CLIP-Adapter / linear probe 没有 val 协议，仍是按测试集挑 epoch；论文要么补跑，要么在 Limitations 明说。

图 4：[epoch_curves.png](../figures/epoch_curves.png)（val 曲线 + val 选轮处的完整测试集点）。

#### 4.5.2 Significance of the main gaps（2026-12-19 新增）

同 seed 配对比较（n=5）：配对 t（df=4）+ 按 seed 重采样 20,000 次的 bootstrap 95% CI。

| 对比（A − B） | 差值 | bootstrap 95% CI | p(t) |
|---|---:|---|---:|
| CIFAR LoRA − CLIP-Adapter | +3.09 | [+2.94, +3.24] | <0.001 |
| CIFAR LoRA − CoOp | +5.28 | [+4.68, +5.92] | 0.0001 |
| CIFAR LoRA − linear probe | +6.53 | [+6.34, +6.81] | <0.001 |
| Flowers LoRA 随机头 − CLIP-Adapter | +2.82 | [+2.69, +2.94] | <0.001 |
| Flowers LoRA 随机头 − CoOp | +3.82 | [+3.48, +4.09] | <0.001 |
| Flowers LoRA 随机头 − 文本头 | +5.19 | [+4.88, +5.50] | <0.001 |
| Flowers 文本头 − CLIP-Adapter | −2.37 | [−2.61, −2.14] | 0.0001 |
| Flowers CoOp − linear probe | +0.54 | [−0.18, +0.91] | 0.0669（不显著） |
| CIFAR LoRA r16 − r8 | +0.44 | [+0.34, +0.53] | 0.0013 |
| CIFAR MLP-only − both | −0.21 | [−0.31, −0.09] | 0.0282 |
| CIFAR LoRA r8 α32 − r8 α16 | +0.30 | [+0.26, +0.35] | 0.0002 |

报告规范（必须写进 Method / Limitations）：
- n=5 时非参数检验（Wilcoxon / 符号翻转）的 p 下限为 0.0625，因此主证据用配对 t + bootstrap CI；若要非参数显著需 10 seeds。
- 所有百分比为 5 seeds 均值，CI 见 `experiments/results/paired_tests.md` 与 `ci_summary.md`。

#### 4.6 Data efficiency and Pareto

- 图 2：CIFAR-100 shots 1/2/4/8/16 → 76.91/77.83/78.60/79.75/81.30（val 协议，5 seeds，误差 ±0.36～±0.57）；zero-shot 75.75 虚线；1-shot 已比 zero-shot 高 1.16。
- 图 3：CIFAR-100 参数–精度 Pareto（5 seeds，val 选轮）；CoOp 8K/76.02，CLIP-Adapter 132K/78.21，LoRA r2 221K/80.53，r4 442K/80.84，r8 885K/81.30，r16 1.77M/81.74。
- 文字：1-shot 就有 +1.41；LoRA 在前沿上；linear probe 被 zero-shot 支配。
- Flowers102 的 Pareto 待补；至少画出 zero-shot、linear、CoOp、CLIP-Adapter、LoRA 随机头、LoRA 文本头。

#### 4.7 Cross-dataset: when does the language prior help?

已知结果：

| 方法 | CIFAR-100 | Flowers102 |
|---|---:|---:|
| zero-shot | 75.75 | 70.40 |
| linear probe | 74.77 | 92.26 |
| CoOp | 76.02 | 92.79 |
| CLIP-Adapter（best） | 78.21 | 93.79 |
| LoRA + 随机头 | 79.43（10ep，val） | **96.61**（10ep，val） |
| LoRA + 冻结文本头 | 81.30（10ep，val） | 91.42（10ep，val） |
| LoRA + 文本头可训练 1e-4 | **82.05**（10ep，val） | 93.62（10ep，val） |
| LoRA + 文本头可训练 1e-2 | 77.57（10ep，val） | — |

可检验假设（2026-12-22 已测前两条，第 1 条被推翻）：

| 诊断量 | CIFAR-100 | Flowers102 | 说明 |
|---|---:|---:|---|
| 文本最近邻相似度 | 0.840 | 0.770 | 细粒度类名**并不更挤**，原假设 1 被推翻 |
| 图像类均值最近邻相似度 | 0.881 | 0.900 | 两侧都高，不区分数据集 |
| zero-shot（文本原型） | 75.75 | 70.40 | 语言先验 |
| NCM（16 张图的类均值） | 75.18 ± 0.34 | **93.63 ± 0.11** | 数据驱动的分类器 |
| 差值 | −0.57 | **+23.23** | 这才是真正区分两个数据集的量 |

1. ~~**文本原型可分性**~~：实测否证（见上表第一行）。细粒度类名整体上并不比粗粒度更接近。
2. **类名与图像结构的匹配度**（新表述）：CIFAR 上 16 张图建不出比类名更好的分类器（NCM 75.18 ≈ zero-shot 75.75），语言先验是「够用的免费先验」；Flowers 上同样的 16 张图就能到 93.63，类名反而丢掉了特征里已有的信息。
3. **分类器容量**：随机头 51,300 参数可以适配细粒度特征；冻结文本头没有这个自由度。这条与上一条在本实验里无法分离，如实说明。
4. **训练稳定性**：~~冻结文本头在 Flowers 上方差大~~（已被验证集实验否定：10 轮后方差只有 ±0.33，差距是系统性的而非不稳定）。

诊断结论：
- 10 个 epoch 预算下，文本头在 Flowers 上仍然低 5.19（91.42 vs 96.61），并且 val 曲线的差距从第 2 轮就存在、之后保持平行；
- 因此“语言先验在细粒度上不够强”成立，但机制更像“文本原型本身不可分”，而不是“优化不稳定”。

#### 4.7.1 Per-class anatomy（2026-12-22 新增，已写进正文）

- 逐类拆 $\Delta = \text{NCM} - \text{zero-shot}$（类等权平均，5 seeds）：ρ 与类名最近邻相似度 = 0.036（CIFAR，p=0.72）/ 0.067（Flowers，p=0.50），即**与名字有多像无关**。
- Flowers：最像的 11 类 +49.53，其余 91 类仍 +22.38 → 失效是普遍的；CIFAR 同口径 +1.27 / −0.80。
- 图：Fig. 4 = `reports/figures/error_anatomy.png`，双面板散点，正文有正式图注。
- 措辞红线：写「类名与图像结构整体不匹配」，不要写「部分类名撞车」。

### 4.8 Discussion / Limitations

- 两个数据集（CIFAR-100 粗粒度、Flowers102 细粒度）；还需要 DTD/Stanford Cars 扩展。
- 单 backbone（ViT-B/32）；更大 backbone 未验证。
- LoRA 与两个基线都已用 val 选轮；linear probe 是闭式/固定配置，无 epoch 调参。
- 5 seeds 已完成，95% CI 见 experiments/results/ci_summary.md；配对 t + bootstrap 检验见 paired_tests.md（核心差距均显著）。
- 非参数检验在 n=5 时 p 下限 0.0625，论文需说明统计口径；要非参数显著需补到 10 seeds。
- 基线预算只扫了 2–3 个值（CoOp 20/40/50，CLIP-Adapter 20/30/50），lr / ctx 数 / bottleneck 未做网格搜索。
- CoOp 对预算敏感（CIFAR 20→50 轮掉 0.67）；论文里要报告预算选择规则，避免只挑最好看的数字。
- 未做全量微调、未做检索任务；这些是后续工作。
- 不宣称普遍最优；定位是“跨数据诊断 + 实用建议”。

### 4.9 Conclusion

- 低样本 CLIP 没有“万能分类器”：粗粒度 CIFAR-100 适合文本原型头（小步微调更佳），细粒度 Flowers102 适合随机头。
- 视觉 LoRA 是共同成分：两个数据集上都优于 zero-shot、linear probe、CoOp、CLIP-Adapter。
- 语言先验的收益依赖数据粒度；论文给出实证边界和可检验假设。

---

## 5. 图表计划

| 编号 | 内容 | 来源 |
|---|---|---|
| Fig. 1 | 方法图：冻结 CLIP + 视觉 LoRA + 两种分类器（A 冻结文本头 / B 随机头） | 需要画 |
| Fig. 2 | Data efficiency：shots vs Top-1 | `reports/figures/data_efficiency.png` |
| Fig. 3 | Pareto：CIFAR-100 + Flowers102 双面板 | `reports/figures/pareto_cross_dataset.png` |
| Fig. 4 | 逐类误差解剖：Δ(NCM − zero-shot) vs 类名最近邻相似度（两面板） | `reports/figures/error_anatomy.png` |
| Fig. 5（可选） | Epoch 曲线：val 选轮 + 完整测试集点 | `reports/figures/epoch_curves.png` |
| Table 1a/1b | CIFAR-100 / Flowers102 主结果 | 本文 §4.2 |
| Table 2 | 插入位置 | 本文 §4.3 |
| Table 3 | rank/alpha | 本文 §4.4 |
| Table 4a/4b | 头初始化/冻结（两个数据集） | 本文 §4.5 |
| Table 5 | 跨数据汇总 | 本文 §4.7 |
| Table 6 | epoch 预算 / val 选轮 | 本文 §4.5.1 |
| Appendix | 每 seed 结果、超参、prompt 模板 | CSV |

Fig. 1 建议画法：
- 左：图片 → 冻结 ViT（36 个 LoRA 旁路）→ 图像向量；
- 右上：类名 prompt → 冻结文本塔 → 文本原型（分类器 A）；
- 右下：随机线性头（分类器 B）；
- 中间：两条分支分别算 logits；
- 用锁图标标冻结，用火焰图标标 LoRA/线性头可训练。

---

## 6. 现有结果总表

### CIFAR-100 16-shot

| 方法 | Top-1 | Top-5 | 参数 |
|---|---:|---:|---:|
| zero-shot | 75.75 | 93.78 | 0 |
| linear probe 16-shot（5 seeds） | 74.77 ± 0.27 | 94.21 ± 0.18 | 51,300 |
| LoRA + 随机头（10ep，val 选轮） | 79.43 ± 0.23 | 95.79 ± 0.17 | 936,036 |
| LoRA + 文本头冻结（10ep，val 选轮） | 81.30 ± 0.13 | 96.60 ± 0.23 | 884,736 |
| LoRA + 文本头微调 1e-4（10ep，val 选轮）★ | **82.05 ± 0.24** | **96.83 ± 0.26** | 937,062 |
| LoRA + 文本头微调 1e-2（10ep，val 选轮） | 77.57 ± 0.66 | 94.34 ± 0.33 | 937,062 |
| CoOp（20ep，val 选轮，5 seeds） | 76.02 ± 0.80 | 94.44 ± 0.35 | 8,192 |
| CLIP-Adapter（20ep，val 选轮，5 seeds） | 78.21 ± 0.27 | 94.97 ± 0.25 | 131,712 |

### Flowers102 16-shot

| 方法 | Top-1 | Top-5 | 参数 |
|---|---:|---:|---:|
| zero-shot | 70.40 | 85.51 | 0 |
| linear probe 16-shot（5 seeds） | 92.26 ± 0.11 | 98.13 | 51,300 |
| CoOp（40ep，val 选轮，5 seeds） | 92.79 ± 0.48 | 99.12 ± 0.25 | 8,192 |
| CLIP-Adapter（50ep，val 选轮，5 seeds） | 93.79 ± 0.13 | 99.26 ± 0.09 | 131,712 |
| LoRA + 随机头（10ep，val 选轮，5 seeds）★ | **96.61 ± 0.19** | **99.65 ± 0.08** | **937,062** |
| LoRA + 文本头冻结（10ep，val 选轮）★ | 91.42 ± 0.29 | 98.58 ± 0.09 | 884,736 |
| LoRA + 文本头可训练 1e-4（10ep，val 选轮） | 93.62 ± 0.17 | 99.17 | 937,062 |

补充：
- ★ = 2026-12-17 validation split 协议（10 epochs + val 选轮 + 完整测试集复评），正文优先用这组。
- CIFAR 全量 linear probe：84.57 / 97.58（参考上限）。
- CIFAR 1/2/4/8/16-shot：76.91/77.83/78.60/79.75/81.30（val 协议，5 seeds）。
- CIFAR 随机头 30ep：49.84（旧结果，说明过拟合；正文用 10ep 的 79.43 做公平对比）。
- Flowers 5ep 旧值（作 epoch 预算对比用）：随机头 95.80 ± 0.43、文本头冻结 84.63 ± 8.71。

---

## 7. 还需要补的实验（优先级）

### P0：不做会被审稿人问

1. **Flowers102 跨数据（已完成）**：zero-shot 70.40、linear 92.26、CoOp 92.79、CLIP-Adapter 93.79、LoRA 随机头 96.61（10ep，val）、LoRA 文本头冻结 91.42（10ep，val）。
   - 结果：CIFAR 的“线性头低于零样本”在 Flowers 反转；冻结文本头稳定低 5.19；随机头最好。
2. **文本头可训练（两个数据集都已完成，2026-12-21）**：CIFAR 1e-4 82.05 ± 0.24（比冻结 +0.75，p=0.0017）、1e-2 77.57 ± 0.66；Flowers 1e-4 93.62 ± 0.17（比冻结 +2.20，仍比随机头低 2.99，与 Adapter 93.79 打平）。
3. **Validation split 与 epoch 曲线（已完成，2026-12-17）**：每类额外留 val，按 val 选 epoch，完整测试集复评；CIFAR 81.30 ± 0.13、Flowers 随机头 96.61 ± 0.19、Flowers 文本头 91.42 ± 0.33；图见 `epoch_curves.png`。
   - 结论：5 epochs 对 CIFAR 足够，对 Flowers 欠拟合；文本头的“方差极大/崩溃”作废。
3b. **CoOp / CLIP-Adapter 补 val 协议（已完成 2026-12-18）**：两脚本已支持 `--val-shots`/`--eval-every`/`--val-out`/`--curve-out`；预算按 val 选：CIFAR CoOp 76.02（20ep）、Adapter 78.21（20ep）；Flowers CoOp 92.79（40ep）、Adapter 93.79（50ep）。
3c. **Data efficiency 迁到 val 协议（已完成 2026-12-22）**：`scripts/run_shots_val.py` 对 shots∈{1,2,4,8,16} × 5 seeds 跑 10ep + val 选轮，输出 `shots_val.csv` / `validation_shots.csv` / `curve_shots_val.csv`；Fig. 2 与 §4.6 已同步，16-shot 复现主表 81.30 ± 0.13，25 个 run 全部选到第 10 轮。

### P1：增强可信度

4. **5 seeds（已完成 2026-12-19）** 主结果和头配置都已 5 seeds，报告 95% CI 与配对 t/bootstrap 检验。
5. **DTD 或 Stanford Cars 第二个细粒度数据**（时间允许）。
6. **Prompt ensemble** 对 zero-shot 基线的影响：当前只用 `a photo of a {class}.`；CLIP 论文用 80 模板集成。若 ensemble 提高 zero-shot，主结果差距会缩小，需要如实报告。
7. **Text tower LoRA** 消融：只适配文本塔 vs 只适配视觉塔 vs 两者。
8. **文本原型可分性诊断（已完成 2026-12-22，结果推翻原假设）**：`scripts/text_separability.py` + `scripts/prototype_alignment.py`。CIFAR 文本最近邻相似度 0.840、Flowers 0.770，**细粒度类名并不更挤**；真正区分两个数据集的是「16 张图的类均值能否打败类名」——CIFAR NCM 75.18 vs zero-shot 75.75（打平），Flowers NCM 93.63 vs zero-shot 70.40（+23.23）。§4.7 已按此重写。

### P2：锦上添花

9. 更大 backbone（ViT-B/16、ViT-L/14）；8GB 显存可能不够，需云 GPU。
10. 检索任务（P2 项目）或 domain shift（CIFAR-100-C）。
11. 统计检验、置信区间、每类误差分析。

---

## 8. 审稿人 FAQ（提前准备）

1. **“这不就是 CLIP-Adapter + LoRA 吗？”**
   - 区别：CLIP-Adapter 用瓶颈适配器并常与 zero-shot logits 集成；我们用 LoRA 直接改 Transformer 线性层，且系统比较插入位置/rank/头初始化；MLP 是主贡献、r=8 是拐点，这些是新的实证结论。
   - 不宣称“新架构”；定位是“系统实证 + 强基线”。

2. **“只有 CIFAR-100？”**
   - 已补 Flowers102（102 类，细粒度）；两个数据集方向相反，正好支撑“数据集相关”的结论；如果时间允许再补 DTD。

3. **“为什么是 5 epochs？是不是在测试集上调的？”**
   - 已改：LoRA 用 val 选轮 + 10 epochs（每类 16/4 张 val，和训练不重叠），完整测试集只评一次。
   - CIFAR 五个 seed 都选到最后一轮，81.30 ± 0.13，与 5 轮的 81.42 在噪声内；Flowers 两项在 5 轮时欠拟合（随机头 +0.87，文本头 +6.91）。

4. **“涨点来自 LoRA 还是文本头？”**
   - CIFAR-100：随机头 79.43 vs 冻结文本头 81.30 vs 文本头 1e-4 82.05（10ep val，5 seeds）；语言初始化 + 小步微调都有贡献。
   - Flowers102：随机头 96.61 vs 冻结文本头 91.42 vs 文本头 1e-4 93.62，随机头仍高 +2.99；分类器选择是数据集相关的，不能固定为“冻结文本头”。

5. **“CoOp/CLIP-Adapter 调好了吗？”**
   - 已补 val 协议：CoOp 预算扫描 20/40/50 轮、CLIP-Adapter 20/30/50 轮，预算由 val 选。
   - CIFAR-100：CoOp 76.02 ± 0.80（20ep，95% CI ±0.99）、CLIP-Adapter 78.21 ± 0.27（±0.33）。
   - Flowers102：CoOp 92.79 ± 0.64（40ep）、CLIP-Adapter 93.79 ± 0.04（50ep）；两者都被 20 轮低估。
   - 仍然不是网格搜索（没扫 lr / ctx 数 / bottleneck），正式版补。

6. **“5 seeds 够吗？”**
   - 已补到 5 seeds：CIFAR LoRA 81.30 ± 0.13（95% CI ±0.16）、Flowers 随机头 96.61 ± 0.19（±0.24）、文本头 91.42 ± 0.33（±0.41）；CI 很窄，结论不依赖挑 seed。

7. **“Prompt 选择是否公平？”**
   - 所有方法共用同一 prompt；补充 prompt ensemble 的鲁棒性实验。

8. **“和全量微调比呢？”**
   - 全量微调不在同一参数预算；全量 linear probe 84.57 仅作参考上限。

9. **“你的方法在 Flowers102 上失败，怎么解释？”**
   - 失败的是“文本头”这一配置，不是视觉 LoRA：随机头 + 视觉 LoRA 是 Flowers102 最好的（96.61）。
   - 文本头冻结 91.42（10ep val），仍低 5.19；差距从第 2 轮就存在并保持平行，说明文本原型本身对细粒度花种不够强，而不是训练不稳定。
   - 这说明语言先验的收益依赖数据粒度：粗粒度 CIFAR-100 有效，细粒度 Flowers102 有限。
   - 我们把它作为负结果报告，并用无训练诊断解释：CIFAR 上 16 张图的 NCM（75.18）打平类名（75.75），Flowers 上同样 16 张图能到 93.63（类名只有 70.40）。
   - 论文的贡献不是“一个通用方法”，而是“跨数据的条件性结论 + 实用选择规则”。

10. **“是不是只是调参/seed 运气？”**
   - 已经跑到 5 seeds：CIFAR 81.30 ± 0.13（95% CI ±0.16）；Flowers 随机头 96.61 ± 0.19、文本头 91.42 ± 0.33（±0.41）；CI 很窄，不靠挑 seed。
   - 早先文本头 ±8.71 的大方差是 5 轮欠拟合造成的，已用 val 协议修正，不能拿旧数字当结论。
   - 剩余：非参数检验受 n=5 限制（p 下限 0.0625），主证据用配对 t + bootstrap CI；要非参数显著需补到 10 seeds。

---

## 9. 写作分工与顺序

**你负责**：
- Method 和 Experiments 初稿；所有数字从 CSV 取，不凭记忆。
- 每张图表自己跑一遍、能解释每个数。
- 参考文献先用 Zotero 管好，不编造引用。

**我负责**：
- 提纲、Related Work 骨架、Introduction/Discussion 改写。
- 审稿式挑刺：每个 claim 是否有实验支撑；每个数字是否可追溯。
- LaTeX 模板、图表排版、 rebuttal 素材。

**写作顺序**：
1. 先写 Method（最容易，图 1 + 公式）。
2. 再写 Experiments（表 1–4 + 图 2–3）。
3. 然后写 Introduction（最后写，因为要呼应结果）。
4. Related Work 和 Abstract 最后收尾。

---

## 10. 风险与边界

- **新颖性有限**：这是一篇实证/诊断论文，不是新架构；投 ICIC/PRCV/Workshop，不冲顶会。
- **跨数据反转**：Flowers102 上线性头 92.32 > 零样本 70.40，冻结文本头稳定落后 5.19；论文必须如实报告，不能写成“LI-LoRA 普遍最优”。
- **故事复杂度**：两个数据集方向相反，Introduction 必须用“数据集相关”的主线串起来，否则容易散。
- **Test-time 调参风险**：已用 val 选轮 + 10 epochs 处理 LoRA；CoOp/CLIP-Adapter 仍需补。
- **基线公平性**：CoOp/CLIP-Adapter 的实现细节要写清楚；Flowers102 上 CLIP-Adapter 20ep 是强基线，不能只报 5ep。
- **不要 overclaim**：不写“首次”“SOTA”“全面优于”；写“在同等 16-shot 协议下、跨两个数据集的条件性结论”。
- **负结果要保留**：冻结文本头在 Flowers102 上稳定低 5.19（91.42 vs 96.61），是论文最有信息量的发现之一，不要藏；但也不能再用“崩溃/方差巨大”的旧数字。

---

## 11. 下一步

1. 等文本头可训练 1e-4 的 Flowers 结果，判断失败原因是“冻结”还是“文本原型质量”。
2. 画双数据集 Pareto / 跨数据柱状图。
3. 补 validation split 或 epoch 曲线。
4. 补 5 seeds（至少 CIFAR 主结果 + Flowers 随机头/文本头）。
5. 更新摘要、Introduction、FAQ，再写 Method。
