# 模拟审稿与 rebuttal 素材（2026-12-22）

> 目的：在投稿前以审稿人视角挑刺，每条意见标明「严重度 / 现有哪些证据能答 / 仍需补什么」。
> 数字均取自 `experiments/results/*.csv`（`ci_summary.md`、`paired_tests.md`、`diagnostic_shots.csv`、`prompt_sensitivity.csv`、`error_anatomy_summary.csv`），
> 并已由 `scripts/check_paper_numbers.py` 覆盖（若日后修改草稿，先跑该脚本）。
> 当前草稿：`reports/P1_draft.md`（三数据集版，Figure 4 = diagnostic shots，Figure 5 = per-class anatomy）。

## 0. 一句话总结

审稿人最可能给出的两个 **Major** 是：
1) 「你的规则只在 3 个数据集 × 1 个 backbone 上验证，凭什么说是预测器？」；
2) 「非参数检验 n=5 达不到显著，且多重比较未校正，小差距（<1 分）的显著性存疑」。
前者靠**诊断量的样本量敏感性（4 张/类即稳定）与机制解剖**部分缓解，最终仍需第四个数据集或第二个 backbone；
后者应在正文明确「主证据是配对 t + bootstrap，Wilcoxon 仅作参考」，并对多对比做 Bonferroni/Holm 的敏感性说明。
**新颖性**（「就是 LoRA + 换头」）大概率是评分短板，但论文定位为实证 + 诊断，rebuttal 应正面承认组件不新、强调发现可检验。

---

## 1. Reviewer 1（实证与统计）

| # | 意见 | 严重度 | 现成证据 / 回答 | 状态 |
|---|---|---|---|---|
| 1.1 | **5 seeds 无法做非参数检验**，Wilcoxon 精确检验 p 下限 0.0625，核心差距却只报配对 t。 | Major | 正文 §4.1、§4.8 已声明口径：主证据用同 seed 配对 t + bootstrap 20,000 次 95% CI，Wilcoxon 仅参考。关键差距的 bootstrap CI 均不含 0：随机头−冻结文本头 Flowers +5.19 [+4.88, +5.50]、DTD +2.52 [+1.36, +4.00]、随机头−CLIP-Adapter Flowers +2.82 [+2.69, +2.94]、CIFAR 文本头冻结−Adapter +3.09 [+2.94, +3.23]。 | 可答；若审稿人坚持，补 10 seeds（尚未做） |
| 1.2 | **多重比较未校正**：`paired_tests.md` 有 100+ 对比较，按 α=0.05 预期约 5 个假阳性；一些 p≈0.02–0.05 的小差距（如 DTD 随机头−文本头 1e-2 +2.25, p=0.0249；CIFAR CoOp−linear +1.25, p=0.0473）可能不稳。 | Major | 已算 Holm 校正（`scripts/multiple_comparison.py` → `paired_tests_holm.md`，按数据集分组，每族 91 / 15 / 36 对）：CIFAR 83 对原始显著 → 51 对仍显著；Flowers 13 → 12；DTD 27 → 14。**核心结论的稳健性**：CIFAR 文本头冻结 vs 随机头 +1.87（p_holm=0.012）、vs Adapter / CoOp / linear（p_holm<0.001）都保留；Flowers 随机头 vs 冻结 +5.19、vs 1e-4 +2.99、vs Adapter +2.82 都保留。**不稳健的**：CIFAR 文本头 1e-4 vs 冻结 +0.75（p_holm=0.063）、DTD 随机头 vs 冻结 +2.52（p_holm=0.30）、DTD 1e-4 vs 冻结 +1.73（未进表）。但 Holm 把由同一组 5 个 seed 派生的 100+ 对比较当作独立检验，**过度保守**；更合理的口径是每个数据集的**预设定主对比**（随机头 vs 冻结文本头）不做族校正，DTD 的 2.5 分差距只作为方向性证据，而不是载荷性证据（载荷性是三数据集同向 + 逐类解剖 + shots 曲线）。 | 在 §4.1/Limitations 加一句口径；主结论不依赖 p 在 0.01–0.05 的单项；DTD 结论语气已足够保守 |
| 1.3 | **epoch 预算选择不充分**：LoRA 只扫到 10ep、CoOp 20/40、Adapter 20/50，且「选到最后一轮」是否意味着欠拟合？ | Minor | 全部 40 个 DTD run、CIFAR 25 个 data-efficiency run 都选到最后一个 epoch，说明预算上限而非早停；旧 5 轮 Flowers 的「崩溃」已作废并在草稿中说明。 | 可答；讨论中注明 coarse budget |
| 1.4 | **prompt 只有一条**：`a photo of a {class}.`，CLIP 原文用 80 模板集成，zero-shot 可能被低估，从而夸大诊断量与头选择差距。 | Major→已部分回应 | `prompt_sensitivity.csv`：generic 7 模板集成 CIFAR +0.36（76.11）、Flowers +0.55（70.95）、DTD +1.92（52.77）；最优专用模板 Flowers +1.45（71.85）、DTD +4.95（55.80）。**诊断量符号在各自最优模板下不变**：CIFAR −0.93、Flowers +21.78、DTD +12.73。 | 可答；注意 DTD 对模板最敏感，正文已注明 |
| 1.5 | **val 选轮是否泄漏测试集**：预算（20/40、20/50）也看 val，但 val 与 test 不同分布吗？ | Minor | §4.1：val 与 train 不重叠，test 只在最后评一次；预算按 val 选（例如 DTD Adapter 50ep val 72.36 > 20ep 71.92；CoOp 40ep val 69.47 > 20ep 69.20）。 | 可答 |
| 1.6 | **16-shot 的线性探针/LogReg 正则没调**；NCM 作为诊断过于简单，用它代表「16-shot 可学到的分类器」是否太弱？ | Medium | 16-shot linear probe 与 NCM 在三数据集上差 ≤1.4 分（CIFAR 74.77 vs 75.18；Flowers 92.26 vs 93.63；DTD 69.50 vs 68.53，Table 5 与 §5.1 已写明「两种 16-shot 分类器在我们的实验中一致到 1.4 分以内」）。另外 Figure 4 右图把诊断量的 shots 曲线对逻辑回归线性探针也重算了一遍：每个 shots × 数据集的符号都与 NCM 相同，4 shots/类起同样 5/5 seed 同号（`diagnostic_shots.csv` 的 `lp_delta` 列）。 | 可答；可在附录补 linear probe 的 C 扫描（未做） |
| 1.7 | **CIFAR-100 的 16-shot linear probe 低于 zero-shot 可能是因为 loReg 弱，而不是数据不够** | Medium | 同上：full-data probe 84.57 说明特征可分；16-shot NCM 75.18 也低于 75.75；两个独立分类器同向说明是「16 张/类不足以从零学规则」。 | 可答 |

## 2. Reviewer 2（方法与新颖性）

| # | 意见 | 严重度 | 现成证据 / 回答 | 状态 |
|---|---|---|---|---|
| 2.1 | **「视觉 LoRA + 换分类头」组件都不新**（LoRA、CLIP-Adapter、CoOp 均已发表），贡献是什么？ | Major（评分） | 定位是实证研究 + 诊断：系统比较三数据集、四种头、val 协议、5 seeds；给出两个无须训练的数字（zero-shot、16-shot NCM）预测头选择；并报告负结果（LoRA 在 DTD 不优于 Adapter；1e-2 学习率崩溃是 CIFAR 特有；LoRA 非普遍成分）。§2.5 Positioning 已写。 | 写作层面正面回应；不宣称新架构 |
| 2.2 | **诊断规则是否只是事后叙事**？三个点总能画一条「分界线」，用它选 head 是循环论证。 | Major | 三点上符号一致（CIFAR −0.57，Flowers +23.23，DTD +17.68）；随 shots 增加，Δ 单调上升，且从 4 shots/类起 5/5 seed 符号与 16-shot 一致（`diagnostic_shots.csv`）；同一网格上逻辑回归线性探针给出完全相同的符号模式。**仍是相关性证据**，需要第四数据集（未做，如 Stanford Cars / CIFAR-100-C）或 domain-shift 验证。 | 部分可答；诚实写进 Limitations |
| 2.3 | **机制未分离**：文本头好，是因为「语言先验初始化」本身，还是因为「分类器参数少（0 个）而不易过拟合」？ | Medium | §4.7 第 4 点已承认两个机制未分离（容量 vs 适配交互）；DTD 文本头 1e-4（文本头只有 24,111 个参数，也可塑）与随机头打平（+0.80，p=0.26）被用作「一旦允许文本头移动，语言分类器本身不比随机头差」的提示。 | 已写 Limitations；补实验：冻结随机头 + LoRA（CIFAR 有 79.43，Flowers 96.61 已说明随机头更好，但没做「冻结随机头」） |
| 2.4 | **学习率 1e-2 在 CIFAR 上「崩」，为什么 DTD 不崩？** 结论是否只是 lr 规则未调好？ | Medium | CIFAR 文本头 1e-4 82.05、1e-2 77.57（比冻结 81.30 低 3.73）；DTD 1e-2 71.34 vs 冻结 71.06（+0.28，n.s.），没崩。Flowers 未跑 1e-2（只跑了 1e-4 93.62）。草稿 §4.5 已把「1e-2 崩溃」限定为 CIFAR 特有，DTD 作为反例。 | 已改措辞；审稿人可能要求 Flowers 补 1e-2（便宜，可补） |
| 2.5 | **为什么没有 SVBP / Tip-Adapter / MaPLe 等更强基线？** | Minor | 选了三类代表：prompt（CoOp）、feature adapter（CLIP-Adapter）、线性头、LoRA；Tip-Adapter 属于 training-free 缓存方法，预算和设定不同。可以在 Related Work 说明选择理由。 | 写作补一句 |

## 3. Reviewer 3（基准与泛化）

| # | 意见 | 严重度 | 现成证据 / 回答 | 状态 |
|---|---|---|---|---|
| 3.1 | **只有 3 个数据集、1 个 backbone（ViT-B/32）**，规则无法推广。 | Major | 3 个数据集刻意覆盖三类词表（粗粒度物体 / 细粒度物种 / 纹理形容词）；DTD 说明决定边界的是诊断量而非「粒度」标签。backbone 只有 ViT-B/32（8GB 显存限制），已写入 Limitations。 | 需补实验（否则只能写 Limitations） |
| 3.2 | **DTD 只有 47 类、类名是形容词**，零样本 50.85 特别低，是不是 CLIP 对纹理词本身弱，导致 NCM−zero-shot 的 +17.68 被放大？ | Medium | 正是论文想说的：诊断量随类名质量变化，而不随「粗细粒度」变化；最优模板下 zero-shot 55.80，Δ 仍 +12.73；DTD 诊断量 +17.68 落在 Flowers（+23.23）一侧，头排序也同向（随机头 > 冻结文本头 +2.52，p=0.027）。 | 可答 |
| 3.3 | **DTD 随机头与 CLIP-Adapter 打平、文本头微调也打平随机头**，那 DTD 是否根本不支持「任务特定头更好」？ | Medium | 支持「冻结文本头更差」：随机头−冻结文本头 +2.52（p=0.027）；文本头 1e-4−冻结 +1.73（p=0.0027）；但「需要换随机头」不成立，草稿 §4.6、§5.1 已改成「冻结语言先验是输家，而不是语言分类器本身」。**这其实是诊断规则的有用细化**：诊断量预测方向，不预测幅度。 | 已写 |
| 3.4 | **16-shot 是全量训练池的抽样，是否和已有工作可比（如 CoOp 的 16-shot 划分）？** | Minor | 每类随机抽 16 训练 + 16 val，固定 5 seeds，与 CoOp 原始划分不同；我们在同一划分下重跑了所有方法（strong baselines），所以内部可比。 | 可答（协议说明） |
| 3.5 | **数据泄漏 / 类名可见性**：zero-shot 和文本头用了类名，线性头/随机头不用；这是不公平优势吗？ | Medium | 这正是研究的问题本身：语言先验是「免费的」分类器，问题是在什么数据上用它是正确的；随机头在 Flowers/DTD 上超过使用类名的文本头，说明不是不公平，而是任务条件。 | 可答 |

## 4. 编辑视角（AC 可能问的）

- **贡献是否够顶会/期刊门槛？** 三数据集系统性实证 + 一个可检验的 training-free 诊断 + 负结果，属于扎实的 empirical study；不是新方法论文。投向时需确认会议/期刊接受 empirical/analysis track。
- **标题与摘要是否过度承诺？** 摘要已加限定（"a strong default rather than a universal ingredient"）；避免「first」「SOTA」「outperforms all」。
- **可复现性**：所有 CSV、脚本、种子固定；补充材料应含 `scripts/` 与 `experiments/results/`。

## 5. rebuttal 速查表（每个数字的来源）

| 说法 | 数字 | 来源 |
|---|---|---|
| zero-shot 三数据集 | 75.75 / 70.40 / 50.85 | `zero_shot.csv` |
| 16-shot linear probe | 74.77 / 92.26 / 69.50 | `linear_probe.csv` |
| NCM（16-shot） | 75.18 / 93.63 / 68.53 | `prototype_alignment.csv` |
| 诊断量 Δ = NCM − zero-shot | −0.57 / +23.23 / +17.68 | 同上两 CSV 相减 |
| 最优单模板 zero-shot | 75.75 / 71.85 / 55.80；Δ = −0.93 / +21.78 / +12.73 | `prompt_sensitivity.csv` |
| generic 7 模板集成 | 76.11 / 70.95 / 52.77 | 同上 |
| 诊断量随 shots（1→16） | CIFAR −32.88→−0.57；Flowers −2.20→+23.23；DTD −11.45→+17.68 | `diagnostic_shots.csv` |
| 头选择（CIFAR） | 文本头冻结 81.30；1e-4 82.05（+0.75, p=0.0017）；1e-2 77.57；随机 79.43 | `validation_cifar.csv`、`head_val.csv` |
| 头选择（Flowers） | 随机 96.61；1e-4 93.62；冻结 91.42；随机−冻结 +5.19 [CI +4.88,+5.50] | `validation_flowers.csv`、`paired_tests.md` |
| 头选择（DTD） | 随机 73.59；1e-4 72.79；冻结 71.06；随机−冻结 +2.52 [+1.36,+4.00], p=0.0274 | `validation_dtd.csv` |
| LoRA vs Adapter | CIFAR 文本头冻结 − Adapter +3.09；Flowers 随机头 − Adapter +2.82；DTD 随机头 − Adapter +0.59 (n.s.) | `paired_tests.md` |
| 逐类解剖 ρ（Δ vs 类名 NN） | 0.036 (p=0.72) / 0.067 (p=0.50) / −0.014 (p=0.93) | `error_anatomy_summary.csv` |
| 高歧义类 Δ vs 其余 | CIFAR +1.27 / −0.80；Flowers +49.53 / +22.38；DTD +22.58 / +16.96 | 同上 |

## 6. 优先级：如果只做三件事

1. **写清统计口径与多重比较**（§4.1 + Limitations，改措辞，零成本，直接堵 1.1/1.2 两个 Major）。
2. **加一句诊断量的「可证伪性」声明**：预注册式地给出第四数据集预测（4 shots/类即可判定；如 Stanford Cars 预计 Δ>0 → 随机头/可训练文本头），并说明我们尚不能验证（Limitations）。
3. **视时间补 10 seeds 或第二个 backbone**（对 GPU 要求高，放最后；若另一个会话的 text-tower LoRA 消融完成，也可在 §3.2/附录把它作为「文本塔单独适配不足」的补充证据）。
