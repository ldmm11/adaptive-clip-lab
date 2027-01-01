# AGENTS.md

本文件为在本仓库中工作的智能体提供项目说明。详细实验台账见 `experiments/README.md`，论文提纲见 `reports/P1_paper_outline.md`。

## 项目概述

**研究主题**：《面向多模态智能体的自适应表示与高效检索方法研究》

- **P1（当前主线）**：任务条件化的 CLIP 参数高效适配——16-shot 少样本下视觉 LoRA 与分类头选择（冻结文本头 / 可训练文本头 / 随机线性头），跨 CIFAR-100（粗粒度）、Flowers102（细粒度）与 DTD（纹理，47 类）三个数据集的实证研究。
- **P2（尚未开始）**：成本感知的跨模态检索自适应重排，使用 CLIP 图文向量召回 + BLIP 重排。

P1 的核心发现：CIFAR-100 16-shot 下线性头（74.77%）低于零样本（75.75%），冻结文本头 + 视觉 LoRA 最佳（10ep + 验证集选轮，5 seeds：81.30 ± 0.13%）；Flowers102 上方向反转，线性头 92.26% 远高于零样本 70.40%，随机头 + 视觉 LoRA 最佳（96.61 ± 0.19%），冻结文本头稳定低 5.19（91.42 ± 0.33%）。第三数据集 DTD（纹理，47 类）零样本 50.85、16-shot 线性头 69.50、NCM 68.53（+17.68），随机头 + LoRA 73.59 > 冻结文本头 71.06（+2.52，显著），但文本头 1e-4 72.79 与随机头打平，且 CLIP-Adapter 73.00 与 LoRA 打平——诊断方向成立，「LoRA 是共同成分」与「1e-2 崩溃」不成立。旧 5 轮协议的 Flowers 数字（95.80 / 84.63 ± 8.71）只作 epoch 预算对照，不能再当结论。论文定位是「实证研究 + 诊断」（When Does the Language Prior Help?），不宣称普遍最优或首次。

## 环境与数据

- 项目 `.venv`：Python 3.14.7、PyTorch 2.11.0+cu128、open_clip 4.3.0、pandas 3.1.2、scikit-learn 1.10.0、matplotlib 3.11.2、numpy 2.5.5；CUDA 可用（RTX 4070 Laptop 8 GB）。
- 模型：CLIP ViT-B-32，本地权重 `weights/open_clip_pytorch_model.bin`（不走 HF）。
- 数据（已被 `.gitignore` 忽略，勿提交）：
  - `data/cifar100/{train,test}.parquet`（50k / 10k，100 类，类名内置在 `run_linear_probe.py`）
  - `data/flowers102/{train,test}.parquet` + `data/flowers102/classes.json`（102 类；训练池为官方 train+val，共 2,040 张）
  - `data/dtd/{train,test}.parquet` + `data/dtd/classes.json`（47 类纹理；训练池为官方 train+val，3,760 张，测试 1,880 张；由 `scripts/prepare_dtd.py` 从 `data/dtd_raw/` 的 HF 镜像 parquet 生成）
- 特征缓存：`experiments/features/<dataset>_<split>_<model>.pt`（已缓存 CIFAR-100、Flowers102 与 DTD 的 train/test）。更换模型或预处理后必须删除对应缓存。
- 结果 CSV 位于 `experiments/results/`（已纳入 Git；`experiments/features/` 被忽略）。

## 常用命令

所有命令在项目根目录执行（PowerShell 中激活 `.venv` 后使用 `python`；Git Bash 可用 `.venv/Scripts/python.exe`）。

```powershell
# zero-shot（CIFAR-100 默认；Flowers102 加 --dataset/--parquet/--classes-json）
python scripts/run_zero_shot.py --pretrained weights/open_clip_pytorch_model.bin

# linear probe（full / 16-shot）
python scripts/run_linear_probe.py --shots 0
python scripts/run_linear_probe.py --shots 16 --seeds 0,1,2

# LoRA 主结果（CIFAR-100 16-shot，5 epochs，文本头冻结；与全部消融同协议）
python scripts/run_lora.py --shots 16 --epochs 5 --seeds 0,1,2 --head-init text --freeze-head --lr 1e-4 --tag lora_text_frozen --out experiments/results/ablation_head.csv

# LoRA 正式口径（10 epochs + 验证集选轮 + 完整测试集复评）
python scripts/run_lora.py --shots 16 --val-shots 16 --epochs 10 --seeds 0,1,2 --lr 1e-4 --head-lr 1e-2 --head-init text --freeze-head --eval-every 1 --curve-test-limit 300 --tag lora_cifar_textF_val --out experiments/results/lora_text_head_val.csv --val-out experiments/results/validation_cifar.csv --val-curve-out experiments/results/curve_cifar_val.csv

# CoOp / CLIP-Adapter 基线
python scripts/run_coop.py --shots 16 --epochs 20 --seeds 0,1,2 --optimizer adamw --lr 2e-3 --tag coop_ctx16_20ep --out experiments/results/coop.csv
python scripts/run_clip_adapter.py --shots 16 --epochs 5 --seeds 0,1,2 --tag clip_adapter_5ep --out experiments/results/clip_adapter.csv

# 冒烟测试（限定测试集前 N 张）
python scripts/run_lora.py --shots 16 --epochs 1 --limit-test 500

# 汇总 / 绘图
python scripts/aggregate_results.py experiments/results --out experiments/results/summary.md
python scripts/summarize_ci.py   # 5 seeds + 95% CI → ci_summary.md
python scripts/paired_tests.py   # 同 seed 配对 t + bootstrap CI + Wilcoxon → paired_tests.md
python scripts/run_ablation_val.py   # CIFAR 消融（插入位置/rank/alpha）× 5 seeds，val 协议，可续跑
python scripts/plot_pareto.py
python scripts/plot_pareto_cross_dataset.py
python scripts/plot_data_efficiency.py
python scripts/plot_curves.py
python scripts/check_paper_numbers.py   # 核对 P1_draft.md 的数字与结果 CSV 是否一致（提交前必跑）
python scripts/check_paper_numbers.py --cross-check   # ICME 正文/附录的每个小数都要能溯源到主稿
python scripts/prepare_cars.py   # Stanford Cars 分片 → data/cars（第四数据集）
python scripts/run_cars_val.py --seeds 0,1,2,3,4   # Cars 全套 val 协议，40 run，可续跑
python scripts/text_separability.py     # 类名文本相似度（CIFAR vs Flowers）→ text_separability.csv/.md
python scripts/prototype_alignment.py   # 文本原型 vs 16-shot 类均值（NCM）→ prototype_alignment.csv
python scripts/error_anatomy.py         # 逐类 Δ(NCM − zero-shot) 与文本相似度相关 → error_anatomy.csv + 图
python scripts/run_dtd_val.py           # DTD 第三数据集全套 val 协议（40 run，可续跑）
python scripts/prompt_sensitivity.py    # 零样本提示词敏感性（三数据集）→ prompt_sensitivity.csv
python scripts/per_seed_table.py        # 逐 seed Top-1 表（论文附录 A）→ 打印 Markdown
python scripts/diagnostic_shots.py      # NCM − zero-shot 随 shots（1/2/4/8/16）变化 → diagnostic_shots.csv
python scripts/multiple_comparison.py   # paired_tests.md 的 Holm 校正 → paired_tests_holm.md
```

完整实验命令（含 Flowers102、消融 A/B/C/C2/E、validation split）均记录在 `experiments/README.md` 第 4、6 节。

## 代码结构

`src/` 目录为空（仅 IDE 配置），**所有可运行代码都在 `scripts/`**，每个脚本独立带 `argparse` 入口：

| 脚本 | 作用 |
|---|---|
| `run_zero_shot.py` | zero-shot 基线，写 `zero_shot.csv` |
| `run_linear_probe.py` | 逻辑回归线性探针 + 特征缓存工具；其 `CIFAR100Parquet`、`get_classes`、`few_shot_indices`、`few_shot_split_indices`、`topk_accuracy`、`get_features` 被其他脚本通过 `sys.path.insert` 复用 |
| `run_lora.py` | 视觉塔 LoRA（`LoRALinear` 注入 `out_proj`/`c_fc`/`c_proj`）+ 分类头；支持 `--head-init text|random`、`--freeze-head`、`--targets`、`--r`、`--alpha`、`--val-shots`、`--eval-every`、`--eval-batch-size`、`--curve-out`、`--curve-test-limit`、`--val-out`、`--val-curve-out`、`--eval-init`；有 val 时用 `snapshot/restore` 保存最优轮权重，训练结束只评一次完整测试集 |
| `run_coop.py` | CoOp prompt 基线（复用特征缓存，只训文本 prompt context） |
| `run_clip_adapter.py` | CLIP-Adapter 视觉瓶颈残差适配器基线（文本头冻结） |
| `prepare_flowers102.py` | Flowers102 zip 转 parquet |
| `run_ablation_val.py` | 批量跑 CIFAR-100 消融（插入位置 / rank / alpha）× 5 seeds，走 val 协议，自动跳过已完成的 `(tag, seed)`，可中断续跑 |
| `aggregate_results.py` | 汇总多个结果 CSV 为 mean±std 的 Markdown 表，跳过 `limit_test > 0` 行，按 dataset/method/shots/targets/r/head_init/freeze_head/normalize/epochs 分组 |
| `summarize_ci.py` | 读 `validation_*.csv` + `linear_probe.csv` + `zero_shot.csv`，按 seed 算 mean/std 与 95% CI（t 分布），写 `experiments/results/ci_summary.md` |
| `paired_tests.py` | 同 seed 两两配对：差值、bootstrap 95% CI、配对 t、Wilcoxon 精确检验；默认只比较共同 seed ≥5，写 `experiments/results/paired_tests.md` |
| `plot_pareto.py`、`plot_pareto_cross_dataset.py`、`plot_data_efficiency.py`、`plot_curves.py` | 出图到 `reports/figures/`（png + pdf） |
| `check_paper_numbers.py` | 从结果 CSV 重算草稿引用的准确率与差值，逐个在 `reports/P1_draft.md` 中查找；有任何一项不一致即退出码 1，作为提交前的数字关卡。`--cross-check` 另校验 `reports/P1_icme.md` 与附录里的每个小数都能在主稿中找到，防压缩时手抄漂移 |
| `run_shots_val.py` | 数据效率驱动：shots∈{1,2,4,8,16} × seeds，val 协议，可续跑；产出 `shots_val.csv` 等 |
| `text_separability.py` | 类名文本原型的两两余弦相似度（最近邻均值、>0.9 比例、最相似类名对），用于检验「细粒度类名更挤」假设 |
| `prototype_alignment.py` | 文本原型 vs 16-shot 类均值（NCM）的 Top-1、对齐度、文本/图像最近邻相似度，用于定位语言先验失效的原因 |
| `prepare_dtd.py` | 把 `data/dtd_raw/` 的 HuggingFace `tanganke/dtd` parquet 转成 `data/dtd/{train,test}.parquet` + `classes.json` |
| `prepare_cars.py` | 把 `data/cars_raw/` 的 `tanganke/stanford_cars` 分片转成 `data/cars/{train,test}.parquet` + `classes.json`（196 个类名取自 parquet 元数据 `label.names`） |
| `run_cars_val.py` | Stanford Cars 第四数据集驱动：LoRA 四头 + CoOp 20/40 + CLIP-Adapter 20/50 × 5 seeds，val 协议，按 (tag, seed) 续跑 |
| `run_dtd_val.py` | DTD 第三数据集驱动：LoRA 4 个分类头配置 + CoOp 20/40ep + CLIP-Adapter 20/50ep × 5 seeds，val 协议，按 (tag, seed) 续跑 |
| `prompt_sensitivity.py` | 三个数据集的零样本提示词敏感性（通用模板 / 专用模板 / generic 集成），只读缓存特征 → `prompt_sensitivity.csv` |
| `error_anatomy.py` | 逐类统计 zero-shot 与 NCM 的准确率差、与文本最近邻相似度的 Spearman 相关，判断类名失效是否集中在近似重名类 |
| `per_seed_table.py` | 从结果 CSV 输出三个数据集的逐 seed Top-1 表（Markdown），供论文附录 A 使用；不做任何选择，只做展示 |
| `diagnostic_shots.py` | 诊断量（NCM − zero-shot）随 shots ∈ {1,2,4,8,16} 的变化，只读缓存特征（CPU）→ `diagnostic_shots.csv` |
| `plot_diagnostic_shots.py` | 画 `diagnostic_shots.png/pdf`（论文 Figure 4） |
| `multiple_comparison.py` | 读 `paired_tests.md` 的 p(t)，按数据集做 Holm 校正 → `paired_tests_holm.md`（rebuttal 敏感性检查） |
| `run_text_lora_val.py` | 文本塔 LoRA 消融驱动：`texttower`（只调文本塔）与 `dual_text`（视觉+文本塔）× 三数据集 × 5 seeds，val 协议，按 (tag, seed) 续跑；`run_lora.py --text-lora/--no-visual-lora` 提供底层开关 |

### 结果 CSV 约定

- 所有训练脚本用 `--tag` 写入 `method` 列，用 `--out` 指定 CSV；每次运行 **追加行**（无表头时自动写表头）。
- 行首列含 ISO `time`，以及 `dataset`、`method`、`shots`、`r`、`alpha`、`targets`、`epochs`、`head_init`、`freeze_head`、`normalize`、`n_train`、`trainable_params`、`top1`、`top5`、`train_time_s` 等。
- `curve_*.csv` 逐轮曲线与 `validation_*.csv` 验证集选择结果结构不同，不参与主汇总。

## 统一实验协议

- CIFAR-100：16 shot/类（1,600 张），CLIP 官方 224×224 预处理，特征 L2 归一化，batch 32，AdamW wd 1e-4，LoRA r=8 / alpha=16 / targets=`out_proj c_fc c_proj`（884,736 参数，约 0.58%），lr 1e-4，冻结文本原型分类头（scale=100）。**旧 5 轮、3 seeds 协议只作 epoch 预算对照**；消融已于 2026-12-20 迁到 val 协议（10 轮 + 16 val/类 + 5 seeds）。
- Flowers102：训练池 = 官方 train + val，16-shot/类；LoRA 与 CLIP-Adapter 5 epochs，CoOp 20 epochs（Flowers 上 CLIP-Adapter 20ep 是最强非 LoRA 基线）。
- **不要跨协议比较**（例如随机头 30 epochs 的 49.84% 不能和文本头 5 epochs 的 81.42% 直接比）。
- 逐轮 test 曲线只用于分析，不用于选模型；正式用 `--val-shots` 验证集选择（`--val-shots` 必须配合 `--eval-every > 0`）。
- **正式协议（2026-12-18 起，全部方法统一）**：CIFAR 16 train + 16 val / 类、Flowers 16 train + 4 val / 类；按 val Top-1 选 epoch；LoRA 10ep、CoOp 20/40ep、CLIP-Adapter 20/50ep，预算也用 val 选（不看测试集）；训练结束用完整测试集复评该轮权重；每个 seed 跑完立即落盘。
- 主表已统一为 **5 seeds（0–4）**；95% CI 由 `summarize_ci.py` 计算，配对检验（配对 t + bootstrap CI）由 `paired_tests.py` 计算。核心差距均显著；但 n=5 时非参数检验 p 下限为 0.0625，论文需说明统计口径。
- `run_coop.py` / `run_clip_adapter.py` 也已支持 `--val-shots`、`--eval-every`、`--val-out`、`--curve-out`，输出 schema 与 LoRA 的 `validation_*.csv` / `curve_*.csv` 一致。
- 论文口径：数字一律从 CSV 取，不凭记忆；保留负结果（Flowers102 文本头失败）；措辞不用「首次 / SOTA / 全面最优」。

## 文档与工作流约定

- **`experiments/README.md` 是唯一实验台账**：每跑完一组实验，先追加「命令 + 输出 CSV + 结论」，不覆盖旧记录；更新记录日期。`experiments/results/summary.md` 由 `aggregate_results.py` 自动生成，不要手改。
- `reports/P1_paper_outline.md`：论文提纲、摘要、表格、FAQ、待补实验优先级（P0/P1/P2）；`reports/weekly/W1.md` 为周报；`notes/clip_card.md` 为 CLIP 论文卡片。
- 写作分工：用户负责 Method / Experiments 初稿与核对数字；智能体负责提纲、Related Work 骨架、Introduction/Discussion 改写、审稿式挑刺、LaTeX/图表排版与 rebuttal 素材。
- 脚本风格：4 空格缩进、中文 docstring 与 help 文本、`csv.DictWriter` 追加写、相对路径以项目根目录为基准。

## 注意事项

1. 训练脚本的 `--out` 是**追加**模式：重复跑同一实验会在 CSV 中产生重复行，汇总前注意清理或换新文件 / 新 tag。
2. 特征缓存命中会直接复用旧特征；改数据划分、模型或预处理后删除 `experiments/features/` 下对应 `.pt`。
3. 分类头参数量说明：文本头/随机头是 100×512（51,300 参数加 bias），LoRA + 随机头总可训练参数约 936k–937k；引用参数量以 CSV 中 `trainable_params` 为准。
4. 出图脚本直接读写相对路径（`experiments/results`、`reports/figures`），必须在项目根目录运行。
5. `reports/figures/` 里的已有图：`data_efficiency.*`、`pareto_params_top1.*`、`pareto_cross_dataset.*`（三面板）、`error_anatomy.*`（三面板）、`diagnostic_shots.*`（Figure 4）、`epoch_curves.*`、`dtd_epoch_curves.*`（Figure B1）；`plot_curves.py` 读 `curve_{cifar,flowers}_val.csv` + `validation_{cifar,flowers}.csv`（缺失的文件自动跳过）。
6. 提交前先跑 `git status`；每个实验批次跑完应形成一次提交（代码 + 结果 CSV + 图 + 文档同步更新）。
7. **push 失败先查 hosts**：`C:\Windows\System32\drivers\etc\hosts` 被加速/屏蔽类工具写入过 `127.0.0.1 github.com`、`api.github.com`、`raw.githubusercontent.com` 等条目，会把 GitHub 解析到本机导致 `Failed to connect ... port 443`。排查顺序：`Select-String -Path C:\Windows\System32\drivers\etc\hosts -Pattern github` → `Resolve-DnsName github.com -Type A`（返回 127.0.0.1 时先按下面两段区分是加速工具接管还是被写坏）→ 启动对应加速工具，或以管理员权限删掉这些行后 `ipconfig /flushdns`。
   应急方案（不改 hosts）：本地起一个 CONNECT 代理，把 `127.0.0.1:8443` 转发到 `Resolve-DnsName github.com -Server 223.5.5.5 -DnsOnly` 得到的真实 IP:443，然后 `git -c http.proxy=http://127.0.0.1:8443 -c http.version=HTTP/1.1 push origin main`，推完关掉代理并删除临时脚本。
   **加速工具开启时 hosts 里有 `127.0.0.1 github.com` 属正常状态，不要删。** 2026-12-31 实测：开启加速工具后，它会把 `github.com`、`api.github.com`、`raw.githubusercontent.com` 等 29 个域名写进 hosts 指向 `127.0.0.1`，并在本地 443 端口起转发；此时 `Resolve-DnsName github.com -Type A` 返回 `127.0.0.1`、`Test-NetConnection github.com -Port 443` 返回 `True`，push 正常通过。判定方法：先看本地 443 是否有监听（`Test-NetConnection 127.0.0.1 -Port 443`），有监听即为加速工具的工作状态，照常 commit/push，不要改 hosts；无监听才是被屏蔽类工具写坏，按上面的流程删行。
   **2026-12-31 实测：hosts 干净时不必改 hosts，多为瞬时断连。** 当日 push 报 `RPC failed; curl 28 Failed to connect to github.com port 443 after 21048 ms`，逐项排查结果——hosts 无 github 条目（20 行文件）；`Resolve-DnsName github.com -Type A` 返回真实公网 IP `20.6.7.17`（与 `-Server 223.5.5.5` 直查一致，非 127.0.0.1）；`git config http.proxy` 与 `HTTP(S)_PROXY` 均空；7890/7897/10809/1080/8080/8443 无本地代理监听；`Test-NetConnection github.com -Port 443` 返回 `True`。原样重试一次即成功（`a0f1c94..2c05773`）。因此排查顺序扩为：hosts → DNS → 代理配置与本地代理端口 → `Test-NetConnection github.com -Port 443`；443 可达就重试一次，仍失败再动 hosts 或起 CONNECT 代理。
