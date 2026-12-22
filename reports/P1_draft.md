# P1 Draft — When Does the Language Prior Help?

> 版本：2026-12-22（Abstract + §1–§5 初稿，供改写）
> 对应提纲：`reports/P1_paper_outline.md` §4.1–§4.4
> 数字与实现均来自 `experiments/results/*.csv`；提交前用 `python scripts/check_paper_numbers.py` 核对本文数字。

## Abstract

Contrastive vision-language models such as CLIP provide a zero-shot classifier for free, but how to adapt them with a handful of labelled images remains unsettled. We show that the benefit of the language-initialized classifier is a property of the dataset rather than of CLIP. On CIFAR-100, a 16-shot linear probe (74.77%) stays below zero-shot CLIP (75.75%), and keeping the text prototypes while adapting the image tower with LoRA works best (81.30%, rising to 82.05% when the prototypes are tuned with a small learning rate). On Flowers102 the ordering reverses: a linear probe reaches 92.26% against 70.40% zero-shot, and a random task-specific head with the same visual LoRA reaches 96.61%, while a frozen text head reaches 91.42% — below the linear probe on unadapted features — and a tuned one 93.62%, still below CLIP-Adapter (93.79%). Visual LoRA is the common ingredient and beats the strongest baseline on both datasets (+3.09 and +2.82), but it pays off only with a classifier that matches the granularity of the classes. The gaps are stable across five seeds, present from the early epochs, and survive ablations on injection site, rank, update magnitude, and head learning rate. We reduce the choice to a training-free diagnostic — zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features — that predicts which head wins: on CIFAR-100 the two are tied (75.75 vs 75.18) and the class names should be kept, on Flowers102 the 16-shot classifier reaches 93.63% against 70.40% for the names and the names should be replaced.

## 1. Introduction

Contrastive vision-language models such as CLIP (Radford et al., 2021) come with a classifier that needs no training: for a dataset with classes $\{c_1,\dots,c_C\}$, the zero-shot rule compares an image embedding with the text embeddings of the class names, so the classifier weights are, literally, language. Once a few labelled images per class become available, two recipes dominate practice. The first keeps both encoders frozen and fits a small classifier on top, usually a linear probe on image features. The second keeps a small number of parameters trainable — prompt tokens, adapters, or low-rank updates — and either retains the language-derived classifier or replaces it, depending on the method.

The two recipes encode opposite assumptions about the value of the language prior. A linear probe assumes that 16 examples per class suffice to learn decision boundaries that beat the class-name prototypes. Prompt learning assumes the opposite: that the missing information is on the text side, which is why it freezes the image tower and learns context tokens instead. Both assumptions have empirical support, which is why the field has not settled the question.

We observe that the answer is not a property of CLIP but of the dataset. On CIFAR-100 with 16 shots per class, a linear probe on frozen features reaches 74.77% and loses 0.98 points to the zero-shot classifier (75.75%). Under the identical budget, the same probe on Flowers102 reaches 92.26% against 70.40% zero-shot, a gain of 21.9 points. The same amount of supervision is either insufficient to compete with the language prior or sufficient to beat it by a wide margin. Statements of the form "the language-initialized classifier helps" or "linear probes fail in the few-shot regime" are therefore each only half true, and the missing condition is what we study.

Our approach is narrow by design rather than novel in its components. We fix the adaptation method — low-rank updates (Hu et al., 2022) injected into the frozen CLIP image tower, a single well-understood way of moving the visual representation — and vary only the classifier: text prototypes kept frozen, text prototypes fine-tuned with a small learning rate, or a randomly initialized linear head trained from scratch. Holding the visual adaptation fixed converts the question "which adaptation method is best" into "which classifier matches this dataset", which controlled comparisons can answer.

With validation-selected epochs and five seeds, the resulting picture is consistent across both datasets and yet splits them apart. Visual LoRA is the common ingredient: it beats the strongest non-LoRA baseline on both datasets (+3.09 over CLIP-Adapter on CIFAR-100, +2.82 on Flowers102). The classifier that unlocks it is dataset-specific. On coarse-grained CIFAR-100 the text head is best, and small-step tuning of the prototypes adds a further 0.75 points (82.05% ± 0.24). On fine-grained Flowers102 the frozen text head is 5.19 points *behind* a random head (91.42% vs 96.61%) and even falls below CoOp and CLIP-Adapter. Fine-grained adaptation does not merely need more of the language prior; it needs a decision rule that the language prior cannot supply.

Our contributions are:

1. **A cross-dataset observation that reframes the problem.** A 16-shot linear probe is below zero-shot on CIFAR-100 (74.77 vs 75.75) and far above it on Flowers102 (92.26 vs 70.40). The benefit of a language-initialized classifier is dataset-dependent and therefore cannot be reported as a general property of CLIP adaptation.
2. **Visual adaptation as the common ingredient.** Visual LoRA improves on prompt learning and on feature adapters on both datasets, but only when it is paired with a suitable classifier; the ingredient shared by the winning configurations is adapting the visual representation, not freezing the text head.
3. **Classifier choice as the decisive variable.** Coarse-grained tasks favour text prototypes (81.30 frozen, 82.05 with prototype tuning); fine-grained tasks favour a task-specific head (96.61), with the frozen text head 5.19 points behind and prototype tuning recovering only part of the gap. We report this as a conditional rule, not as a new best method.
4. **Diagnostics and a falsifiable criterion.** Injection site (MLP-dominated), rank versus scaling (the rank gain is largely the update magnitude $\alpha/r$), data efficiency, and the parameter–accuracy frontier, plus a training-free diagnostic — zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features — that separates the two datasets (75.75 vs 75.18 on CIFAR-100; 70.40 vs 93.63 on Flowers102) and predicts which head will win.

The rest of the paper is organized as follows. §2 positions the work with respect to prompt learning, visual adaptation, and parameter-efficient fine-tuning. §3 defines the adaptation and the three classifiers under a single objective. §4 reports the main comparison, the ablations, and the two diagnostics that motivate our hypotheses. §5 discusses when the language prior should be expected to help and what follows for practice.

## 2. Related Work

### 2.1 CLIP and zero-shot transfer

CLIP (Radford et al., 2021) trains an image and a text encoder with a contrastive objective on web-scale image–text pairs. At inference the text encoder turns class names, embedded in a prompt template, into a weight matrix, so that classification reduces to a cosine similarity between image and text embeddings scaled by a learned temperature. The same construction underlies the models we adapt here, and its accuracy depends on the prompt wording, which is why prompt engineering and prompt ensembling are standard preprocessing steps for zero-shot numbers. We keep the prompt fixed to a single template in all experiments and therefore treat the zero-shot classifier as a single reference point rather than as an optimized baseline.

### 2.2 Prompt learning

Prompt learning keeps both encoders frozen and learns the context around class names. CoOp (Zhou et al., 2022a) optimizes a set of context tokens with a few labelled images and shows large gains over hand-crafted prompts in the low-shot regime; CoCoOp (Zhou et al., 2022b) conditions the context on the image to improve transfer to unseen classes; MaPLe (Khattak et al., 2023) couples textual and visual prompts across layers. These methods locate the adaptation budget on the text side by construction. Our results are complementary: prompt learning is competitive on our coarse-grained dataset (76.02 vs 75.75 zero-shot) but stays 5.28 points below visual LoRA, and on the fine-grained dataset it does surpass the linear probe (92.79 vs 92.26) yet remains 3.82 points below visual LoRA, while a frozen text head on the same adapted features falls below both. That comparison is only meaningful because we hold the data splits, epoch selection, and evaluation fixed across methods.

### 2.3 Visual-side adaptation

A second line adapts the image side while leaving the text classifier in place. CLIP-Adapter (Gao et al., 2024) adds a bottleneck residual branch to the visual features; Tip-Adapter (Zhang et al., 2022) builds a non-parametric cache from the few-shot training set and combines it with the zero-shot logits; TPT (Shu et al., 2022) optimizes prompts at test time with entropy minimization; VPT (Jia et al., 2022) inserts learnable tokens into the vision transformer. These methods mostly retain the language-initialized classifier and vary how the features are corrected. Our study asks the orthogonal question: given a fixed visual adaptation, does retaining the language classifier help? The answer we find is that it depends on the granularity of the classes, which is not visible when only one dataset is studied.

### 2.4 Parameter-efficient fine-tuning

Low-rank adaptation (Hu et al., 2022) parameterizes a weight update as a product of two small matrices and initializes one factor at zero, so that training starts from the pretrained model. Adapters (Houlsby et al., 2019) insert bottleneck modules instead. Both are usually evaluated by the accuracy they reach with a fixed classification head, which conflates two choices: how much to adapt and how to classify. We separate them by fixing the adapter (visual LoRA, rank, injection site) and treating the head as the experimental variable, and we show that the second choice can move accuracy by several points in either direction.

### 2.5 Positioning

We do not introduce a new parameter-efficient family. We use one (visual LoRA), hold it fixed, and compare the three classifiers it can be paired with, across a coarse-grained and a fine-grained dataset, under a single protocol with validation-based model selection and five seeds. The contribution is the conditional statement this design supports — the language prior pays off when text prototypes already separate the classes, and it costs accuracy when they do not — together with the ablations that rule out the obvious alternative explanations (injection site, rank, update magnitude, head learning rate, epoch budget, training instability).

## 3. Method

### 3.1 Preliminaries

CLIP consists of an image encoder $f$ and a text encoder $g$ trained with a contrastive objective. For a downstream dataset with $C$ classes and class names $\{c_1,\dots,c_C\}$, zero-shot classification compares an image embedding with a set of text prototypes obtained from prompt templates:

$$
\mathbf{x} = \frac{f(I)}{\lVert f(I)\rVert_2}, \qquad
\mathbf{t}_k = \frac{g(\text{``a photo of a } c_k\text{.''})}{\lVert g(\cdot)\rVert_2},
$$

$$
p(y=k \mid I) = \operatorname{softmax}\big(s \cdot \mathbf{x}^{\top}\mathbf{t}_k\big)_k,
$$

where $s$ is the logit scale of the pretrained model ($s=100$ for ViT-B/32). We keep $s$ fixed in all experiments, so that a text-initialized classifier starts at exactly the zero-shot solution.

Our setting is $K$-shot classification with $K=16$: for each class we sample $K$ training images and, for model selection, $K_{\text{val}}$ additional images that are disjoint from the training ones. The remaining images form the test set. All methods in this paper share the same per-seed splits, the same CLIP preprocessing (224×224), and the same L2 normalization of features, so that differences between methods are not confounded by data or preprocessing.

### 3.2 Visual LoRA

We keep every pretrained parameter of CLIP frozen and adapt only the visual tower with low-rank updates. For a frozen linear layer $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ we add a low-rank branch,

$$
W' = W + \frac{\alpha}{r} BA, \qquad
A \in \mathbb{R}^{r \times d_{\text{in}}}, \; B \in \mathbb{R}^{d_{\text{out}} \times r},
$$

with $A$ initialized from a Kaiming-uniform distribution and $B$ initialized to zero, so that $\Delta W = 0$ at the start of training and the adapted model initially reproduces the frozen one exactly.

We inject LoRA into the three linear projections of every Transformer block of the visual tower: the attention output projection (`out_proj`) and the two MLP projections (`c_fc`, `c_proj`). For ViT-B/32 this yields 36 adapted layers and, with $r=8$, $\alpha=16$, a total of 884,736 trainable parameters (about 0.58% of the visual tower). Figure 1 summarizes the full pipeline. We deliberately do not adapt the text tower: the research question concerns where to put the adaptation budget, and keeping the text side frozen isolates the effect of visual adaptation.

Given an image $I$, the adapted encoder produces $\tilde{f}(I)$, and we again L2-normalize:

$$
\tilde{\mathbf{x}} = \frac{\tilde{f}(I)}{\lVert \tilde{f}(I)\rVert_2}.
$$

### 3.3 Two classifier choices

The adapted features can be classified in two ways, and this choice is the main variable of our study.

**Text-prototype head (language-initialized).** The classifier weight is the matrix of text prototypes $T=[\mathbf{t}_1,\dots,\mathbf{t}_C]^{\top}$ and the logits are

$$
\ell = s \cdot \tilde{\mathbf{x}} T^{\top} + \mathbf{b},
$$

with $\mathbf{b}=\mathbf{0}$ and $s=100$. This head is initialized at the zero-shot classifier, so training only has to move the visual features towards the prototypes. We consider two variants: the head is frozen (only LoRA is trained), or the prototypes are fine-tuned with a small learning rate $\eta_{\text{head}} \in \{10^{-4}, 10^{-2}\}$ while the LoRA parameters use $\eta_{\text{LoRA}} = 10^{-4}$.

**Task-specific linear head.** We replace the prototypes with a randomly initialized linear layer $W_{\text{cls}} \in \mathbb{R}^{C \times 512}$ and train it jointly with LoRA. This head has no language prior and must learn the decision boundaries from the $16C$ training examples only; it has 51,300 parameters for $C=100$ and 52,326 for $C=102$.

Both variants are trained with the same objective,

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\ell_{y_i}(\tilde{\mathbf{x}}_i))}{\sum_{k=1}^{C}\exp(\ell_k(\tilde{\mathbf{x}}_i))},
$$

and differ only in the parameterization and initialization of the classifier.

### 3.4 Training and model selection

We train with AdamW (weight decay $10^{-4}$), batch size 32, and at most 10 epochs; LoRA uses $\eta_{\text{LoRA}}=10^{-4}$ and a trainable head uses $\eta_{\text{head}} \in \{10^{-4}, 10^{-2}\}$ as indicated. Images are encoded with the frozen preprocessing and features are L2-normalized before the classifier, so the text head and the linear head see exactly the same representation.

After every epoch we evaluate top-1 accuracy on the held-out validation split and keep the parameters (LoRA matrices and classifier) of the best epoch. The test set is never used for selection: it is evaluated exactly once, with the snapshot chosen on validation. This protocol is used for every method and every ablation, including the prompt-learning and adapter baselines, and the epoch budget of those baselines is also selected on validation.

We report top-1 and top-5 accuracy averaged over five seeds (0–4). Because the same seeds and splits are used for all methods, we compare methods with paired tests: a paired $t$-test over seeds together with a bootstrap 95% confidence interval of the mean difference (20,000 resamples). With five seeds the smallest attainable $p$-value of a non-parametric test is $2/2^{5}=0.0625$, so we rely on the paired $t$-test and the bootstrap interval as the primary evidence and report this limitation explicitly.

### 3.5 Summary of the design space

The method has three design axes, each studied by holding the others fixed:

1. **Where to adapt**: `out_proj` only, MLP only, or both (36 layers).
2. **How much capacity**: rank $r \in \{2,4,8,16\}$ with $\alpha = 2r$, and the scaling $\alpha/r$ at fixed $r$.
3. **How to classify**: frozen text prototypes, fine-tuned text prototypes, or a randomly initialized linear head.

The same recipe is applied to a coarse-grained dataset (CIFAR-100) and a fine-grained one (Flowers102) to test whether the conclusions transfer across granularity.

---

## 4. Experiments

### 4.1 Setup

**Datasets.** We use one coarse-grained and one fine-grained benchmark.

- **CIFAR-100**: 100 classes, 50,000 training and 10,000 test images. The 16-shot training set has 1,600 images; we hold out another 16 images per class (1,600) for validation.
- **Flowers102**: 102 classes. We take the official train+val split as the training pool (2,040 images, 20 per class) and the official test split (6,149 images) as the test set. The 16-shot training set has 1,632 images; validation uses 4 images per class (408).

**Backbone and preprocessing.** CLIP ViT-B/32 with frozen weights, images resized to 224×224 with the official preprocessing. Image features are L2-normalized before the classifier; the logit scale is fixed at $s=100$.

**Protocol.** 16 shots per class, at most 10 epochs, batch size 32, AdamW with weight decay $10^{-4}$, LoRA learning rate $10^{-4}$, head learning rate $10^{-2}$ (or $10^{-4}$ where stated). The epoch is selected on validation, and the test set is evaluated once with the selected snapshot. All methods, all ablations and the data-efficiency sweep of §4.6 use this protocol; no number reported in this section comes from a different budget or from test-set model selection.

**Baselines.**

- *Zero-shot CLIP* with the prompt "a photo of a {class}."
- *Linear probe* on frozen CLIP features, trained on the same 16-shot split.
- *CoOp* with 16 context tokens, 20 epochs (CIFAR-100) and 40 epochs (Flowers102), budget selected on validation.
- *CLIP-Adapter* with a bottleneck of 4 and residual ratio 0.2, 20 epochs (CIFAR-100) and 50 epochs (Flowers102), budget selected on validation.

**Metrics and statistics.** Top-1 and top-5 accuracy, number of trainable parameters, and accuracy as a function of the parameter budget. All results are averaged over 5 seeds (0–4). Because seeds and splits are shared, we compare methods with paired tests over seeds: a paired $t$-test plus a bootstrap 95% CI of the mean difference (20,000 resamples). With 5 seeds the smallest attainable $p$-value of a sign-flip test is 0.0625, so we treat the $t$-test and bootstrap interval as primary evidence.

### 4.2 Main results

Table 1: main results under the unified protocol.

| Method | CIFAR-100 Top-1 | CIFAR-100 Top-5 | Flowers102 Top-1 | Flowers102 Top-5 | Trainable params |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 75.75 | 93.78 | 70.40 | 85.51 | 0 |
| Linear probe | 74.77 ± 0.27 | 94.21 | 92.26 ± 0.11 | 98.13 | 51,300 / 52,326 |
| CoOp | 76.02 ± 0.80 | 94.44 | 92.79 ± 0.48 | 99.12 | 8,192 |
| CLIP-Adapter | 78.21 ± 0.27 | 94.97 | 93.79 ± 0.13 | 99.26 | 131,712 |
| LoRA + text head (frozen) | 81.30 ± 0.13 | 96.60 | 91.42 ± 0.33 | 98.57 | 884,736 |
| LoRA + text head ($\eta=10^{-4}$) | **82.05 ± 0.24** | **96.83** | 93.62 ± 0.17 | 99.17 | 937,062 |
| LoRA + linear head (random) | 79.43 ± 0.23 | 95.79 | **96.61 ± 0.19** | **99.65** | 936,036 / 937,062 |

Observations:

1. **The two datasets disagree on the classifier.** On CIFAR-100 the text-initialized head is better than the random head by 1.87 points (81.30 vs 79.43, paired $p=0.0002$); small-step tuning of the prototypes adds another 0.75 (82.05, $p=0.0017$). On Flowers102 the ordering reverses: the random head reaches 96.61, which is 5.19 points above the frozen text head and 2.99 above the tuned text head ($p<0.001$ for both).
2. **Visual LoRA is the common ingredient.** It beats the strongest baseline on both datasets: +3.09 over CLIP-Adapter on CIFAR-100 with the frozen text head (81.30 vs 78.21, bootstrap CI [+2.94, +3.24]) and +3.84 with the tuned text head; +2.82 on Flowers102 (96.61 vs 93.79, CI [+2.69, +2.94]).
3. **Linear probe beats zero-shot on Flowers102 but not on CIFAR-100.** 92.26 vs 70.40 on Flowers102, 74.77 vs 75.75 on CIFAR-100. This is the first sign that the value of the language prior is dataset-dependent: on coarse classes the text prototypes already separate the classes well, and 1,600 examples are not enough to learn a better linear boundary; on fine-grained classes the prototypes are close together and a task-specific boundary helps a lot.
4. **Longer training matters for the baselines too.** Under the earlier fixed budget, CoOp and CLIP-Adapter were 2.18 and 1.11 points lower on Flowers102; the gap between LoRA and the baselines shrinks once the baselines also get validation-selected budgets.

### 4.3 Where to adapt

Table 2: insertion positions (CIFAR-100, 5 seeds, val selected).

| Variant | Trainable params | Top-1 | Δ vs both |
|---|---:|---:|---:|
| `out_proj` only | 147,456 | 79.77 ± 0.68 | −1.53 |
| MLP only (`c_fc`, `c_proj`) | 737,280 | 81.10 ± 0.09 | −0.21 ($p=0.028$) |
| both | 884,736 | **81.30 ± 0.13** | — |

The MLP projections carry most of the gain: adapting only `c_fc`/`c_proj` recovers 81.10 of 81.30 at 83% of the parameters, while adapting only the attention output projection gives 79.77. The two sets are complementary but not additive in equal parts — the extra 147k parameters of `out_proj` buy 0.21 points, which is statistically detectable but small. For a tight budget, MLP-only is a reasonable compromise.

### 4.4 Capacity: rank and scaling

Table 3a: rank with $\alpha = 2r$ (CIFAR-100, 5 seeds).

| $r$ | $\alpha$ | Trainable params | Top-1 |
|---:|---:|---:|---:|
| 2 | 4 | 221,184 | 80.53 ± 0.45 |
| 4 | 8 | 442,368 | 80.84 ± 0.22 |
| 8 | 16 | 884,736 | 81.30 ± 0.13 |
| 16 | 32 | 1,769,472 | **81.74 ± 0.22** |

Table 3b: scaling $\alpha$ at $r=8$.

| $\alpha$ | Trainable params | Top-1 |
|---:|---:|---:|
| 8 | 884,736 | 80.96 ± 0.25 |
| 16 | 884,736 | 81.30 ± 0.13 |
| 32 | 884,736 | **81.61 ± 0.18** |

Accuracy increases monotonically with rank, but with diminishing returns: doubling $r$ from 8 to 16 costs 884,736 extra parameters and yields +0.44 ($p=0.0013$). The scaling study explains why: at fixed $r=8$, raising $\alpha$ from 16 to 32 gives +0.30 ($p=0.0002$), and $\alpha=32$ with $r=8$ (81.61) is statistically indistinguishable from $r=16, \alpha=32$ (81.74, $p=0.054$). In other words, the apparent benefit of a larger rank is largely the larger update magnitude $\alpha/r$, not the extra subspace. $r=8, \alpha=16$ thus sits at the knee of the curve and is our default; practitioners who can afford twice the parameters should prefer increasing $\alpha$ before increasing $r$.

### 4.5 Which classifier?

Table 4a: CIFAR-100 classifier variants (5 seeds, val selected).

| Head | Trainable params | Top-1 | Δ vs frozen text |
|---|---:|---:|---:|
| text, frozen | 0 | 81.30 ± 0.13 | — |
| text, $\eta=10^{-4}$ | 51,300 | **82.05 ± 0.24** | +0.75 ($p=0.0017$) |
| text, $\eta=10^{-2}$ | 51,300 | 77.57 ± 0.66 | −3.73 ($p=0.0004$) |
| random linear | 51,300 | 79.43 ± 0.23 | −1.87 ($p=0.0002$) |

Table 4b: Flowers102 classifier variants (5 seeds, val selected).

| Head | Trainable params | Top-1 | Δ vs random |
|---|---:|---:|---:|
| random linear | 51,300 | **96.61 ± 0.19** | — |
| text, $\eta=10^{-4}$ | 51,300 | 93.62 ± 0.17 | −2.99 ($p<0.001$) |
| text, frozen | 0 | 91.42 ± 0.33 | −5.19 ($p<0.001$) |

Three findings.

**The language prior is worth +1.87 on CIFAR-100, at zero parameter cost.** Freezing the text head already beats the random head; the gap is stable across seeds (79.19–79.81 vs 81.14–81.43).

**"Frozen" is not the whole story on CIFAR-100.** Tuning the prototypes with $\eta=10^{-4}$ improves all five seeds (+0.75, $p=0.0017$), so the best CIFAR-100 configuration is neither fully frozen nor fully trained. The learning rate is a switch rather than a knob: at $\eta=10^{-2}$ the head degrades to 77.57, below the random head, because the prototypes are pulled away from the zero-shot solution faster than the LoRA features can follow.

**On Flowers102 the text head is not unstable, it is limited.** The two text-head variants are tightly concentrated (91.42 ± 0.33 and 93.62 ± 0.17), and in the validation curves the gap to the random head is present from the early epochs rather than appearing only at convergence. Tuning the prototypes recovers 2.20 points but still lands 2.99 points below the random head and only ties CLIP-Adapter (93.79 vs 93.62, $p=0.082$). The bottleneck is therefore the capacity/separability of the text prototypes for fine-grained classes, not training instability.

### 4.6 Data efficiency and parameter budget

Figure 2 (data efficiency, CIFAR-100) reports top-1 as a function of shots per class under the same protocol as Table 1: 1 → 76.91 ± 0.55, 2 → 77.83 ± 0.57, 4 → 78.60 ± 0.51, 8 → 79.75 ± 0.36, 16 → 81.30 ± 0.13. A single shot already exceeds zero-shot (75.75) by 1.16 points, each doubling of the shot budget buys between 0.8 and 1.6 points, and the curve is still rising at 16 shots, so the 16-shot operating point of the previous sections is not a saturation point. The validation-selected epoch was the last one (10) in all 25 runs, so within this budget the model does not overfit even at 16 shots. The span between 1 and 16 shots (+4.39) is larger than the span between the worst and the best classifier on CIFAR-100 (+2.62 from the random head to the tuned text head), which is why we fix the shot budget everywhere else and vary only the classifier.

Figure 3 (parameter–accuracy Pareto) places all methods from both datasets on the same axes. On CIFAR-100, zero-shot (0 params, 75.75) dominates the 16-shot linear probe (51,300, 74.77); CoOp (8,192, 76.02) and CLIP-Adapter (131,712, 78.21) improve the frontier, and LoRA configurations extend it up to 1.77M parameters. On Flowers102 the frontier is completely different: the linear probe (51,300, 92.26) is already far above zero-shot, and LoRA with a random head (936k, 96.61) is the best point, with the text-head variants below the adapter and CoOp points at similar budgets. Parameter efficiency alone therefore does not identify a winning method; the classifier head does.

### 4.7 When does the language prior help?

Combining Tables 1, 4a and 4b, the benefit of a language-initialized classifier is not a property of CLIP but of the task. The obvious explanation is that fine-grained class names are closer in text space, but that explanation is testable without training, and it fails.

Table 5: text prototypes versus 16-shot image prototypes (frozen CLIP features, 5 seeds).

| Dataset | Text NN sim | Image NN sim | Zero-shot (text) | NCM (16-shot means) | Δ |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 0.840 | 0.881 | 75.75 | 75.18 ± 0.34 | −0.57 |
| Flowers102 | 0.770 | 0.900 | 70.40 | 93.63 ± 0.11 | **+23.23** |

The text NN similarity is the mean cosine similarity between each class name and its closest other class name; the image NN similarity is the same quantity computed on class means of the frozen image features (Table 5, `text_separability` / `prototype_alignment` artifacts).

1. **Text crowding is not the explanation.** Class names are *less* crowded on Flowers102 (0.770) than on CIFAR-100 (0.840), and only 7.8% of the Flowers102 classes have a near-duplicate name above 0.9 against 2.0% for CIFAR-100. The fine-grained names are not uniformly closer to each other; the cry of "the text prototypes collide" does not survive the measurement.

2. **What separates the datasets is whether 16 examples beat the class names.** A nearest-class-mean classifier built from the same 16 training images reaches 75.18 on CIFAR-100, i.e. 0.57 points *below* the text prototypes, and 93.63 on Flowers102, i.e. 23.23 points *above* them. On CIFAR-100, 16 images per class cannot build a classifier that beats the class names, so the language prior is the best classifier available; on Flowers102 the frozen features already support an accurate classifier and the language prior discards it.
3. **This predicts the ranking of heads.** On CIFAR-100 a text head starts at a classifier as good as anything 16 shots can build, and adapting the features towards the prototypes improves it (81.30). On Flowers102 the same initialization pulls the features towards directions that encode the wrong distinctions, and the random head wins (96.61) because the data supports a decision rule that the names cannot express.
4. **Two mechanisms remain open.** Capacity of the decision rule (51,300 free parameters versus zero) and the interaction with visual adaptation are not separated by our experiments: both predict the observed ordering on Flowers102, and the fact that tuned prototypes only reach the adapter baseline (93.62 vs 93.79) is consistent with either.

Points 1–3 are measured on the two datasets; point 4 and the granularity explanation itself need the additional datasets listed in §4.8.

### 4.7.1 Per-class anatomy

The aggregate numbers of Table 5 could still be produced by a handful of catastrophically mis-named classes. We therefore repeat the test per class, with class-equal averaging so that frequent classes do not dominate. For every class we compute the zero-shot accuracy of its name, the accuracy of the nearest-class-mean classifier built from the same 16 training images, and the cosine similarity between the name and its closest other class name; Figure 4 plots the difference $\Delta = \text{NCM} - \text{zero-shot}$ against that similarity.

Two facts emerge. First, the gain from replacing a name with 16 class means is uncorrelated with how similar the name is to its closest neighbour: Spearman $\rho = 0.036$ on CIFAR-100 ($p=0.72$) and $0.067$ on Flowers102 ($p=0.50$). Second, the failure on Flowers102 is broad rather than localised. The 11 classes with the most similar names gain the most (+49.53 on average), which is consistent with near-duplicate names such as *english marigold* / *marigold*, but the remaining 91 classes still gain +22.38 — the name-based classifier is beaten almost everywhere, not only where two names collide. On CIFAR-100 the same split gives +1.27 for the 11 most similar names and −0.80 for the rest, so the two datasets differ in sign and magnitude, not merely in the tail.

**Figure 4: Per-class effect of replacing the class name with 16 class means.** Each point is one class. The horizontal axis is the cosine similarity between the class name and its closest other class name in CLIP text space; the vertical axis is the per-class difference $\Delta = \text{NCM} - \text{zero-shot}$ in top-1 accuracy, averaged over five seeds with class-equal weighting. Both clouds are flat, and the Flowers102 cloud sits far above zero while the CIFAR-100 cloud straddles it: the gain from using the data instead of the names is almost independent of how similar the names are, and it is a property of the dataset rather than of individual ambiguous names. The three classes with the largest gain in each panel are labelled. Artifacts: `error_anatomy` (`experiments/results/error_anatomy_summary.csv`, `reports/figures/error_anatomy.png`).

### 4.8 Limitations

- **Two datasets.** CIFAR-100 is coarse and Flowers102 is fine-grained, but both are small-image classification benchmarks; DTD and Stanford Cars are needed to check whether granularity, not dataset identity, is the causal factor.
- **One backbone.** All results use ViT-B/32; larger backbones have stronger text priors and may shift the crossover point.
- **Five seeds.** With $n=5$, non-parametric tests cannot reach $p<0.05$; we rely on paired $t$-tests and bootstrap intervals. Ten seeds would be needed for a fully non-parametric claim.
- **Fixed epoch budget.** The 10-epoch budget is selected on validation for every method, but the search is coarse (10 for LoRA, 20/50 for the baselines); a finer sweep could change the ranking by a few tenths.
- **No full fine-tuning and no retrieval.** End-to-end fine-tuning and cross-modal retrieval are out of scope here.

## 5. Discussion and Conclusion

### 5.1 A two-number diagnostic

The comparison we report reduces to a measurement that costs two runs and no tuning: zero-shot accuracy, and the accuracy of a 16-shot classifier on frozen CLIP features (a linear probe or nearest class means; the two agree to within 1.4 points in our experiments, Table 5). When that classifier is at or below zero-shot (CIFAR-100: 75.18 and 74.77 vs 75.75), 16 examples per class cannot build a better decision rule than the class names, so the language prior is the best classifier available; the recipe is then to adapt the image tower and keep the prototypes, optionally with a small learning rate on them (+0.75). When the 16-shot classifier is far above zero-shot (Flowers102: 93.63 and 92.26 vs 70.40), the class names are discarding information that the frozen features already contain, and the adapted features should be classified by a task-specific head (+5.19 over the frozen text head, +2.99 over the tuned one).

The diagnostic also predicts the failure mode we observe. On Flowers102 the frozen text head (91.42%) lands below a nearest-class-mean classifier built from 16 images per class (93.63%): adapting the image tower towards class-name directions moves the features in a direction that does not separate fine-grained classes. This is why we describe the frozen text head on Flowers102 as mis-specified rather than merely weak, and why "let the head train" only closes part of the gap.

### 5.2 Scope

Our claim is conditional in three ways, and we prefer to state them as conditions rather than to hide them behind a single averaged table.

1. **Granularity is a summary, not the measured variable.** We chose one coarse-grained and one fine-grained dataset, and what we actually measured is whether a 16-shot classifier beats the class names (Table 5); granularity only correlates with that quantity. DTD or Stanford Cars would test whether the correlation holds, and if a third dataset breaks the pattern the rule should be restated in terms of the diagnostic of §5.1 and granularity dropped as the explanation.
2. **One backbone.** All results use ViT-B/32. Larger backbones have stronger text priors and are likely to shift the crossover point; whether the ordering of heads survives is an open question, not an assumption.
3. **Statistics and budget.** Five seeds rule out non-parametric tests at $p<0.05$, and the epoch budget is coarse (10 for LoRA, 20/50 for the baselines). The gaps we rely on are three to five points, well above the seed noise of ±0.3, so we do not expect either limitation to reverse the ordering, but the exact magnitudes should be treated as approximate.

### 5.3 Conclusion

We asked when a language-initialized classifier helps in few-shot CLIP adaptation, and found that the answer is a property of the task rather than of CLIP. Visual LoRA is the common ingredient — it beats prompt learning and feature adapters on both datasets — but it pays off only with a classifier that matches the task: on CIFAR-100 text prototypes are best (81.30% frozen, 82.05% with prototype tuning) because 16 examples per class cannot build a better classifier than the names, while on Flowers102 a random task-specific head is best (96.61%) because the frozen features already support 93.63% from 16 class means and the names discard that information. The frozen text head loses 5.19 points there, falling below CoOp and CLIP-Adapter. The effect is stable across seeds, visible from the early epochs, and survives ablations on injection site, rank, update magnitude, and head learning rate. We summarize the finding as a two-number diagnostic — zero-shot versus a 16-shot classifier on frozen features — that predicts which head will win, and we report the two mechanisms that remain open so that they can be tested on further datasets.

## References

- Gao, P., Geng, S., Zhang, R., Ma, T., Fang, R., Zhang, Y., Li, H., Qiao, Y. (2024). CLIP-Adapter: Better vision-language models with feature adapters. *International Journal of Computer Vision*.
- Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., Gelly, S. (2019). Parameter-efficient transfer learning for NLP. *ICML*.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Jia, M., Tang, L., Chen, B.-C., Cardie, C., Belongie, S., Hariharan, B., Lim, S.-N. (2022). Visual prompt tuning. *ECCV*.
- Khattak, M. U., Ferrandes, H. R., Naseer, M., Khan, S., Khan, F. S., Khan, S. (2023). MaPLe: Multi-modal prompt learning. *CVPR*.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.
- Nilsback, M.-E., Zisserman, A. (2008). Automated flower classification over a large number of classes. *ICVGIP*.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *ICML*.
- Shu, M., Nie, W., Huang, D.-A., Yu, Z., Goldstein, T., Anandkumar, A., Xiao, C. (2022). Test-time prompt tuning for zero-shot generalization in vision-language models. *NeurIPS*.
- Zhang, R., Fang, R., Zhang, W., Gao, P., Li, K., Dai, J., Qiao, Y., Li, H. (2022). Tip-Adapter: Training-free adaption of CLIP for few-shot classification. *ECCV*.
- Zhou, K., Yang, J., Loy, C. C., Liu, Z. (2022a). Learning to prompt for vision-language models. *International Journal of Computer Vision*.
- Zhou, K., Yang, J., Loy, C. C., Liu, Z. (2022b). Conditional prompt learning for vision-language models. *CVPR*.

---

## 待办（写作层面）

- Fig. 1 已完成（`reports/figures/fig1_method.png` / `.pdf`，脚本 `scripts/plot_fig1.py`），正文在 §3.2 引用。
- Fig. 2 已在 2026-12-22 用 val 协议重跑（`shots_val.csv`），§4.6 已同步，旧 5 轮数字不再引用；Fig. 3 的参数/准确率点本就用 5 seeds + val 协议，若加“文本头 1e-4（82.05）”点需同时改 `plot_pareto_cross_dataset.py`。
- §3.4 的“baselines 的预算也用 val 选”已在 §4.1 给出对应数字（CoOp 20/40ep、Adapter 20/50ep）；数字来自 5 seeds 的选定预算，备选预算只有 3 seeds。
- 若补 text-tower LoRA 消融，§3.2 的“不适配文本塔”需要改成“默认不适配，附录给出对照”。
- 参考文献目前是手写条目（`## References`），投稿前需换成 BibTeX（`refs.bib`）并核对卷期页码。
- §5.1 的“两数诊断”目前在两个数据集上成立；第三个数据集（DTD 或 Stanford Cars）若不符，需把规则改写成以诊断量为准、粒度只作解释。
