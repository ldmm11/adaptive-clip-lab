# P1 Draft — When Does the Language Prior Help?

> 版本：2026-12-22（Abstract + §1–§5 初稿，供改写）
> 对应提纲：`reports/P1_paper_outline.md` §4.1–§4.4
> 数字与实现均来自 `experiments/results/*.csv`；提交前用 `python scripts/check_paper_numbers.py` 核对本文数字。

## Abstract

CLIP provides a zero-shot classifier for free, but how to adapt it with a handful of labelled images remains unsettled. We show that the benefit of the language-initialized classifier is a property of the dataset, not of CLIP. On CIFAR-100 a 16-shot linear probe (74.77%) stays below zero-shot CLIP (75.75%), and LoRA on the image tower with frozen text prototypes works best (81.30%, 82.05% with prototype tuning). On Flowers102 the ordering reverses: the probe reaches 92.26% against 70.40%, and a random task-specific head with the same LoRA reaches 96.61%, while a frozen text head falls to 91.42%, below the unadapted probe. DTD (47 texture classes) agrees in direction but not in magnitude: random head 73.59% against 71.06% for a frozen text head, yet prototype tuning reaches 72.79% and CLIP-Adapter ties LoRA (73.00%). A fourth dataset, Stanford Cars (196 model-year classes whose names are nearly duplicates), falls on the CIFAR-100 side: zero-shot already reaches 85.67%, above both the 16-shot probe (84.99%) and the 16-shot class means (84.35%), so the language classifier is the family to keep — but at that 1.3-point margin the frozen prototypes lose to a random head (87.68% vs 88.85%), and only prototypes tuned at $10^{-4}$ overtake it (90.11%). Visual LoRA beats the strongest baseline on CIFAR-100 and Flowers102 (+3.09, +2.82) but not on DTD, so it is a strong default, not a universal ingredient. We reduce the choice to a training-free diagnostic — zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features — that predicts the winner: on CIFAR-100 the two are tied (75.75 vs 75.18) and the class names should be kept, whereas on Flowers102 (70.40 vs 93.63) and DTD (50.85 vs 68.53) a task-specific head wins. The recommendation survives distribution shift: under clean training and corrupted deployment on CIFAR-100-C the frozen text head wins on all fifteen corruptions (+1.81 to +8.31, mean +3.98), though both heads lose more than half their clean accuracy.

## 1. Introduction

Contrastive vision-language models such as CLIP (Radford et al., 2021) come with a classifier that needs no training: for a dataset with classes $\{c_1,\dots,c_C\}$, the zero-shot rule compares an image embedding with the text embeddings of the class names, so the classifier weights are, literally, language. Once a few labelled images per class become available, two recipes dominate practice. The first keeps both encoders frozen and fits a small classifier on top, usually a linear probe on image features. The second keeps a small number of parameters trainable — prompt tokens, adapters, or low-rank updates — and either retains the language-derived classifier or replaces it, depending on the method.

The two recipes encode opposite assumptions about the value of the language prior. A linear probe assumes that 16 examples per class suffice to learn decision boundaries that beat the class-name prototypes. Prompt learning assumes the opposite: that the missing information is on the text side, which is why it freezes the image tower and learns context tokens instead. Both assumptions have empirical support, which is why the field has not settled the question.

We observe that the answer is not a property of CLIP but of the dataset. On CIFAR-100 with 16 shots per class, a linear probe on frozen features reaches 74.77% and loses 0.98 points to the zero-shot classifier (75.75%). Under the identical budget, the same probe on Flowers102 reaches 92.26% against 70.40% zero-shot, a gain of 21.9 points. The same amount of supervision is either insufficient to compete with the language prior or sufficient to beat it by a wide margin. Statements of the form "the language-initialized classifier helps" or "linear probes fail in the few-shot regime" are therefore each only half true, and the missing condition is what we study.

Our approach is narrow by design rather than novel in its components. We fix the adaptation method — low-rank updates (Hu et al., 2022) injected into the frozen CLIP image tower, a single well-understood way of moving the visual representation — and vary only the classifier: text prototypes kept frozen, text prototypes fine-tuned with a small learning rate, or a randomly initialized linear head trained from scratch. Holding the visual adaptation fixed converts the question "which adaptation method is best" into "which classifier matches this dataset", which controlled comparisons can answer.

With validation-selected epochs and five seeds, the resulting picture splits the datasets apart. Visual LoRA is a strong default: it beats the strongest non-LoRA baseline on CIFAR-100 (+3.09 over CLIP-Adapter) and on Flowers102 (+2.82). The classifier that unlocks it is dataset-specific. On coarse-grained CIFAR-100 the text head is best, and small-step tuning of the prototypes adds a further 0.75 points (82.05% ± 0.24). On fine-grained Flowers102 the frozen text head is 5.19 points *behind* a random head (91.42% vs 96.61%) and even falls below CoOp and CLIP-Adapter. Fine-grained adaptation does not merely need more of the language prior; it needs a decision rule that the language prior cannot supply. A third dataset of 47 texture classes (DTD) falls on the same side as Flowers102: 16-shot nearest class means on frozen features (68.53%) far outperform the class names (50.85%), and with visual LoRA a random head (73.59%) beats a frozen text head (71.06%). Its margin is smaller, though: prototype tuning recovers most of the gap (72.79%), and visual LoRA no longer beats CLIP-Adapter (73.00%). The head ordering follows the diagnostic in all four datasets, with one qualification at the boundary: on Stanford Cars the sign selects the language family, but the frozen prototypes still lose to a random head until they are tuned. The value of visual LoRA follows the diagnostic even less.

Our contributions are:

1. **A cross-dataset observation that reframes the problem.** A 16-shot linear probe is below zero-shot on CIFAR-100 (74.77 vs 75.75), stays below it on Stanford Cars (84.99 vs 85.67), and is far above it on Flowers102 (92.26 vs 70.40) and DTD (69.50 vs 50.85). The benefit of a language-initialized classifier is dataset-dependent and therefore cannot be reported as a general property of CLIP adaptation.
2. **Visual adaptation as a strong default, with a measured exception.** Visual LoRA improves on prompt learning and on feature adapters on CIFAR-100 and Flowers102, but only when it is paired with a suitable classifier; on DTD it ties CLIP-Adapter, so we report it as a strong default rather than a universal ingredient.
3. **Classifier choice as the decisive variable.** Coarse-grained tasks favour text prototypes (81.30 frozen, 82.05 with prototype tuning); fine-grained tasks favour a task-specific head (96.61), with the frozen text head 5.19 points behind and prototype tuning recovering only part of the gap. DTD reproduces the direction (random 73.59 vs frozen text 71.06) with a smaller margin (tuned text 72.79 ties the random head). Stanford Cars marks the limit of the rule: the diagnostic still selects the text family, but at a 1.3-point margin the frozen prototypes trail a random head (87.68 vs 88.85) until they are tuned at $10^{-4}$ (90.11). We report this as a conditional rule, not as a new best method.
4. **Diagnostics and a falsifiable criterion.** Injection site (MLP-dominated), rank versus scaling (the rank gain is largely the update magnitude $\alpha/r$), data efficiency, and the parameter–accuracy frontier, plus a training-free diagnostic — zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features — that separates the datasets (75.75 vs 75.18 on CIFAR-100; 85.67 vs 84.35 on Stanford Cars; 70.40 vs 93.63 on Flowers102; 50.85 vs 68.53 on DTD) and predicts which family of classifier will win.
5. **The recommendation is stable under distribution shift, but the model is not robust.** Trained on clean CIFAR-100 and evaluated on the fifteen CIFAR-100-C corruptions, the frozen text head keeps its advantage over the random head in every cell (+1.81 to +8.31, mean +3.98, against +1.87 on the clean test set), so the advice does not depend on scoring on the training distribution; both heads nevertheless lose more than half of their clean accuracy, which separates "choose the right classifier" from "the adapted model degrades gracefully".

Every comparison in §4 is run with five seeds, and we report standard deviations together with paired $t$-tests and bootstrap intervals over those seeds rather than a single number per method. The differences our argument rests on are larger than the seed-to-seed spread, and where they are not we say so instead of rounding in favour of the rule: on DTD the tuned text head ties the random head, and we report that as a tie. The consequence of five seeds for non-parametric testing is discussed in §4.8.

The rest of the paper is organized as follows. §2 positions the work with respect to prompt learning, visual adaptation, and parameter-efficient fine-tuning. §3 defines the adaptation and the three classifiers under a single objective. §4 reports the main comparison, the ablations, and the two diagnostics that motivate our hypotheses. §5 discusses when the language prior should be expected to help and what follows for practice.

## 2. Related Work

### 2.1 CLIP and zero-shot transfer

CLIP (Radford et al., 2021) trains an image and a text encoder with a contrastive objective on web-scale image–text pairs. At inference the text encoder turns class names, embedded in a prompt template, into a weight matrix, so that classification reduces to a cosine similarity between image and text embeddings scaled by a learned temperature. The same construction underlies the models we adapt here, and its accuracy depends on the prompt wording, which is why prompt engineering and prompt ensembling are standard preprocessing steps for zero-shot numbers. We keep the prompt fixed to a single template in all experiments and therefore treat the zero-shot classifier as a single reference point rather than as an optimized baseline.

### 2.2 Prompt learning

Prompt learning keeps both encoders frozen and learns the context around class names. CoOp (Zhou et al., 2022a) optimizes a set of context tokens with a few labelled images and shows large gains over hand-crafted prompts in the low-shot regime; CoCoOp (Zhou et al., 2022b) conditions the context on the image to improve transfer to unseen classes; MaPLe (Khattak et al., 2023) couples textual and visual prompts across layers. These methods locate the adaptation budget on the text side by construction. Our results are complementary: prompt learning is competitive on our coarse-grained dataset (76.02 vs 75.75 zero-shot) but stays 5.28 points below visual LoRA, and on the fine-grained dataset it does surpass the linear probe (92.79 vs 92.26) yet remains 3.82 points below visual LoRA, while a frozen text head on the same adapted features falls below both. That comparison is only meaningful because we hold the data splits, epoch selection, and evaluation fixed across methods.

### 2.3 Visual-side adaptation

A second line adapts the image side while leaving the text classifier in place. CLIP-Adapter (Gao et al., 2024) adds a bottleneck residual branch to the visual features; Tip-Adapter (Zhang et al., 2022) builds a non-parametric cache from the few-shot training set and combines it with the zero-shot logits; TPT (Shu et al., 2022) optimizes prompts at test time with entropy minimization; VPT (Jia et al., 2022) inserts learnable tokens into the vision transformer. These methods mostly retain the language-initialized classifier and vary how the features are corrected. Our study asks the orthogonal question: given a fixed visual adaptation, does retaining the language classifier help? The answer we find is that it depends on whether a 16-shot classifier on frozen features already beats the class names — a quantity that correlates with granularity but is not the same thing (§4.7), and one that is not visible when only one dataset is studied.

A separate line applies the same small-module philosophy to visual anomaly detection: WinCLIP scores sliding windows of patch tokens against normal and abnormal text prompts, AnomalyCLIP learns object-agnostic prompt embeddings, and AdaptCLIP (Gao et al., 2026) adds a visual adapter, a text adapter, and a prompt–query comparator on top of a frozen CLIP. Its ablations report that the text side contributes most to image-level scoring, the visual side to pixel-level segmentation, and that training the two alternately beats training them jointly. That setting differs from ours in task (normal-versus-abnormal scoring rather than multi-class classification), in supervision (training-free inference from a few normal images rather than 16 labelled examples per class), and in metric (AUROC/AUPR rather than accuracy), so we cite it to delimit scope rather than as a baseline; the joint-versus-alternate question it raises is one we test directly in §4.3.

### 2.4 Parameter-efficient fine-tuning

Low-rank adaptation (Hu et al., 2022) parameterizes a weight update as a product of two small matrices and initializes one factor at zero, so that training starts from the pretrained model. Adapters (Houlsby et al., 2019) insert bottleneck modules instead. Both are usually evaluated by the accuracy they reach with a fixed classification head, which conflates two choices: how much to adapt and how to classify. We separate them by fixing the adapter (visual LoRA, rank, injection site) and treating the head as the experimental variable, and we show that the second choice can move accuracy by several points in either direction.

### 2.5 Positioning

We do not introduce a new parameter-efficient family. We use one (visual LoRA), hold it fixed, and compare the three classifiers it can be paired with, across three datasets of different granularity, under a single protocol with validation-based model selection and five seeds. The contribution is the conditional statement this design supports — the language prior pays off when text prototypes already separate the classes, and it costs accuracy when they do not — together with the ablations that rule out the obvious alternative explanations (injection site, rank, update magnitude, head learning rate, epoch budget, training instability).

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

We keep every pretrained parameter of CLIP frozen and, by default, adapt only the visual tower with low-rank updates. For a frozen linear layer $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ we add a low-rank branch,

$$
W' = W + \frac{\alpha}{r} BA, \qquad
A \in \mathbb{R}^{r \times d_{\text{in}}}, \; B \in \mathbb{R}^{d_{\text{out}} \times r},
$$

with $A$ initialized from a Kaiming-uniform distribution and $B$ initialized to zero, so that $\Delta W = 0$ at the start of training and the adapted model initially reproduces the frozen one exactly.

We inject LoRA into the three linear projections of every Transformer block of the visual tower: the attention output projection (`out_proj`) and the two MLP projections (`c_fc`, `c_proj`). For ViT-B/32 this yields 36 adapted layers and, with $r=8$, $\alpha=16$, a total of 884,736 trainable parameters (about 0.58% of the visual tower). Figure 1 summarizes the full pipeline. In the main experiments we adapt only the visual tower: the research question concerns where to put the adaptation budget, and keeping the text side frozen isolates the effect of visual adaptation. §4.3 reports the complementary control, in which the same low-rank budget is placed on the text tower instead, or split between the two towers.

![Figure 1](figures/fig1_method.png)

**Figure 1: Pipeline.** (a) Only the visual tower is adapted: a low-rank branch is added to the attention output projection and to the two MLP projections of every Transformer block (36 layers, 884,736 parameters at $r=8$), and the adapted features are L2-normalized. (b) Two classifiers act on the same features — a cosine classifier whose weights are the text prototypes of the frozen text tower, optionally fine-tuned with $\eta_{\text{head}} \in \{10^{-4}, 10^{-2}\}$, and a randomly initialized linear classifier trained from scratch. (c) Both are trained with the same cross-entropy objective; the validation split selects the epoch and the test set is evaluated once. Grey denotes frozen CLIP weights and orange denotes the trainable parameters, so the only difference between the two branches is the classifier. Artifacts: `scripts/plot_fig1.py`, `reports/figures/fig1_method.png` (`.pdf`).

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

**Task-specific linear head.** We replace the prototypes with a randomly initialized linear layer $W_{\text{cls}} \in \mathbb{R}^{C \times 512}$ and train it jointly with LoRA. This head has no language prior and must learn the decision boundaries from the $16C$ training examples only; it has 51,300 parameters for $C=100$, 52,326 for $C=102$ and 24,111 for $C=47$ (DTD).

Both variants are trained with the same objective,

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\ell_{y_i}(\tilde{\mathbf{x}}_i))}{\sum_{k=1}^{C}\exp(\ell_k(\tilde{\mathbf{x}}_i))},
$$

and differ only in the parameterization and initialization of the classifier.

### 3.4 Training and model selection

We train with AdamW (weight decay $10^{-4}$), batch size 32, and at most 10 epochs; LoRA uses $\eta_{\text{LoRA}}=10^{-4}$ and a trainable head uses $\eta_{\text{head}} \in \{10^{-4}, 10^{-2}\}$ as indicated. Images are encoded with the frozen preprocessing and features are L2-normalized before the classifier, so the text head and the linear head see exactly the same representation.

After every epoch we evaluate top-1 accuracy on the held-out validation split and keep the parameters (LoRA matrices and classifier) of the best epoch. The test set is never used for selection: it is evaluated exactly once, with the snapshot chosen on validation. This protocol is used for every method and every ablation, including the prompt-learning and adapter baselines, and the epoch budget of those baselines is also selected on validation.

We report top-1 and top-5 accuracy averaged over five seeds (0–4). Because the same seeds and splits are used for all methods, we compare methods with paired tests: a paired $t$-test over seeds together with a bootstrap 95% confidence interval of the mean difference (20,000 resamples). With five seeds the smallest attainable $p$-value of a non-parametric test is $2/2^{5}=0.0625$, so we rely on the paired $t$-test and the bootstrap interval as the primary evidence and report this limitation explicitly. Per-seed numbers for every method of Table 1 are listed in Appendix A, so the variance behind each mean is visible rather than summarised away.

### 3.5 Summary of the design space

The method has three design axes, each studied by holding the others fixed:

1. **Where to adapt**: `out_proj` only, MLP only, or both (36 layers).
2. **How much capacity**: rank $r \in \{2,4,8,16\}$ with $\alpha = 2r$, and the scaling $\alpha/r$ at fixed $r$.
3. **How to classify**: frozen text prototypes, fine-tuned text prototypes, or a randomly initialized linear head.

The same recipe is applied to a coarse-grained dataset (CIFAR-100), a fine-grained one (Flowers102) and a texture dataset (DTD) to test whether the conclusions transfer across granularity.

---

## 4. Experiments

### 4.1 Setup

**Datasets.** We use four benchmarks of different granularity: a coarse-grained object dataset, a fine-grained flower dataset, a texture dataset and a car dataset whose class names encode make, model and year.

- **CIFAR-100** (Krizhevsky, 2009): 100 classes, 50,000 training and 10,000 test images. The 16-shot training set has 1,600 images; we hold out another 16 images per class (1,600) for validation.
- **Flowers102** (Nilsback and Zisserman, 2008): 102 classes. We take the official train+val split as the training pool (2,040 images, 20 per class) and the official test split (6,149 images) as the test set. The 16-shot training set has 1,632 images; validation uses 4 images per class (408).
- **DTD** (Cimpoi et al., 2014): 47 texture classes. We take the official train+val split as the training pool (3,760 images, 80 per class) and the official test split (1,880 images, 40 per class) as the test set. The 16-shot training set has 752 images; validation uses 16 images per class (752). Its class names are adjectives (*banded*, *polka-dotted*, …), so the standard prompt is grammatically awkward; §4.7 reports a template-sensitivity check.
- **Stanford Cars** (Krause et al., 2013): 196 car classes labelled by make, model and year. The official train split (8,144 images, 24–68 per class) is the training pool and the official test split (8,041 images) the test set. The 16-shot training set has 3,136 images and validation 16 images per class for 191 of the 196 classes; the five classes with fewer than 32 training images contribute 8–15 validation images instead, so `few_shot_split_indices` clamps them. This is the only dataset where we deviate from the 16 + 16 split, and only for 2.6% of the classes.

**Backbone and preprocessing.** CLIP ViT-B/32 with frozen weights, images resized to 224×224 with the official preprocessing. Image features are L2-normalized before the classifier; the logit scale is fixed at $s=100$. All runs fit on a single 8 GB consumer GPU (NVIDIA RTX 4070 Laptop) with PyTorch and open_clip.

**Protocol.** 16 shots per class, at most 10 epochs, batch size 32, AdamW with weight decay $10^{-4}$, LoRA learning rate $10^{-4}$, head learning rate $10^{-2}$ (or $10^{-4}$ where stated). The epoch is selected on validation, and the test set is evaluated once with the selected snapshot. All methods, all ablations and the data-efficiency sweep of §4.6 use this protocol; no number reported in this section comes from a different budget or from test-set model selection.

**Baselines.**

- *Zero-shot CLIP* with the prompt "a photo of a {class}."
- *Linear probe* on frozen CLIP features, trained on the same 16-shot split.
- *CoOp* with 16 context tokens, 20 epochs (CIFAR-100) and 40 epochs (Flowers102 and DTD), budget selected on validation.
- *CLIP-Adapter* with a bottleneck of 4 and residual ratio 0.2, 20 epochs (CIFAR-100) and 50 epochs (Flowers102 and DTD), budget selected on validation.

**Metrics and statistics.** Top-1 and top-5 accuracy, number of trainable parameters, and accuracy as a function of the parameter budget. All results are averaged over 5 seeds (0–4). Because seeds and splits are shared, we compare methods with paired tests over seeds: a paired $t$-test plus a bootstrap 95% CI of the mean difference (20,000 resamples). With 5 seeds the smallest attainable $p$-value of a sign-flip test is 0.0625, so we treat the $t$-test and bootstrap interval as primary evidence.

### 4.2 Main results

Table 1: main results under the unified protocol.

| Method | CIFAR-100 Top-1 | CIFAR-100 Top-5 | Flowers102 Top-1 | Flowers102 Top-5 | DTD Top-1 | DTD Top-5 | Stanford Cars Top-1 | Stanford Cars Top-5 | Trainable params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot | 75.75 | 93.78 | 70.40 | 85.51 | 50.85 | 80.96 | 85.67 | 99.10 | 0 |
| Linear probe | 74.77 ± 0.27 | 94.21 | 92.26 ± 0.11 | 98.13 | 69.50 ± 0.62 | 92.38 | 84.99 ± 0.32 | 98.85 | 51,300 / 52,326 / 24,111 / 100,548 |
| CoOp | 76.02 ± 0.80 | 94.44 | 92.79 ± 0.48 | 99.12 | 69.33 ± 0.77 | 92.89 | 88.33 ± 0.14 | 99.22 | 8,192 |
| CLIP-Adapter | 78.21 ± 0.27 | 94.97 | 93.79 ± 0.13 | 99.26 | 73.00 ± 0.92 | 94.04 | 88.21 ± 0.27 | 98.99 | 131,712 |
| LoRA + text head (frozen) | 81.30 ± 0.13 | 96.60 | 91.42 ± 0.33 | 98.57 | 71.06 ± 0.86 | 93.16 | 87.68 ± 0.27 | 99.02 | 884,736 |
| LoRA + text head ($\eta=10^{-4}$) | **82.05 ± 0.24** | **96.83** | 93.62 ± 0.17 | 99.17 | 72.79 ± 0.85 | 94.20 | **90.11 ± 0.37** | **99.28** | 936,036 / 937,062 / 908,847 / 985,284 |
| LoRA + linear head (random) | 79.43 ± 0.23 | 95.79 | **96.61 ± 0.19** | **99.65** | **73.59 ± 1.09** | **94.42** | 88.85 ± 0.55 | 98.82 | 936,036 / 937,062 / 908,847 / 985,284 |

*Trainable parameters are listed in the order CIFAR-100 / Flowers102 / DTD / Stanford Cars; the three LoRA rows share the same 884,736 visual parameters and differ only in the classifier and in whether the text prototypes receive gradients. All entries are Top-1 and Top-5 accuracy in percent; bold marks the best method per dataset.*

Observations:

1. **The datasets disagree on the classifier.** On CIFAR-100 the text-initialized head is better than the random head by 1.87 points (81.30 vs 79.43, paired $p=0.0002$); small-step tuning of the prototypes adds another 0.75 (82.05, $p=0.0017$). On Flowers102 the ordering reverses: the random head reaches 96.61, which is 5.19 points above the frozen text head and 2.99 above the tuned text head at $\eta=10^{-4}$ (1.35 at $\eta=10^{-2}$; $p<0.001$ throughout). DTD follows Flowers102 in direction but not in magnitude: the random head (73.59) is 2.52 points above the frozen text head (71.06, $p=0.027$), while the tuned text head (72.79) is statistically tied with the random head (+0.80, $p=0.26$). Stanford Cars is the intermediate case that keeps the text family: the random head is 1.17 points above the frozen text head ($p=0.0033$), yet tuning the prototypes at $\eta=10^{-4}$ moves 2.43 points up ($p<0.001$) and overtakes the random head by 1.26 ($p=0.0047$), with every seed agreeing in both comparisons.
2. **Visual LoRA is a strong default, not a universal ingredient.** It beats the strongest baseline on CIFAR-100 (+3.09 over CLIP-Adapter with the frozen text head, 81.30 vs 78.21, bootstrap CI [+2.94, +3.23]; +3.84 with the tuned text head) and on Flowers102 (+2.82, 96.61 vs 93.79, CI [+2.69, +2.94]). On DTD it does not: LoRA with a random head (73.59) ties CLIP-Adapter (73.00, difference +0.59, $p=0.47$), and LoRA with a frozen text head (71.06) is 1.94 points *below* CLIP-Adapter ($p=0.009$). Stanford Cars reproduces the pattern with the same caveat as the head ordering: LoRA with the tuned text head (90.11) is 1.78 points above the strongest baseline (CoOp, 88.33), whereas LoRA with the frozen text head (87.68) is 0.65 points below it.
3. **Linear probe beats zero-shot on Flowers102 and DTD but not on CIFAR-100 or Stanford Cars.** 92.26 vs 70.40 on Flowers102, 69.50 vs 50.85 on DTD (+18.65), 74.77 vs 75.75 on CIFAR-100, 84.99 vs 85.67 on Stanford Cars. This is the first sign that the value of the language prior is dataset-dependent: on coarse classes the text prototypes already separate the classes well, and 1,600 examples are not enough to learn a better linear boundary; on fine-grained or texture classes the prototypes are weak and a task-specific boundary helps a lot. Cars shows that granularity alone does not decide the side: it is fine-grained in the usual sense (196 models), yet its names carry make, model and year, so the text prior is strong instead of weak.
4. **Longer training matters for the baselines too.** Under the earlier fixed budget, CoOp and CLIP-Adapter were 2.18 and 1.11 points lower on Flowers102; the gap between LoRA and the baselines shrinks once the baselines also get validation-selected budgets. On DTD the validation-selected budgets are 40 epochs for CoOp (69.33) and 50 for CLIP-Adapter (73.00). On Stanford Cars both baselines select the shorter budget (20 epochs: 88.33 for CoOp, 88.21 for CLIP-Adapter), and the longer budgets are slightly worse on validation (88.16 and 87.82), so the comparison is not penalised by a thin baseline.

### 4.3 Where to adapt

Table 2a: insertion positions (CIFAR-100, 5 seeds, val selected).

| Variant | Trainable params | Top-1 | Δ vs both |
|---|---:|---:|---:|
| `out_proj` only | 147,456 | 79.77 ± 0.68 | −1.53 |
| MLP only (`c_fc`, `c_proj`) | 737,280 | 81.10 ± 0.09 | −0.21 ($p=0.028$) |
| both | 884,736 | **81.30 ± 0.13** | — |

Table 2a shows that the MLP projections carry most of the gain: adapting only `c_fc`/`c_proj` recovers 81.10 of 81.30 at 83% of the parameters, while adapting only the attention output projection gives 79.77. The two sets are complementary but not additive in equal parts — the extra 147k parameters of `out_proj` buy 0.21 points, which is statistically detectable but small. For a tight budget, MLP-only is a reasonable compromise.

Table 2b: which tower is adapted (16 shots, 5 seeds, val selected). The classifier is the frozen text prototype in all four arms, recomputed from the text encoder at every step, so no head is trained and the only difference is which tower receives the low-rank update and on what schedule.

| Adapted tower | Trainable params | CIFAR-100 | Flowers102 | DTD |
|---|---:|---:|---:|---:|
| image only | 884,736 | **81.30 ± 0.13** | 91.42 ± 0.33 | 71.06 ± 0.86 |
| text only | 589,824 | 78.04 ± 0.34 | 95.03 ± 0.22 | 73.24 ± 0.87 |
| both, joint (10 epochs) | 1,474,560 | 81.70 ± 0.24 | **95.09 ± 0.33** | **73.91 ± 0.61** |
| both, alternating 5 + 5 (10 epochs) | 1,474,560 | 81.41 ± 0.26 | 92.75 ± 0.26 | 71.38 ± 0.79 |

Table 2b shifts the same question to the other side of the model. The answer is dataset-dependent and mirrors the main result. On CIFAR-100, adapting only the text tower loses 3.26 points to adapting only the image tower (78.04 against 81.30, paired $p<0.001$): on coarse classes the class-name prototypes are already close to what 1,600 images can support, and moving them does not add the information the budget is missing. On Flowers102 and DTD the ranking flips — text-only adaptation reaches 95.03 and 73.24, which is 3.61 and 2.18 points above the visual-only counterpart (paired $p<0.001$ and $p=0.009$). Adapting both towers adds only 0.40, 0.06 and 0.67 points over the better single tower on CIFAR-100, Flowers102 and DTD respectively; the first is detectable under paired tests ($p=0.004$) but the other two are not ($p=0.64$ and $p=0.060$), so at this budget the two towers behave as close substitutes rather than as additive sources of gain. The practical reading is the one Table 1 already suggested from the other direction: on fine-grained and texture data the language side is worth adapting, on coarse data it is not. These runs use a single untuned setting for the text tower ($r=8$, $\alpha=16$, $\eta=10^{-4}$), so they are a reference point rather than the best that text-side adaptation can do. Figure B2 in Appendix B shows the validation curves behind each row.

Table 2c: joint versus alternating schedules at a matched total budget of 20 epochs (16 shots, 5 seeds, val selected). Both arms adapt both towers; in the alternating arm the visual stage runs for ten epochs and the text stage for the next ten, so each tower receives as many epochs as in the joint arm.

| Schedule (20 epochs total) | CIFAR-100 | Flowers102 |
|---|---:|---:|
| joint, both towers on every batch | **81.79 ± 0.14** | **95.29 ± 0.29** |
| alternating, 10 visual + 10 text | 81.38 ± 0.17 | 92.89 ± 0.28 |

Table 2b also bears on a claim from the visual-anomaly literature. AdaptCLIP (Gao et al., 2026) reports that adapting the text and image sides alternately beats training them jointly. Under our protocol the ordering is the reverse. At a total budget of ten epochs, five visual epochs followed by five text epochs reach 81.41 ± 0.26 on CIFAR-100, 92.75 ± 0.26 on Flowers102 and 71.38 ± 0.79 on DTD, against 81.70 ± 0.24, 95.09 ± 0.33 and 73.91 ± 0.61 for the joint schedule (paired $p=0.011$, $p=0.0002$ and $p=0.0034$). One confound is that the text tower then receives only five epochs, while on Flowers102 it needs seven to ten to peak. Repeating the comparison with twenty epochs in total, so that each tower receives ten, does not change the outcome (Table 2c): 81.38 ± 0.17 against 81.79 ± 0.14 on CIFAR-100 (paired $p=0.0008$) and 92.89 ± 0.28 against 95.29 ± 0.29 on Flowers102 (paired $p=0.0001$). We therefore report the joint-versus-alternate question as open: at 16-shot budgets the two schedules do differ, but not in the direction reported for anomaly detection. Figure B3 in Appendix B shows the curves behind Table 2c, and they indicate why. The visual stage of the alternating arm reaches about 100% training accuracy by its sixth epoch, and the text stage that follows adds only 1.37 validation points on Flowers102 and 0.02 on CIFAR-100 between epochs 11 and 20, whereas the joint schedule keeps both sides on every batch and never commits to a visual representation that was fitted to saturation. The anomaly-detection setting trains on far more data and lacks the fine-grained text supervision that makes joint training overfit here, so the two results need not conflict; what we can say from our data is that alternation is not the better schedule at this budget.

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
| text, $\eta=10^{-2}$ | 51,300 | 95.26 ± 0.42 | −1.35 ($p=0.0014$) |
| text, $\eta=10^{-4}$ | 51,300 | 93.62 ± 0.17 | −2.99 ($p<0.001$) |
| text, frozen | 0 | 91.42 ± 0.33 | −5.19 ($p<0.001$) |

Table 4c: DTD classifier variants (5 seeds, val selected).

| Head | Trainable params | Top-1 | Δ vs frozen text |
|---|---:|---:|---:|
| text, frozen | 0 | 71.06 ± 0.86 | — |
| text, $\eta=10^{-4}$ | 24,111 | 72.79 ± 0.85 | +1.73 ($p=0.0027$) |
| text, $\eta=10^{-2}$ | 24,111 | 71.34 ± 0.83 | +0.28 (n.s.) |
| random linear | 24,111 | **73.59 ± 1.09** | +2.52 ($p=0.027$) |

Table 4d: Stanford Cars classifier variants (5 seeds, val selected).

| Head | Trainable params | Top-1 | Δ vs frozen text |
|---|---:|---:|---:|
| text, frozen | 0 | 87.68 ± 0.27 | — |
| text, $\eta=10^{-4}$ | 100,548 | **90.11 ± 0.37** | +2.43 ($p<0.001$) |
| text, $\eta=10^{-2}$ | 100,548 | 85.59 ± 0.36 | −2.09 ($p=0.0003$) |
| random linear | 100,548 | 88.85 ± 0.55 | +1.17 ($p=0.0033$) |

Five findings.

**The language prior is worth +1.87 on CIFAR-100, at zero parameter cost.** Freezing the text head already beats the random head; the gap is stable across seeds (79.19–79.81 vs 81.14–81.43).

**"Frozen" is not the whole story on CIFAR-100.** Tuning the prototypes with $\eta=10^{-4}$ improves all five seeds (+0.75, $p=0.0017$), so the best CIFAR-100 configuration is neither fully frozen nor fully trained. The learning rate is a switch rather than a knob: at $\eta=10^{-2}$ the head degrades to 77.57, below the random head, because the prototypes are pulled away from the zero-shot solution faster than the LoRA features can follow.

**On Flowers102 the text head is not unstable, it is limited.** The three text-head variants are tightly concentrated (91.42 ± 0.33, 93.62 ± 0.17 and 95.26 ± 0.42), and in the validation curves the gap to the random head is present from the early epochs rather than appearing only at convergence. Tuning the prototypes with $\eta=10^{-4}$ recovers 2.20 points but still lands 2.99 points below the random head and only ties CLIP-Adapter (93.79 vs 93.62, $p=0.082$); a tenfold larger rate recovers a further 1.64 points ($p=0.0004$) and passes CLIP-Adapter, yet remains 1.35 points below the random head ($p=0.0014$). The larger rate does not degrade the head here, so the collapse at $\eta=10^{-2}$ on CIFAR-100 is a property of the coarse-grained setting rather than of prototype tuning. The bottleneck is therefore the capacity/separability of the text prototypes for fine-grained classes, not training instability.

**DTD is an intermediate case: the frozen text head loses, but prototype tuning reaches parity.** The ordering of Table 4c matches Flowers102 — the random head is 2.52 points above the frozen text head ($p=0.027$), and the frozen text head is 1.94 points below CLIP-Adapter ($p=0.009$) — yet the margin is smaller: tuning the prototypes with $\eta=10^{-4}$ gains 1.73 points, ties the random head (+0.80, $p=0.26$) and ties CLIP-Adapter (72.79 vs 73.00, difference −0.21, $p=0.71$), and $\eta=10^{-2}$ neither helps nor collapses (71.34, n.s.). Two observations from CIFAR-100 therefore do not generalise to DTD: the learning-rate "switch" that degrades the CIFAR-100 text head at $10^{-2}$ is absent, and the tuned text head is not left behind by the random head. What does generalise is the direction: whenever 16-shot class means beat the class names by a wide margin (§4.7), the frozen text head is the wrong classifier.

**Stanford Cars is the near-tie case, and it narrows the claim to "family" rather than "frozen head".** The dataset has 196 model-year classes whose names sit close together in text space (30.6% of classes have a nearest neighbour above 0.9, against 2.0% on CIFAR-100), and zero-shot already reaches 85.67 — above the 16-shot linear probe (84.99) and above the 16-shot class means (84.35). The diagnostic sign therefore points at the language classifier, as on CIFAR-100, and the frozen text head does improve on both (87.68). But it is 1.17 points *below* the random head ($p=0.0033$, every seed), and tuning the prototypes at $\eta=10^{-4}$ both recovers that and overtakes the random head (90.11, +1.26, $p=0.0047$, every seed). Two consequences. The learning-rate switch of CIFAR-100 reappears (85.59 at $\eta=10^{-2}$, 2.09 below the frozen head, $p=0.0003$), so it is not a CIFAR-100 artefact. And a small diagnostic margin selects the language family without selecting its frozen form: when the margin is under roughly two points, the prototypes have to be re-fitted to the adapted features, because the visual LoRA moves them away from where the text tower put them.

### 4.6 Data efficiency and parameter budget

Figure 2 (data efficiency, CIFAR-100) reports top-1 as a function of shots per class under the same protocol as Table 1: 1 → 76.91 ± 0.55, 2 → 77.83 ± 0.57, 4 → 78.60 ± 0.51, 8 → 79.75 ± 0.36, 16 → 81.30 ± 0.13. A single shot already exceeds zero-shot (75.75) by 1.16 points, each doubling of the shot budget buys between 0.8 and 1.6 points, and the curve is still rising at 16 shots, so the 16-shot operating point of the previous sections is not a saturation point. The validation-selected epoch was the last one (10) in all 25 runs, so within this budget the model does not overfit even at 16 shots. The span between 1 and 16 shots (+4.39) is larger than the span between the worst and the best classifier on CIFAR-100 (+2.62 from the random head to the tuned text head), which is why we fix the shot budget everywhere else and vary only the classifier.

![Figure 2](figures/data_efficiency.png)

**Figure 2: Data efficiency on CIFAR-100 under the unified protocol.** Top-1 accuracy as a function of shots per class, averaged over five seeds with the standard deviations shown; the dashed line is the zero-shot classifier, which uses no training images at all. Every run uses the same validation-based epoch selection as Table 1, and the selected epoch is the last one in all runs, so the curve measures the effect of the shot budget rather than of early stopping. The curve is still rising at 16 shots, and the span it covers is larger than the span between the best and the worst classifier at 16 shots. Artifacts: `scripts/plot_data_efficiency.py`, `experiments/results/shots_val.csv`, `reports/figures/data_efficiency.png` (`.pdf`).

Figure 3 (parameter–accuracy Pareto) places all methods from the three datasets on the same axes. On CIFAR-100, zero-shot (0 params, 75.75) dominates the 16-shot linear probe (51,300, 74.77); CoOp (8,192, 76.02) and CLIP-Adapter (131,712, 78.21) improve the frontier, and LoRA configurations extend it up to 1.77M parameters. On Flowers102 the frontier is completely different: the linear probe (51,300, 92.26) is already far above zero-shot, and LoRA with a random head (936k, 96.61) is the best point, with the text-head variants below the adapter and CoOp points at similar budgets. On DTD the frontier is compressed: the linear probe (69.50) is far above zero-shot (50.85), CoOp (69.33) sits next to it, CLIP-Adapter (73.00) is the best point among the non-LoRA methods, and LoRA with a random head (73.59) only ties it, while the frozen text head (71.06) falls below the adapter despite 6.7 times its parameter count. Parameter efficiency alone therefore does not identify a winning method; the classifier head does, and the advantage of visual LoRA over a cheap feature adapter is dataset-dependent.

![Figure 3](figures/pareto_cross_dataset.png)

**Figure 3: Parameter–accuracy frontier, one panel per dataset.** Horizontal axis: number of trainable parameters on a logarithmic scale; vertical axis: Top-1 accuracy, with the range chosen per panel so that differences within a dataset stay visible. Zero-shot CLIP has no trainable parameters and is therefore drawn as a horizontal dashed line instead of a point at the left edge. Each marker is one method at its validation-selected budget. On CIFAR-100 the frontier moves up and to the right with the adaptation budget; on Flowers102 the linear probe already sits far above zero-shot and LoRA with a random head is the best point, with the frozen text head below both the adapter and CoOp at a larger parameter count; on DTD the frontier is compressed, and a cheap feature adapter matches visual LoRA. Artifacts: `scripts/plot_pareto_cross_dataset.py`, `reports/figures/pareto_cross_dataset.png` (`.pdf`).

### 4.7 When does the language prior help?

Combining Tables 1 and 4a–4c, the benefit of a language-initialized classifier is not a property of CLIP but of the task. The obvious explanation is that fine-grained class names are closer in text space, but that explanation is testable without training, and it fails.

Table 5: text prototypes versus 16-shot image prototypes (frozen CLIP features, 5 seeds).

| Dataset | Text NN sim | Image NN sim | Zero-shot (text) | NCM (16-shot means) | Δ |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 0.840 | 0.881 | 75.75 | 75.18 ± 0.34 | −0.57 |
| Flowers102 | 0.770 | 0.900 | 70.40 | 93.63 ± 0.11 | **+23.23** |
| DTD | 0.801 | 0.864 | 50.85 | 68.53 ± 0.45 | **+17.68** |
| Stanford Cars | 0.843 | 0.864 | 85.67 | 84.35 ± 0.26 | −1.32 |

The text NN similarity is the mean cosine similarity between each class name and its closest other class name; the image NN similarity is the same quantity computed on class means of the frozen image features (Table 5, `text_separability` / `prototype_alignment` artifacts).

1. **Text crowding is not the explanation.** Class names are *less* crowded on Flowers102 (0.770) than on CIFAR-100 (0.840), and only 7.8% of the Flowers102 classes have a near-duplicate name above 0.9 against 2.0% for CIFAR-100; DTD sits in between (0.801, 4.3% above 0.9) yet behaves like Flowers102. Stanford Cars pushes the same test to its extreme: 30.6% of its names have a near-duplicate above 0.9 ("Dodge Caliber Wagon 2012" against "Dodge Caliber Wagon 2007") and the mean nearest-neighbour similarity is 0.843, indistinguishable from CIFAR-100 — yet the text prototypes still win there. The names are not uniformly closer to each other where the text head fails; the cry of "the text prototypes collide" does not survive the measurement.

2. **What separates the datasets is whether 16 examples beat the class names.** A nearest-class-mean classifier built from the same 16 training images reaches 75.18 on CIFAR-100, i.e. 0.57 points *below* the text prototypes, 93.63 on Flowers102 (+23.23), 68.53 on DTD (+17.68) and 84.35 on Stanford Cars (−1.32). On CIFAR-100, 16 images per class cannot build a classifier that beats the class names, so the language prior is the best classifier available; on Flowers102 and DTD the frozen features already support a much better classifier and the language prior discards it. Cars is the near tie that separates the two regimes by only 1.3 points, and it is the case where the rule is most fragile.
3. **This predicts the ranking of heads.** On CIFAR-100 a text head starts at a classifier as good as anything 16 shots can build, and adapting the features towards the prototypes improves it (81.30). On Flowers102 the same initialization pulls the features towards directions that encode the wrong distinctions, and the random head wins (96.61) because the data supports a decision rule that the names cannot express. DTD follows the same logic with a smaller margin: the random head beats the frozen text head (73.59 vs 71.06), and the tuned text head reaches parity (72.79) rather than overtaking it. Stanford Cars shows where the prediction stops being sharp: the negative sign correctly selects the language family — every text-head variant except the collapsing one beats both the linear probe and zero-shot — but the frozen prototypes are not enough at a 1.32-point margin, since the random head beats them by 1.17 points and only the tuned prototypes win outright (90.11).
4. **Two mechanisms remain open.** Capacity of the decision rule (51,300 free parameters versus zero) and the interaction with visual adaptation are not separated by our experiments: both predict the observed ordering on Flowers102, and the fact that tuned prototypes stay 1.35 points below the random head even at the larger learning rate (95.26 vs 96.61) is consistent with either. DTD adds a hint: there the tuned text head ties the random head, so once the prototypes are allowed to move, the data-specific directions can be learned on the text side as well — the frozen prior, not the language classifier per se, is what loses.
5. **The diagnostic is not an artefact of one prompt.** All numbers above use the single template "a photo of a {class}.". On the same frozen features, a seven-template generic ensemble gives 76.11 on CIFAR-100 (+0.36), 70.95 on Flowers102 (+0.55) and 52.77 on DTD (+1.92); the best dataset-specific template gives 71.85 on Flowers102 (+1.45) and 55.80 on DTD (+4.95, "a {class} texture.", as the DTD names are adjectives). The sign of the diagnostic is unchanged under the best template for each dataset: NCM minus zero-shot is −0.93 on CIFAR-100 (75.18 vs 76.11), +21.78 on Flowers102 (93.63 vs 71.85) and +12.73 on DTD (68.53 vs 55.80).

Points 1–3 are measured on three datasets. DTD also tests the granularity reading directly: it is neither coarse objects nor fine-grained species but a texture vocabulary, and its position on the diagnostic (+17.68) is what places it with Flowers102 — its head ordering follows the diagnostic rather than the label "fine-grained".

6. **The diagnostic needs about four images per class, not sixteen.** Repeating the nearest-class-mean classifier with 1, 2, 4, 8 and 16 training images per class (same seeds) gives $\Delta$ = −32.88 / −20.47 / −10.82 / −4.45 / −0.57 on CIFAR-100, −2.20 / +11.82 / +19.09 / +21.73 / +23.23 on Flowers102, −11.45 / +1.04 / +10.54 / +14.94 / +17.68 on DTD and −39.89 / −24.93 / −13.27 / −5.57 / −1.33 on Stanford Cars (Figure 4, left). With one image per class the sign is negative on average on all four datasets, in every seed on CIFAR-100, DTD and Cars and in four of five seeds on Flowers102, so a single image cannot tell the regimes apart. At two images Flowers102 is already positive, DTD is borderline (+1.04, one seed of five negative) and CIFAR-100 is still far negative. From four images per class onward the sign is the same in every seed on all four datasets (DTD between +8.19 and +12.02, Flowers102 between +18.10 and +19.94, CIFAR-100 between −11.84 and −10.01, Cars between −15.10 and −11.42), and the 16-shot row reproduces Table 5. A logistic-regression linear probe on the same splits gives the same picture (Figure 4, right): its $\Delta$ is −29.93 / −20.89 / −13.09 / −6.34 / −0.60 on CIFAR-100, −1.41 / +8.11 / +13.81 / +18.22 / +21.93 on Flowers102, −9.42 / +0.26 / +7.82 / +14.06 / +18.10 on DTD and −38.32 / −26.91 / −15.93 / −6.97 / −0.47 on Cars. The sign agrees with the nearest-class-mean sign at every shot count and dataset, and from four images onward it is the same in every seed for the probe as well (DTD between +5.21 and +9.47, Flowers102 between +13.25 and +14.15, CIFAR-100 between −14.08 and −11.69, Cars between −17.30 and −14.72), with one exception worth naming: at sixteen images one Cars seed puts the probe at +0.14, i.e. within a fifth of a point of zero, which is why we read the diagnostic as a sign rule rather than as a magnitude estimate. A diagnostic that needs a quarter of the adaptation budget is still training-free and cheap; it does need more than one example per class, and it does not depend on which of the two 16-shot classifiers is used.

![Figure 4](figures/diagnostic_shots.png)

**Figure 4: Sign of the diagnostic versus shots per class.** Left: nearest-class-mean classifier built from the training images of each budget; right: a logistic-regression linear probe fitted on the same splits. Horizontal axis: training images per class on a logarithmic scale; vertical axis: diagnostic minus zero-shot in top-1 points on frozen features, averaged over five seeds with standard deviations; the dashed line is zero. In both panels the mean is negative on all four datasets at one image per class; from four images onward the datasets separate and every seed has the same sign, the single exception being one Cars seed whose probe diagnostic sits at +0.14 with sixteen images. Artifact: `diagnostic_shots` (`experiments/results/diagnostic_shots.csv` and `diagnostic_shots_cars.csv`, `reports/figures/diagnostic_shots.png`).

### 4.7.1 Per-class anatomy

The aggregate numbers of Table 5 could still be produced by a handful of catastrophically mis-named classes. We therefore repeat the test per class, with class-equal averaging so that frequent classes do not dominate. For every class we compute the zero-shot accuracy of its name, the accuracy of the nearest-class-mean classifier built from the same 16 training images, and the cosine similarity between the name and its closest other class name; Figure 5 plots the difference $\Delta = \text{NCM} - \text{zero-shot}$ against that similarity.

Two facts emerge. First, the gain from replacing a name with 16 class means is uncorrelated with how similar the name is to its closest neighbour: Spearman $\rho = 0.036$ on CIFAR-100 ($p=0.72$), $0.067$ on Flowers102 ($p=0.50$) and −0.014 on DTD ($p=0.93$). Second, the failure on Flowers102 and DTD is broad rather than localised. The 11 classes with the most similar names gain the most (+49.53 on average), which is consistent with near-duplicate names such as *english marigold* / *marigold*, but the remaining 91 classes still gain +22.38 — the name-based classifier is beaten almost everywhere, not only where two names collide. On DTD the same split gives +22.58 for the 6 most similar names and +16.96 for the remaining 41. On CIFAR-100 it gives +1.27 for the 11 most similar names and −0.80 for the rest, so the datasets differ in sign and magnitude, not merely in the tail.

A third nuance is skew. The gain is shared by the majority of classes — $\Delta>0$ for 63.7% of Flowers102 classes and 70.2% of DTD classes, against 42.0% on CIFAR-100 — but its size is uneven: the median class gains −1.60 on CIFAR-100, +6.04 on Flowers102 and +11.00 on DTD against means of −0.57, +25.30 and +17.68, and the largest gains (up to +100.0) belong to classes whose names score near zero zero-shot accuracy (*silverbush*, *tree mallow*, *pelargonium*, *prince of wales feathers*). Class means beat the names for most classes; they beat them by a lot where the names fail hardest.

![Figure 5](figures/error_anatomy.png)

**Figure 5: Per-class effect of replacing the class name with 16 class means.** Each point is one class. The horizontal axis is the cosine similarity between the class name and its closest other class name in CLIP text space; the vertical axis is the per-class difference $\Delta = \text{NCM} - \text{zero-shot}$ in top-1 accuracy, averaged over five seeds with class-equal weighting. One panel per dataset. All three clouds are flat, and the Flowers102 and DTD clouds sit above zero while the CIFAR-100 cloud straddles it: the gain from using the data instead of the names is almost independent of how similar the names are, and it is a property of the dataset rather than of individual ambiguous names. The three classes with the largest gain in each panel are labelled. Artifacts: `error_anatomy` (`experiments/results/error_anatomy_summary.csv`, `reports/figures/error_anatomy.png`).

### 4.7.2 The diagnostic under distribution shift

The diagnostic is computed on frozen features, and both of its terms are measured on the same test set. A practitioner may therefore ask whether it survives a shift between the images that build the classifier and the images it is scored on. We test this on CIFAR-100-C (Hendrycks & Dietterich, 2019), which applies 15 corruption types at five severities to the CIFAR-100 test set. The 16-shot class means are built from the clean training split, as in §4.7, and only the test set is replaced, which is the "clean training, corrupted deployment" situation.

Table 6: zero-shot versus 16-shot NCM on CIFAR-100-C (10,000 test images per corruption set, 5 shot splits; each row averages the 15 corruption types).

| Test set | zero-shot | 16-shot NCM | Δ |
|---|---:|---:|---:|
| clean | 75.75 | 75.18 | −0.57 |
| severity 1 | 61.61 | 57.89 | −3.72 |
| severity 2 | 55.69 | 51.07 | −4.62 |
| severity 3 | 50.08 | 44.84 | −5.24 |
| severity 4 | 44.28 | 38.47 | −5.80 |
| severity 5 | 35.50 | 29.63 | −5.87 |

The sign never flips: the 16-shot classifier stays behind the class names in all 75 corruption cells, with Δ between −0.05 and −8.56, so the recommendation to keep the text prototypes on coarse-grained data is not an artefact of a clean test set. The margin grows with severity on average (−3.72 at severity 1 to −5.87 at severity 5, with diminishing returns after severity 3), because the class means are the more fragile of the two classifiers: between the clean and the severity-5 test sets zero-shot loses 40.25 points and the NCM 45.55. The growth is not uniform. It is monotone in only 5 of the 15 corruptions; brightness stays near −2 throughout, and pixelate (−3.10 to −0.05) and glass_blur (−5.21 to −3.25) move the other way, i.e. the two classifiers converge when the corruption preserves local structure. What the experiment establishes is therefore the stability of the sign, not a monotone relation between severity and margin. Whether the LoRA-adapted heads keep the ordering of §4.5 on corrupted test data is a training-based question, which we take up in §4.7.3. Artifact: `scripts/domain_shift_diagnostic.py` on `data/cifar100_c` and `experiments/results/domain_shift_diagnostic.csv`.

### 4.7.3 The head ranking survives corruption

The diagnostic in §4.7.2 evaluates frozen features, so it says nothing about whether the head ordering we report survives adaptation under domain shift. We therefore train on the clean 16-shot split with exactly the hyperparameters of Tables 4a and 4b and evaluate the adapted model on each corrupted test set (Table 7). The frozen text head is better than the random head on all fifteen corruptions, by +1.81 (impulse noise) to +8.31 (defocus blur) points, mean +3.98; on the clean test set the same comparison gives +1.87 (81.30 vs 79.43). The gap is therefore not an artefact of clean evaluation — it roughly doubles — and keeping the language-initialized classifier is the safer choice when the deployment distribution is unknown. Absolute accuracy falls sharply for both heads (defocus blur: 51.98 and 43.66 against 81.30 and 79.43 clean), so this is a statement about the relative ordering, not about robustness. The gain is largest for the three out-of-focus and motion corruptions (defocus blur +8.31, motion blur +7.07, zoom blur +6.68) and smallest for the noise family (impulse +1.81, gaussian +2.26, shot +2.54), the two extremes of how much class-level structure the corruption leaves intact.

Table 7: LoRA adapted on clean 16-shot CIFAR-100 and evaluated on CIFAR-100-C severity 5 (10,000 test images per corruption set; Top-1, mean ± std over five seeds).

| Corruption | Random head | Frozen text head | Δ |
|---|---:|---:|---:|
| brightness | 66.73 ± 0.65 | 69.42 ± 0.61 | +2.69 |
| contrast | 18.34 ± 1.52 | 22.51 ± 1.16 | +4.17 |
| defocus_blur | 43.66 ± 2.14 | 51.98 ± 1.11 | +8.31 |
| elastic_transform | 32.27 ± 1.19 | 36.91 ± 1.35 | +4.64 |
| fog | 31.23 ± 1.70 | 34.31 ± 1.44 | +3.09 |
| frost | 43.25 ± 1.01 | 46.25 ± 1.36 | +3.00 |
| gaussian_noise | 23.71 ± 0.83 | 25.97 ± 1.93 | +2.26 |
| glass_blur | 18.20 ± 1.39 | 21.43 ± 1.22 | +3.22 |
| impulse_noise | 22.64 ± 0.58 | 24.45 ± 0.76 | +1.81 |
| jpeg_compression | 39.01 ± 1.28 | 43.23 ± 1.04 | +4.22 |
| motion_blur | 37.08 ± 1.95 | 44.15 ± 1.09 | +7.07 |
| pixelate | 22.48 ± 1.37 | 26.07 ± 1.75 | +3.59 |
| shot_noise | 26.21 ± 0.89 | 28.75 ± 1.72 | +2.54 |
| snow | 47.59 ± 1.30 | 49.97 ± 0.71 | +2.39 |
| zoom_blur | 46.03 ± 1.53 | 52.70 ± 0.65 | +6.68 |

Artifact: `scripts/run_lora.py --data-root data/cifar100_c/<corruption>_s5` with 10 epochs, five seeds, written to `experiments/results/validation_cifar_c_heads.csv`.

### 4.8 Limitations

- **Four datasets, one prompt.** CIFAR-100 (coarse objects), Flowers102 (fine-grained flowers), DTD (texture attributes) and Stanford Cars (196 model-year classes) cover four kinds of class vocabulary, but all are small-image benchmarks and the diagnostic rests on four points, only one of which sits near the boundary (Cars at −1.32). Cars is also the case that limits the claim: there the sign still selects the language family, but the frozen prototypes lose to a random head and have to be tuned, so the rule predicts which family to keep rather than which exact head to use when the margin is small. One domain-shift benchmark is covered in §4.7.2 and §4.7.3, where both the sign of the diagnostic and the head ordering are stable, but only on coarse-grained data. All main numbers use one prompt template; the template-sensitivity check in §4.7 shows the sign of the diagnostic is unchanged, but the absolute zero-shot level of DTD in particular is prompt-sensitive (+4.95 with "a {class} texture.").
- **One backbone.** All results use ViT-B/32; larger backbones have stronger text priors and may shift the crossover point.
- **Five seeds.** With $n=5$, non-parametric tests cannot reach $p<0.05$; we rely on paired $t$-tests and bootstrap intervals. Ten seeds would be needed for a fully non-parametric claim.
- **Fixed epoch budget.** The 10-epoch budget is selected on validation for every method, but the search is coarse (10 for LoRA, 20/50 for the baselines); a finer sweep could change the ranking by a few tenths.
- **No full fine-tuning and no retrieval.** End-to-end fine-tuning and cross-modal retrieval are out of scope here.

## 5. Discussion and Conclusion

### 5.1 A two-number diagnostic

The comparison we report reduces to a measurement that costs two runs and no tuning: zero-shot accuracy, and the accuracy of a 16-shot classifier on frozen CLIP features (a linear probe or nearest class means; the two agree to within 1.4 points in our experiments, Table 5). When that classifier is at or below zero-shot (CIFAR-100: 75.18 and 74.77 vs 75.75), 16 examples per class cannot build a better decision rule than the class names, so the language prior is the best classifier available; the recipe is then to adapt the image tower and keep the prototypes, optionally with a small learning rate on them (+0.75). When the 16-shot classifier is far above zero-shot (Flowers102: 93.63 and 92.26 vs 70.40; DTD: 68.53 and 69.50 vs 50.85), the class names are discarding information that the frozen features already contain, and the adapted features should be classified by a task-specific head (+5.19 over the frozen text head on Flowers102, +2.52 on DTD). The diagnostic is ordinal, not a guarantee of a large margin: on DTD the tuned text head ties the random head (72.79 vs 73.59), whereas on Flowers102 it does not (95.26 vs 96.61). What the diagnostic decides is the sign — whether a frozen language classifier is the right starting point — not how many points the head swap is worth. It also needs far fewer than sixteen examples: with four images per class the sign is already the same in all five seeds on all three datasets (§4.7). The rule is falsifiable before any adaptation is run: on a new dataset, compute zero-shot and the 4-shot nearest-class-mean accuracy on frozen features; a clearly negative $\Delta$ predicts that the frozen text head is the classifier to keep, a clearly positive $\Delta$ predicts that a task-specific head wins, and a dataset with a small positive $\Delta$ is the sharpest test because it separates the ordinal claim from a coarse sign. Such a fourth dataset is the experiment we have not run.

The diagnostic also predicts the failure mode we observe. On Flowers102 the frozen text head (91.42%) lands below a nearest-class-mean classifier built from 16 images per class (93.63%): adapting the image tower towards class-name directions moves the features in a direction that does not separate fine-grained classes. This is why we describe the frozen text head on Flowers102 as mis-specified rather than merely weak, and why "let the head train" only closes part of the gap. On DTD the frozen text head (71.06%) does improve on the NCM (68.53%), but it still loses to CLIP-Adapter (73.00%) and to the random head (73.59%), and here tuning the prototypes is enough to close the gap.

The recommendation is also stable when the test distribution moves, which is the situation the few-shot setting is usually meant to serve. Under clean training and corrupted deployment on CIFAR-100-C, both halves of the argument survive: the sign of the diagnostic does not flip (§4.7.2) and the ordering of the heads does not flip either — the frozen text head beats the random head on all fifteen corruptions, by +1.81 to +8.31 points (mean +3.98) against +1.87 on the clean test set (§4.7.3). The advice the diagnostic gives is therefore not an artefact of scoring on the same distribution that supplied the examples. Two qualifications keep this from being a robustness claim. Both heads lose more than half of their clean accuracy when averaged over the fifteen corruptions, so "keep the classifier that wins" and "this adapted model degrades gracefully" are separate statements, and only the first is supported here. And the evidence covers one dataset: we have no corruption benchmark for Flowers102 or DTD, so whether the ordering also holds on the datasets where a task-specific head wins remains untested.

### 5.2 Scope

Our claim is conditional in three ways, and we prefer to state them as conditions rather than to hide them behind a single averaged table.

1. **Granularity is a summary, not the measured variable.** We chose a coarse-grained object dataset, a fine-grained flower dataset and a texture dataset, and what we actually measured is whether a 16-shot classifier beats the class names (Table 5); granularity only correlates with that quantity. DTD supports this reading: it is neither coarse objects nor fine-grained species, yet its position on the diagnostic (+17.68) places it with Flowers102 and its head ordering follows the diagnostic (random head 73.59 vs frozen text 71.06; tuned text 72.79 ties the random head). We therefore state the rule in terms of the diagnostic of §5.1 and treat granularity as a correlate. The boundary case — a dataset where the 16-shot classifier is only slightly better than the names — is untested.
2. **Visual LoRA is not a universal winner.** It beats CLIP-Adapter on CIFAR-100 and Flowers102 but ties it on DTD, where the cheap feature adapter is already as good. The classifier choice is what the diagnostic predicts; the choice of visual adaptation method is a separate, dataset-dependent decision.
3. **One backbone.** All results use ViT-B/32. Larger backbones have stronger text priors and are likely to shift the crossover point; whether the ordering of heads survives a change of backbone is an open question, not an assumption.
4. **Statistics and budget.** Five seeds rule out non-parametric tests at $p<0.05$, and the epoch budget is coarse (10 for LoRA, 20/50 for the baselines). The gaps we rely on are three to five points, well above the seed noise of ±0.3, so we do not expect either limitation to reverse the ordering, but the exact magnitudes should be treated as approximate. On DTD the gap between the random and the tuned text head (+0.80) is not statistically significant with five seeds, and we report it as a tie.

### 5.3 Conclusion

We asked when a language-initialized classifier helps in few-shot CLIP adaptation, and found that the answer is a property of the task rather than of CLIP. Visual LoRA is a strong default — it beats prompt learning and feature adapters on CIFAR-100 and Flowers102 — but it pays off only with a classifier that matches the task, and on DTD it ties the cheap CLIP-Adapter. The classifier that wins is predicted by a training-free diagnostic: on CIFAR-100 text prototypes are best (81.30% frozen, 82.05% with prototype tuning) because 16 examples per class cannot build a better classifier than the names; on Flowers102 a random task-specific head is best (96.61%) because the frozen features already support 93.63% from 16 class means and the names discard that information, and the frozen text head loses 5.19 points there, falling below CoOp and CLIP-Adapter; on DTD the 16-shot classifier is also far ahead of the names (68.53% vs 50.85%), the random head beats the frozen text head (73.59% vs 71.06%), and prototype tuning reaches parity (72.79%). The effect is stable across seeds, visible from the early epochs, and survives ablations on injection site, rank, update magnitude, head learning rate, and a shift between the training and the test distribution. We summarize the finding as a two-number diagnostic — zero-shot versus a 16-shot classifier on frozen features — that predicts which head will win, and we report the mechanisms that remain open so that they can be tested on further datasets.

## References

> 投稿用 BibTeX 条目见 `reports/refs.bib`（15 条，键名为「第一作者 + 年份」；`zhou2022coop` / `zhou2022cocoop` 分别对应下面的 2022a / 2022b）。卷期页码已联网核对；无法确认页码的条目只保留 DOI。下面保留人读版本，投稿时按会议模板换 `\cite{}`。

- Cimpoi, M., Maji, S., Kokkinos, I., Mohamed, S., Vedaldi, A. (2014). Describing textures in the wild. *CVPR*.
- Gao, B.-B., Zhou, Y., Yan, J., Cai, Y., Zhang, W., Wang, M., Liu, J., Liu, Y., Wang, L., Wang, C. (2026). AdaptCLIP: Adapting CLIP for universal visual anomaly detection. *AAAI*, 40(6), 4095–4103.
- Gao, P., Geng, S., Zhang, R., Ma, T., Fang, R., Zhang, Y., Li, H., Qiao, Y. (2024). CLIP-Adapter: Better vision-language models with feature adapters. *International Journal of Computer Vision*.
- Hendrycks, D., Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR*.
- Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., Gelly, S. (2019). Parameter-efficient transfer learning for NLP. *ICML*.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Jia, M., Tang, L., Chen, B.-C., Cardie, C., Belongie, S., Hariharan, B., Lim, S.-N. (2022). Visual prompt tuning. *ECCV*.
- Khattak, M. U., Ferrandes, H. R., Naseer, M., Khan, S., Khan, F. S., Khan, S. (2023). MaPLe: Multi-modal prompt learning. *CVPR*.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.
- Krause, J., Stark, M., Deng, J., Fei-Fei, L. (2013). 3D object representations for fine-grained categorization. *ICCV Workshops*.
- Nilsback, M.-E., Zisserman, A. (2008). Automated flower classification over a large number of classes. *ICVGIP*.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *ICML*.
- Shu, M., Nie, W., Huang, D.-A., Yu, Z., Goldstein, T., Anandkumar, A., Xiao, C. (2022). Test-time prompt tuning for zero-shot generalization in vision-language models. *NeurIPS*.
- Zhang, R., Fang, R., Zhang, W., Gao, P., Li, K., Dai, J., Qiao, Y., Li, H. (2022). Tip-Adapter: Training-free adaption of CLIP for few-shot classification. *ECCV*.
- Zhou, K., Yang, J., Loy, C. C., Liu, Z. (2022a). Learning to prompt for vision-language models. *International Journal of Computer Vision*.
- Zhou, K., Yang, J., Loy, C. C., Liu, Z. (2022b). Conditional prompt learning for vision-language models. *CVPR*.

---

## Appendix A. Per-seed results

Tables A1–A3 give the Top-1 accuracy of every method of Table 1 on each seed, with the epoch selected on validation and the test set evaluated once. The last two rows of each table are the adaptation-site variants of Table 2b, in which the class prototypes are recomputed from the adapted text encoder instead of being stored in a head. They are generated directly from the result files, so the means and standard deviations are the same quantities used in the main text; the appendix exists so that the spread behind each mean can be inspected, which matters here because the gaps we discuss are only a few points wide.

**Table A1: CIFAR-100, Top-1 (%) per seed.**

| Method | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean ± std |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot |  |  |  |  |  | 75.75 |
| Linear probe (16-shot) | 74.37 | 74.62 | 74.98 | 74.96 | 74.91 | 74.77 ± 0.27 |
| CoOp | 76.39 | 76.97 | 74.98 | 76.33 | 75.43 | 76.02 ± 0.80 |
| CLIP-Adapter | 78.36 | 78.06 | 78.12 | 78.60 | 77.92 | 78.21 ± 0.27 |
| LoRA + text head (frozen) | 81.43 | 81.14 | 81.25 | 81.43 | 81.26 | 81.30 ± 0.13 |
| LoRA + text head ($\eta=10^{-4}$) | 82.04 | 81.69 | 82.37 | 82.13 | 82.02 | 82.05 ± 0.24 |
| LoRA + linear head (random) | 79.19 | 79.43 | 79.39 | 79.34 | 79.81 | 79.43 ± 0.23 |
| LoRA, text tower only | 78.64 | 77.98 | 77.78 | 77.89 | 77.93 | 78.04 ± 0.34 |
| LoRA, image + text tower | 81.95 | 81.55 | 81.67 | 81.93 | 81.40 | 81.70 ± 0.24 |

**Table A2: Flowers102, Top-1 (%) per seed.**

| Method | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean ± std |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot |  |  |  |  |  | 70.40 |
| Linear probe (16-shot) | 92.28 | 92.31 | 92.36 | 92.08 | 92.26 | 92.26 ± 0.11 |
| CoOp | 92.21 | 93.49 | 92.93 | 92.84 | 92.50 | 92.79 ± 0.48 |
| CLIP-Adapter | 93.84 | 93.89 | 93.92 | 93.66 | 93.66 | 93.79 ± 0.13 |
| LoRA + text head (frozen) | 91.59 | 91.80 | 91.22 | 91.53 | 90.97 | 91.42 ± 0.33 |
| LoRA + text head ($\eta=10^{-4}$) | 93.76 | 93.85 | 93.46 | 93.53 | 93.51 | 93.62 ± 0.17 |
| LoRA + linear head (random) | 96.44 | 96.63 | 96.93 | 96.58 | 96.49 | 96.61 ± 0.19 |
| LoRA, text tower only | 94.75 | 95.19 | 94.88 | 95.04 | 95.28 | 95.03 ± 0.22 |
| LoRA, image + text tower | 94.91 | 95.66 | 94.93 | 94.86 | 95.09 | 95.09 ± 0.33 |

**Table A3: DTD, Top-1 (%) per seed.**

| Method | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean ± std |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot |  |  |  |  |  | 50.85 |
| Linear probe (16-shot) | 69.63 | 69.84 | 68.72 | 69.04 | 70.27 | 69.50 ± 0.62 |
| CoOp | 69.84 | 68.88 | 68.88 | 68.62 | 70.43 | 69.33 ± 0.77 |
| CLIP-Adapter | 73.88 | 71.76 | 73.14 | 72.39 | 73.83 | 73.00 ± 0.92 |
| LoRA + text head (frozen) | 71.54 | 71.38 | 71.12 | 69.57 | 71.70 | 71.06 ± 0.86 |
| LoRA + text head ($\eta=10^{-4}$) | 73.62 | 73.62 | 72.23 | 71.70 | 72.77 | 72.79 ± 0.85 |
| LoRA + linear head (random) | 73.72 | 73.94 | 71.81 | 74.79 | 73.67 | 73.59 ± 1.09 |
| LoRA, text tower only | 74.52 | 72.29 | 72.71 | 73.03 | 73.67 | 73.24 ± 0.87 |
| LoRA, image + text tower | 74.89 | 73.40 | 73.72 | 74.10 | 73.46 | 73.91 ± 0.61 |

Two patterns are worth naming. First, the sign of the gaps we rely on holds on each seed rather than only on the mean: the frozen text head is below the random head on all five Flowers102 seeds (90.97–91.80 vs 96.44–96.93), and the tuned text head is above the frozen one on all five CIFAR-100 seeds. Second, DTD is where seed noise is largest — CLIP-Adapter ranges over 2.12 points and the random head over 2.98 — which is why the +0.80 gap between the tuned text head and the random head on DTD is reported as a tie rather than as an ordering.

---

## Appendix B. Validation curves

Figure B1 shows the validation top-1 of the four visual-LoRA heads on DTD over the 10 training epochs (mean ± standard deviation over five seeds, shaded band); the dot at each curve's right end marks the test accuracy at the validation-selected epoch, which is epoch 10 for all four heads. The head ordering is not a late-training effect: on average over seeds the random head has the highest validation accuracy at every epoch from epoch 3 onward, and the frozen text head has the lowest at every epoch. The two text-head learning rates lie close together throughout, ahead of the frozen head and below the random head.

![Figure B1](figures/dtd_epoch_curves.png)

**Figure B1: Validation curves of the four classifier heads with visual LoRA on DTD.** Horizontal axis: training epoch; vertical axis: validation top-1 accuracy, averaged over five seeds with standard deviations shaded; the dashed line is zero-shot (50.85). Curves end at the validation-selected epoch (10); the dots are the test accuracies at that epoch from Table 4c. Artifact: `plot_curves.py` on `experiments/results/curve_dtd_val.csv` and `validation_dtd.csv`.

Figure B2 repeats the same view for the adaptation site of Table 2b: in every panel the three curves hold the classifier fixed (class prototypes recomputed from the text encoder) and differ only in the tower that receives the update. On CIFAR-100 the image-only curve stays above the text-only curve from the first epoch, and all three curves remain within about six points of the zero-shot line; on Flowers102 and DTD the text-only curve rises faster and ends above the image-only curve, with the both-tower curve tracking it closely. In all three panels the validation accuracy is still creeping upward at epoch 10, which is why the validation-selected epoch is the last one in every run and why the budget is effectively fixed at ten epochs rather than early-stopped.

![Figure B2](figures/text_tower_curves.png)

**Figure B2: Validation curves for the three adaptation sites.** Horizontal axis: training epoch; vertical axis: validation top-1 accuracy, averaged over five seeds with standard deviations shaded; the dashed line is zero-shot (75.75 / 70.40 / 50.85). Green: image and text tower; red: image tower only (frozen prototypes, the protocol of Table 1); blue: text tower only, image tower frozen. Dots at epoch 10 are the test accuracies of Table 2b. Artifact: `plot_curves.py` on `curve_{cifar,flowers,dtd}_val.csv` and `curve_text_lora_val.csv` with `validation_*.csv`.

Figure B3 shows the matched twenty-epoch budget of Table 2c. On Flowers102 the joint curve lies above the alternating one at every epoch, by at least 2.79 points, and stays above it across the switch: the text stage lifts mean validation accuracy from 90.74% to 92.11%, whereas the joint run ends at 94.90% validation and 95.29% test. On CIFAR-100 the two curves cross repeatedly inside a band of roughly one point and end 0.10 points apart in validation accuracy (0.41 in test); both are flat from about epoch 6 onwards. That flat portion is where the alternating arm's text stage operates: its visual stage has already reached 100% training accuracy, so the text side has little left to correct. Neither panel shows the late gain that alternation would need in order to overtake joint training.

![Figure B3](figures/alternate_vs_joint_curves.png)

**Figure B3: Joint versus alternating schedule at a matched 20-epoch budget.** Horizontal axis: training epoch; vertical axis: validation top-1 accuracy, averaged over five seeds with standard deviations shaded; the dashed line is zero-shot (75.75 / 70.40). The dash-dot vertical line at epoch 10 marks where the alternating arm switches from the visual to the text tower, so both arms give each tower the same number of epochs. Green: alternating (ten visual epochs, then ten text epochs); red: joint (both towers updated on every batch). Dots at epoch 20 are the test accuracies of Table 2c. Artifact: `plot_curves.py` on `curve_text_eqb_val.csv` and `validation_text_eqb.csv` with `--stage-switch 10`.

---

## 待办（写作层面）

- Fig. 1–5 均已有正式图注并内嵌图片引用（`figures/fig1_method.png`、`data_efficiency.png`、`pareto_cross_dataset.png`、`diagnostic_shots.png`、`error_anatomy.png`），图注只描述图上真实画出的元素（Fig. 3 三个 panel 的纵轴范围各自独立，zero-shot 是水平参考线而非 0 参数点）。
- Fig. 2 已在 2026-12-22 用 val 协议重跑（`shots_val.csv`），§4.6 已同步，旧 5 轮数字不再引用；Fig. 3 已改为三面板（CIFAR / Flowers / DTD，`plot_pareto_cross_dataset.py`）；Fig. 4 为诊断量随 shots 变化（`diagnostic_shots.csv`），原逐类解剖图顺延为 Fig. 5。
- §3.4 的“baselines 的预算也用 val 选”已在 §4.1 给出对应数字（CoOp 20/40ep、Adapter 20/50ep）；数字来自 5 seeds 的选定预算，备选预算只有 3 seeds。
- text-tower LoRA 消融已并入 §4.3（Table 2b/2c、Fig. B2/B3）；§3.2 已改为“主实验默认只适配视觉塔，§4.3 给出文本塔与双塔对照”。
- 附录 A（逐 seed 表）已加：`scripts/per_seed_table.py` 从 CSV 直接生成 Table A1–A3，§3.4 已引用；正文里对附录的两条断言（Flowers 5/5 seed 方向一致、DTD seed 波动 2.12/2.98）已按表逐项核对。
- 参考文献：`reports/refs.bib` 已建（15 条，与正文 (Author, Year) 一一对应，新增 Hendrycks & Dietterich 2019 与数据集条目），卷期页码已核对（CLIP-Adapter 是 IJCV 132(2):581–595，不是 arXiv 页码）；正文 `## References` 仍是人读版本，投稿时改用 `\cite{}`。
- 第三个数据集 DTD 已并入（2026-12-22）：§4.2 Table 1 加 DTD 列、§4.5 加 Table 4c、§4.7 Table 5 加 DTD 行与提示词敏感性、§4.7.1 逐类解剖加 DTD 面板（ρ=−0.014, p=0.93；高歧义 6 类 Δ=+22.58 vs 其余 +16.96）、§5.1–§5.3 已改写。
- 诊断量 shots 敏感性（2026-12-22）：§4.7 第 6 点 + Fig. 4 + §5.1 末句，数字来自 `diagnostic_shots.csv`，checker 已覆盖。
- 域偏移两阶段（2026-12-25 / 12-28）：§4.7.2 诊断符号稳定（Table 6，75 格全负）、§4.7.3 排序稳定（Table 7，15/15），并已提到 §1 贡献 5、§5.1 讨论、§5.3 结论与摘要。
- 审稿式挑刺与 rebuttal 素材见 `reports/review_simulation.md`；多重比较的 Holm 敏感性检查见 `experiments/results/paired_tests_holm.md`（不写进正文数字）。
- 仍缺（若要继续补实验）：10 seeds 以支持非参数检验；Stanford Cars 作为第四个数据集（诊断边界情形）；Flowers102 与 DTD 的腐蚀基准，用于检验 §4.7.3 的排序在“任务特定头胜出”的数据集上是否也保持。
