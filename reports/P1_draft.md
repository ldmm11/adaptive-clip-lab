# P1 Draft — §3 Method

> 版本：2026-12-21（初稿，供改写）
> 对应提纲：`reports/P1_paper_outline.md` §4.3
> 数字与实现均来自 `scripts/run_lora.py`；改动协议时同步修改本文。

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

## 待办（写作层面）

- Fig. 1 已完成（`reports/figures/fig1_method.png` / `.pdf`，脚本 `scripts/plot_fig1.py`），正文在 §3.2 引用。
- §3.4 的“baselines 的预算也用 val 选”需要在 §4 给出对应数字（CoOp 20/40ep、Adapter 20/50ep）。
- 若补 text-tower LoRA 消融，§3.2 的“不适配文本塔”需要改成“默认不适配，附录给出对照”。
