---
title: "When Does the Language Prior Help? A Study of Few-Shot CLIP Adaptation"
author: "Anonymous ICME 2027 submission"
abstract: "CLIP provides a zero-shot classifier for free, but how to adapt it with a handful of labelled images remains unsettled. We show that the value of the language-initialized classifier is a property of the dataset rather than of CLIP. On CIFAR-100 a 16-shot linear probe (74.77%) trails zero-shot CLIP (75.75%), and adapting the image tower with LoRA while keeping the text prototypes is best (81.30%). On Flowers102 the ordering reverses: the probe reaches 92.26% against 70.40%, and a random task-specific head with the same LoRA reaches 96.61% while a frozen text head falls to 91.42%. DTD agrees with Flowers102 in direction but not in magnitude. We reduce the choice to a training-free diagnostic, zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features, which predicts the winning head on all three datasets, and we show that its recommendation survives distribution shift."
---

# 1. Introduction

Contrastive vision-language models such as CLIP (Radford et al., 2021) come with a classifier that needs no training: the class names, embedded by the text encoder, are the classifier weights. Once a few labelled images per class exist, two recipes dominate. The first freezes both encoders and fits a linear probe on image features. The second keeps a small number of parameters trainable and either retains the language-derived classifier or replaces it.

The two recipes encode opposite assumptions about the language prior. A linear probe assumes that 16 examples per class suffice to beat the class-name prototypes; prompt learning assumes the opposite and learns context tokens instead. Both have empirical support, which is why the field has not settled the question.

We observe that the answer is a property of the dataset. On CIFAR-100 with 16 shots per class, a linear probe reaches 74.77% and loses to the zero-shot classifier (75.75%). Under the same budget on Flowers102 the probe reaches 92.26% against 70.40%, a gain of 21.9 points. The same amount of supervision is either insufficient to compete with the language prior or sufficient to beat it by a wide margin.

Our approach is deliberately narrow: we fix the adaptation method — low-rank updates (Hu et al., 2022) injected into the frozen CLIP image tower — and vary only the classifier, keeping the text prototypes frozen, fine-tuning them with a small learning rate, or training a randomly initialized linear head. Holding visual adaptation fixed turns "which adaptation method is best" into "which classifier matches this dataset", a question controlled comparisons can answer.

Our contributions are:

- A cross-dataset observation: a 16-shot linear probe is below zero-shot on CIFAR-100 (74.77 vs 75.75) and far above it on Flowers102 (92.26 vs 70.40) and DTD (69.50 vs 50.85), so the benefit of a language-initialized classifier cannot be reported as a general property of CLIP adaptation.
- Classifier choice as the decisive variable: coarse-grained tasks favour text prototypes (81.30 frozen, 82.05 with prototype tuning), fine-grained tasks favour a task-specific head (96.61), with the frozen text head 5.19 points behind.
- A training-free diagnostic — zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features — that separates the datasets and predicts which head wins.
- Evidence that the recommendation, unlike the model, survives distribution shift: on fifteen corruption types the frozen text head keeps its advantage in every cell, while both heads lose more than half of their clean accuracy.

# 2. Related Work

**Prompt learning** keeps both encoders frozen and learns context around class names. CoOp (Zhou et al., 2022a) optimizes context tokens from a few labelled images, CoCoOp (Zhou et al., 2022b) conditions them on the image, and MaPLe (Khattak et al., 2023) couples textual and visual prompts. These methods place the adaptation budget on the text side by construction. Our results are complementary: prompt learning is competitive on our coarse-grained dataset (76.02 vs 75.75 zero-shot) but stays 5.28 points below visual LoRA, and on the fine-grained dataset it surpasses the linear probe (92.79 vs 92.26) yet remains 3.82 points below visual LoRA.

**Visual-side adaptation** keeps the text classifier and adapts features. CLIP-Adapter (Gao et al., 2024) adds a bottleneck residual branch; Tip-Adapter (Zhang et al., 2022) builds a non-parametric cache; VPT (Jia et al., 2022) inserts prompts into the image encoder; AdaptCLIP (Gao et al., 2026) targets universal anomaly detection. **Parameter-efficient fine-tuning** — adapters (Houlsby et al., 2019) and low-rank updates (Hu et al., 2022) — provides the mechanism we use, and the parameter–accuracy trade-off we measure is the one these methods optimize.

# 3. Method

**Visual LoRA.** We keep every pretrained CLIP parameter frozen and, in the main experiments, adapt only the visual tower. For a frozen linear layer $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ we add a low-rank branch,

$$W' = W + \frac{\alpha}{r} BA, \qquad A \in \mathbb{R}^{r \times d_{\text{in}}}, \; B \in \mathbb{R}^{d_{\text{out}} \times r},$$

with $A$ Kaiming-uniform and $B$ zero, so the adapted model initially reproduces the frozen one. We inject into the attention output projection and the two MLP projections of every block (36 layers), which with $r=8$, $\alpha=16$ gives 884,736 trainable parameters (0.58% of the tower). §A of the supplementary material reports the ablation on this choice.

**Three classifiers** act on the L2-normalized adapted feature $\tilde{\mathbf{x}}$ (Fig. 1). (i) A cosine classifier whose weights are the text prototypes $\mathbf{t}_k$ of the frozen text tower, $s \cdot \tilde{\mathbf{x}}^{\top}\mathbf{t}_k$ with $s=100$; (ii) the same classifier with the prototypes fine-tuned at a small learning rate $\eta_{\text{head}} \in \{10^{-4}, 10^{-2}\}$; (iii) a randomly initialized linear head $W_{\text{cls}} \in \mathbb{R}^{C \times 512}$ trained from scratch. All three are trained with the same cross-entropy objective,

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\ell_{y_i}(\tilde{\mathbf{x}}_i))}{\sum_{c} \exp(\ell_{c}(\tilde{\mathbf{x}}_i))},$$

where $\ell$ is the vector of logits of the chosen classifier.

![Pipeline. (a) Only the visual tower is adapted: a low-rank branch is added to the attention output projection and to the two MLP projections of every block (36 layers, 884,736 parameters at $r=8$), and the adapted features are L2-normalized. (b) Two classifiers act on the same features: a cosine classifier whose weights are the text prototypes of the frozen text tower, optionally fine-tuned at a small rate, and a randomly initialized linear classifier. (c) Both minimize the same cross-entropy objective; validation selects the epoch and the test set is evaluated once. Grey denotes frozen CLIP weights, orange the trainable parameters.](figures/fig1_method.png)

**Protocol.** 16 images per class for training and another 16 per class for validation (4 for Flowers102). AdamW, weight decay $10^{-4}$, batch 32, LoRA learning rate $10^{-4}$, at most 10 epochs; the epoch is selected on validation and the test set is evaluated once. Every configuration is run with five seeds (0–4) and we report the mean. Seeds and splits are shared across methods, so we compare with paired tests: a paired $t$-test plus a bootstrap 95% CI of the mean difference. With five seeds the smallest attainable $p$-value of a sign-flip test is 0.0625, so we treat the $t$-test and the bootstrap interval as primary evidence.

# 4. Experiments

## 4.1 Main results

Table 1 compares the three datasets under the unified protocol. Visual LoRA is a strong default: it beats the strongest non-LoRA baseline on CIFAR-100 (+3.09 over CLIP-Adapter) and on Flowers102 (+2.82), and on DTD it ties CLIP-Adapter (73.59 vs 73.00, $p=0.47$). The classifier that unlocks it is dataset-specific, which is the subject of the next section.

Table 1: Top-1 accuracy (%) under the unified protocol, mean over five seeds, validation-selected epoch. Best per column in bold.

| Method | CIFAR-100 | Flowers102 | DTD |
|---|---:|---:|---:|
| Zero-shot CLIP | 75.75 | 70.40 | 50.85 |
| Linear probe (16-shot) | 74.77 ± 0.27 | 92.26 ± 0.11 | 69.50 ± 0.62 |
| CoOp (20 epochs) | 76.02 ± 0.80 | 92.79 ± 0.48 | 69.33 ± 0.77 |
| CLIP-Adapter | 78.21 ± 0.27 | 93.79 ± 0.13 | 73.00 ± 0.92 |
| LoRA + text head (frozen) | 81.30 ± 0.13 | 91.42 ± 0.33 | 71.06 ± 0.86 |
| LoRA + text head ($\eta=10^{-4}$) | **82.05 ± 0.24** | 93.62 ± 0.17 | 72.79 ± 0.85 |
| LoRA + text head ($\eta=10^{-2}$) | 77.57 ± 0.66 | 95.26 ± 0.42 | 71.34 ± 0.83 |
| LoRA + random head | 79.43 ± 0.23 | **96.61 ± 0.19** | **73.59 ± 1.09** |

## 4.2 Which classifier

On CIFAR-100 the frozen text head is the best classifier and small-step tuning adds 0.75 points (82.05 ± 0.24, $p=0.0017$); a tenfold larger rate collapses to 77.57, below the random head, because the prototypes are pulled away from the zero-shot solution faster than the LoRA features follow. On Flowers102 the ordering inverts: the random head reaches 96.61% against 91.42% for the frozen text head, a gap of 5.19 points ($p<0.001$), and tuning recovers only part of it (93.62 at $10^{-4}$, 95.26 at $10^{-2}$). On DTD the random head also wins (73.59 vs 71.06, $p=0.027$), but the margin is smaller and tuning to $10^{-4}$ reaches 72.79, which ties the random head ($p=0.26$).

The frozen text head therefore fails in a specific way on fine-grained data: on Flowers102 it lands below a nearest-class-mean classifier built from 16 images per class (93.63%), i.e. adapting the image tower towards class-name directions moves the features in a direction that does not separate fine-grained classes. We describe it as mis-specified rather than merely weak.

## 4.3 A two-number diagnostic

The comparison reduces to two numbers that cost no training: zero-shot accuracy, and the accuracy of a 16-shot classifier on frozen features. When that classifier is at or below zero-shot (CIFAR-100: 75.18 and 74.77 against 75.75), 16 examples per class cannot build a better rule than the names, so the language prior is the classifier to keep. When it is far above (Flowers102: 93.63 and 92.26 against 70.40; DTD: 68.53 and 69.50 against 50.85), the names discard information the features already contain, and a task-specific head should be preferred. The diagnostic is ordinal: on DTD the tuned text head ties the random head, so it decides the sign, not the size of the gain. It also needs far fewer than sixteen examples — with four images per class the sign is already the same in all five seeds on all three datasets (Fig. 2). Table 2 collects the two numbers, the classifier they predict, and the accuracy the predicted classifier actually reaches.

Table 2: The diagnostic and the head it predicts. $\Delta$ is the 16-shot nearest-class-mean accuracy minus zero-shot, both on frozen features; the last two columns give the head the sign selects and its measured accuracy.

| Dataset | zero-shot | 16-shot LP | 16-shot NCM | $\Delta$ | Predicted head | Accuracy |
|---|---:|---:|---:|---:|---|---:|
| CIFAR-100 | 75.75 | 74.77 | 75.18 | −0.57 | text prototypes | 81.30 |
| Flowers102 | 70.40 | 92.26 | 93.63 | +23.23 | task-specific | 96.61 |
| DTD | 50.85 | 69.50 | 68.53 | +17.68 | task-specific | 73.59 |

At four images per class the sign is already stable, so the measurement costs a quarter of the images that the 16-shot evaluation needs, which matters when the diagnostic is used to choose the adaptation recipe before any training is run.

![Diagnostic value $\Delta$ (nearest-class-mean minus zero-shot) as a function of shots per class, one panel for the nearest-class-mean classifier and one for the logistic linear probe. Both panels place CIFAR-100 below zero and Flowers102 and DTD far above it, and the sign is stable from four shots on.](figures/diagnostic_shots.png)

## 4.4 Under distribution shift

A practitioner may ask whether the diagnostic survives a shift between the images that build the classifier and the images it is scored on. We test this on CIFAR-100-C (Hendrycks & Dietterich, 2019): the class means are built from the clean training split and only the test set is replaced, which is the clean-training, corrupted-deployment situation. The sign never flips — the 16-shot classifier stays behind the names in all 75 corruption cells, with $\Delta$ between −0.05 and −8.56 — and the margin grows with severity on average because the class means are the more fragile classifier: between the clean and the severity-5 test sets zero-shot loses 40.25 points and the nearest-class-mean classifier 45.55 (Table 3).

Table 3: Zero-shot versus 16-shot nearest class means on CIFAR-100-C, each corrupted row averaged over the 15 corruption types (5 shot splits).

| Test set | zero-shot | 16-shot NCM | $\Delta$ |
|---|---:|---:|---:|
| clean | 75.75 | 75.18 | −0.57 |
| severity 1 | 61.61 | 57.89 | −3.72 |
| severity 2 | 55.69 | 51.07 | −4.62 |
| severity 3 | 50.08 | 44.84 | −5.24 |
| severity 4 | 44.28 | 38.47 | −5.80 |
| severity 5 | 35.50 | 29.63 | −5.87 |

The diagnostic is computed on frozen features, so it does not say whether the head ordering we report survives adaptation under shift. We therefore train on the clean 16-shot split with the hyperparameters of Table 1 and evaluate on each corrupted test set. The frozen text head beats the random head on all fifteen corruptions, by +1.81 (impulse noise) to +8.31 (defocus blur) points, mean +3.98, against +1.87 on the clean test set: the gap does not shrink, it roughly doubles. Absolute accuracy falls sharply for both heads (defocus blur: 51.98 and 43.66), so this is a statement about the relative ordering, not about robustness. The gain is largest for the three out-of-focus and motion corruptions (+6.68 to +8.31) and smallest for the noise family (+1.81 to +2.54). The full fifteen-row table is in §B of the supplementary material.

# 5. Discussion and Conclusion

We asked when a language-initialized classifier helps in few-shot CLIP adaptation, and found that the answer is a property of the task rather than of CLIP. Visual LoRA is a strong default, but it pays off only with a classifier that matches the task: on coarse classes the text prototypes are best because 16 examples per class cannot build a better rule, while on fine-grained and texture classes they discard information the features already contain, and a task-specific head wins. The choice is predicted before any adaptation is run by a training-free diagnostic, and the recommendation it gives is stable when the test distribution shifts, even though the adapted model itself is not robust.

Two conditions bound the claim. The rule is ordinal: it decides which classifier to keep, not how large the gain will be, and a dataset where the 16-shot classifier is only slightly better than the names (Stanford Cars, not tested here) remains the sharpest test. And all results use one backbone, ViT-B/32; larger backbones have stronger text priors and may shift the crossover point.

# References

- Cimpoi, M., Maji, S., Kokkinos, I., Mohamed, S., Vedaldi, A. (2014). Describing textures in the wild. *CVPR*.
- Gao, B.-B., Zhou, Y., Yan, J., Cai, Y., Zhang, W., Wang, M., Liu, J., Liu, Y., Wang, L., Wang, C. (2026). AdaptCLIP: Adapting CLIP for universal visual anomaly detection. *AAAI*, 40(6), 4095–4103.
- Gao, P., Geng, S., Zhang, R., Ma, T., Fang, R., Zhang, Y., Li, H., Qiao, Y. (2024). CLIP-Adapter: Better vision-language models with feature adapters. *International Journal of Computer Vision*.
- Hendrycks, D., Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. *ICLR*.
- Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., Gelly, S. (2019). Parameter-efficient transfer learning for NLP. *ICML*.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Jia, M., Tang, L., Chen, B.-C., Cardie, C., Belongie, S., Hariharan, B., Lim, S.-N. (2022). Visual prompt tuning. *ECCV*.
- Khattak, M. U., Ferrandes, H. R., Naseer, M., Khan, S., Khan, F. S., Khan, S. (2023). MaPLe: Multi-modal prompt learning. *CVPR*.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. *Technical report*.
- Nilsback, M.-E., Zisserman, A. (2008). Automated flower classification over a large number of classes. *ICVGIP*.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *ICML*.
- Shu, M., Nie, W., Huang, D.-A., Yu, Z., Goldstein, T., Anandkumar, A., Xiao, C. (2022). Test-time prompt tuning for zero-shot generalization in vision-language models. *NeurIPS*.
- Zhang, R., Fang, R., Zhang, W., Gao, P., Li, K., Dai, J., Qiao, Y., Li, H. (2022). Tip-Adapter: Training-free adaption of CLIP for few-shot classification. *ECCV*.
- Zhou, K., Yang, J., Loy, C. C., Liu, Z. (2022a). Learning to prompt for vision-language models. *IJCV*.
- Zhou, K., Yang, J., Loy, C. C., Liu, Z. (2022b). Conditional prompt learning for vision-language models. *CVPR*.
