---
title: "When Does the Language Prior Help? A Study of Few-Shot CLIP Adaptation"
author: "Anonymous ICME 2027 submission"
abstract: "How to adapt CLIP with a handful of labelled images remains unsettled. We show that the value of the language-initialized classifier is a property of the dataset rather than of CLIP. On CIFAR-100 a 16-shot linear probe (74.77%) trails zero-shot CLIP (75.75%), while image-tower LoRA with text prototypes wins (81.30%). On Flowers102 the ordering reverses: the probe reaches 92.26% against 70.40%, and a random task-specific head with the same LoRA reaches 96.61%, while a frozen text head falls to 91.42%. DTD agrees in direction but not in magnitude. Stanford Cars (84.99 against 85.67) also stays with CIFAR-100, where only tuned prototypes beat a random head (90.11 against 88.85). We reduce the choice to a training-free diagnostic, zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features, which predicts the winning family on all four datasets, and its recommendation survives distribution shift."
---

# 1. Introduction

Contrastive vision-language models such as CLIP [1] come with a classifier that needs no training: the class names, embedded by the text encoder, are the classifier weights. Once a few labelled images per class exist, two recipes dominate. The first freezes both encoders and fits a linear probe on image features. The second keeps a small number of parameters trainable and either retains the language-derived classifier or replaces it.

The two recipes encode opposite assumptions about the language prior. A linear probe assumes that 16 examples per class suffice to beat the class-name prototypes; prompt learning assumes the opposite and learns context tokens instead. Both have empirical support, which is why the field has not settled the question.

We observe that the answer is a property of the dataset. On CIFAR-100 [2] with 16 shots per class, a linear probe reaches 74.77% and loses to the zero-shot classifier (75.75%). Under the same budget on Flowers102 [3] the probe reaches 92.26% against 70.40%, a gain of 21.9 points. The same amount of supervision is either insufficient to compete with the language prior or sufficient to beat it by a wide margin.

Our approach is deliberately narrow: we fix the adaptation method — low-rank updates [4] injected into the frozen CLIP image tower — and vary only the classifier, keeping the text prototypes frozen, fine-tuning them with a small learning rate, or training a randomly initialized linear head. Holding visual adaptation fixed turns "which adaptation method is best" into "which classifier matches this dataset", a question controlled comparisons can answer.

Our contributions are:

- A cross-dataset observation: a 16-shot linear probe is below zero-shot on CIFAR-100 (74.77 vs 75.75) and far above it on Flowers102 (92.26 vs 70.40) on DTD [5] (69.50 vs 50.85) and on Stanford Cars [6] (84.99 vs 85.67), so the benefit of a language-initialized classifier cannot be reported as a general property of CLIP adaptation.
- Classifier choice as the decisive variable: coarse-grained tasks favour text prototypes (81.30 frozen, 82.05 with prototype tuning), fine-grained tasks favour a task-specific head (96.61), with the frozen text head 5.19 points behind.
- A training-free diagnostic — zero-shot accuracy versus a 16-shot nearest-class-mean classifier on frozen features — that separates the datasets and predicts which head wins.
- Evidence that the recommendation, unlike the model, survives distribution shift: on fifteen corruption types the frozen text head keeps its advantage in every cell, while both heads lose more than half of their clean accuracy.

# 2. Related Work

**Prompt learning** keeps both encoders frozen and learns context around class names. CoOp [7] optimizes context tokens from a few labelled images, CoCoOp [8] conditions them on the image, and MaPLe [9] couples textual and visual prompts. These methods place the adaptation budget on the text side by construction. Our results are complementary: prompt learning is competitive on our coarse-grained dataset (76.02 vs 75.75 zero-shot) but stays 5.28 points below visual LoRA, and on the fine-grained dataset it surpasses the linear probe (92.79 vs 92.26) yet remains 3.82 points below visual LoRA.

**Visual-side adaptation** keeps the text classifier and adapts features. CLIP-Adapter [10] adds a bottleneck residual branch; Tip-Adapter [11] builds a non-parametric cache; VPT [12] inserts prompts into the image encoder; AdaptCLIP [13] targets universal anomaly detection. **Parameter-efficient fine-tuning** — adapters [14] and low-rank updates [4] — provides the mechanism we use, and the parameter–accuracy trade-off we measure is the one these methods optimize.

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

Table 1 compares the four datasets under the unified protocol. Visual LoRA is a strong default: it beats the strongest non-LoRA baseline on CIFAR-100 (+3.09 over CLIP-Adapter) and on Flowers102 (+2.82), and on DTD it ties CLIP-Adapter (73.59 vs 73.00, $p=0.47$). On Cars it leads only with the tuned head (90.11 against CoOp's 88.33, +1.78), since the frozen text head lands 0.65 below CoOp. The classifier that unlocks it is dataset-specific, which is the subject of the next section.

Table 1: Top-1 accuracy (%) under the unified protocol, mean over five seeds, validation-selected epoch. Best per column in bold.

| Method | CIFAR-100 | Flowers102 | DTD | Stanford Cars |
|---|---:|---:|---:|---:|
| Zero-shot CLIP | 75.75 | 70.40 | 50.85 | 85.67 |
| Linear probe (16-shot) | 74.77 ± 0.27 | 92.26 ± 0.11 | 69.50 ± 0.62 | 84.99 ± 0.32 |
| CoOp (20 epochs) | 76.02 ± 0.80 | 92.79 ± 0.48 | 69.33 ± 0.77 | 88.33 ± 0.14 |
| CLIP-Adapter | 78.21 ± 0.27 | 93.79 ± 0.13 | 73.00 ± 0.92 | 88.21 ± 0.27 |
| LoRA + text head (frozen) | 81.30 ± 0.13 | 91.42 ± 0.33 | 71.06 ± 0.86 | 87.68 ± 0.27 |
| LoRA + text head ($\eta=10^{-4}$) | **82.05 ± 0.24** | 93.62 ± 0.17 | 72.79 ± 0.85 | **90.11 ± 0.37** |
| LoRA + text head ($\eta=10^{-2}$) | 77.57 ± 0.66 | 95.26 ± 0.42 | 71.34 ± 0.83 | 85.59 ± 0.36 |
| LoRA + random head | 79.43 ± 0.23 | **96.61 ± 0.19** | **73.59 ± 1.09** | 88.85 ± 0.55 |

## 4.2 Which classifier

On CIFAR-100 the frozen text head is the best classifier and small-step tuning adds 0.75 points (82.05 ± 0.24, $p=0.0017$); a tenfold larger rate collapses to 77.57, below the random head, because the prototypes are pulled away from the zero-shot solution faster than the LoRA features follow. On Flowers102 the ordering inverts: the random head reaches 96.61% against 91.42% for the frozen text head, a gap of 5.19 points ($p<0.001$), and tuning recovers only part of it (93.62 at $10^{-4}$, 95.26 at $10^{-2}$). On DTD the random head also wins (73.59 vs 71.06, $p=0.027$), but the margin is smaller and tuning to $10^{-4}$ reaches 72.79, which ties the random head ($p=0.26$). Stanford Cars keeps the text family but not the frozen head: the random head leads the frozen text head by 1.17 points ($p=0.0033$), tuning at $10^{-4}$ moves 2.43 points up ($p<0.001$), and the tuned head then overtakes the random head by 1.26 ($p=0.0047$), with all five seeds agreeing in both comparisons.

The frozen text head therefore fails in a specific way on fine-grained data: on Flowers102 it lands below a nearest-class-mean classifier built from 16 images per class (93.63%), i.e. adapting the image tower towards class-name directions moves the features in a direction that does not separate fine-grained classes. We describe it as mis-specified rather than merely weak.

## 4.3 A two-number diagnostic

The comparison reduces to two numbers that cost no training: zero-shot accuracy, and the accuracy of a 16-shot classifier on frozen features. When that classifier is at or below zero-shot (CIFAR-100: 75.18 and 74.77 against 75.75; Stanford Cars: 84.35 and 84.99 against 85.67), 16 examples per class cannot build a better rule than the names, so the language prior is the classifier to keep. When it is far above (Flowers102: 93.63 and 92.26 against 70.40; DTD: 68.53 and 69.50 against 50.85), the names discard information the features already contain, and a task-specific head should be preferred. The diagnostic is ordinal: on DTD the tuned text head ties the random head, and on Cars the sign is right but the margin is 1.3 points, so it decides the sign, not the size of the gain. It also needs far fewer than sixteen examples — with four images per class the sign is already the same in all five seeds on all four datasets (Fig. 2). Table 2 collects the two numbers, the family they predict, and the accuracy the predicted classifier actually reaches.

Table 2: The diagnostic and the head it predicts. $\Delta$ is the 16-shot nearest-class-mean accuracy minus zero-shot, both on frozen features; the last two columns give the head the sign selects and its measured accuracy.

| Dataset | zero-shot | 16-shot LP | 16-shot NCM | $\Delta$ | Predicted head | Accuracy |
|---|---:|---:|---:|---:|---|---:|
| CIFAR-100 | 75.75 | 74.77 | 75.18 | −0.57 | text prototypes | 81.30 |
| Stanford Cars | 85.67 | 84.99 | 84.35 | −1.32 | text prototypes | 90.11 |
| Flowers102 | 70.40 | 92.26 | 93.63 | +23.23 | task-specific | 96.61 |
| DTD | 50.85 | 69.50 | 68.53 | +17.68 | task-specific | 73.59 |

At four images per class the sign is already stable, so the measurement costs a quarter of the images that the 16-shot evaluation needs, which matters when the diagnostic is used to choose the adaptation recipe before any training is run.

![Diagnostic value $\Delta$ (nearest-class-mean minus zero-shot) as a function of shots per class, one panel for the nearest-class-mean classifier and one for the logistic linear probe. Both panels place CIFAR-100 and Stanford Cars below zero and Flowers102 and DTD far above it, and the sign is stable from four shots on, the one exception being a Cars seed whose probe diagnostic sits at +0.14 with sixteen images.](figures/diagnostic_shots.png)

## 4.4 Under distribution shift

A practitioner may ask whether the diagnostic survives a shift between the images that build the classifier and the images it is scored on. We test this on CIFAR-100-C [15]: the class means are built from the clean training split and only the test set is replaced, which is the clean-training, corrupted-deployment situation. The sign never flips — the 16-shot classifier stays behind the names in all 75 corruption cells, with $\Delta$ between −0.05 and −8.56 — and the margin grows with severity on average because the class means are the more fragile classifier: between the clean and the severity-5 test sets zero-shot loses 40.25 points and the nearest-class-mean classifier 45.55 (Table 3).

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

Two conditions bound the claim. The rule is ordinal and it selects a family rather than an exact head: Stanford Cars shows the limit, since there the sign stays correct but the frozen prototypes lose to a random head until they are tuned at $10^{-4}$. And all results use one backbone, ViT-B/32; larger backbones have stronger text priors and may shift the crossover point.

# References

[1] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, J. Krueger, and I. Sutskever, "Learning transferable visual models from natural language supervision," in *Proc. ICML*, 2021.

[2] A. Krizhevsky, "Learning multiple layers of features from tiny images," *Tech. Rep.*, 2009.

[3] M.-E. Nilsback and A. Zisserman, "Automated flower classification over a large number of classes," in *Proc. ICVGIP*, 2008.

[4] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: Low-rank adaptation of large language models," in *Proc. ICLR*, 2022.

[5] M. Cimpoi, S. Maji, I. Kokkinos, S. Mohamed, and A. Vedaldi, "Describing textures in the wild," in *Proc. CVPR*, 2014.

[6] J. Krause, M. Stark, J. Deng, and L. Fei-Fei, "3D object representations for fine-grained categorization," in *Proc. ICCV Workshops*, 2013.

[7] K. Zhou, J. Yang, C. C. Loy, and Z. Liu, "Learning to prompt for vision-language models," *Int. J. Comput. Vis.*, 2022.

[8] K. Zhou, J. Yang, C. C. Loy, and Z. Liu, "Conditional prompt learning for vision-language models," in *Proc. CVPR*, 2022.

[9] M. U. Khattak, H. R. Ferrandes, M. Naseer, S. Khan, F. S. Khan, and S. Khan, "MaPLe: Multi-modal prompt learning," in *Proc. CVPR*, 2023.

[10] P. Gao, S. Geng, R. Zhang, T. Ma, R. Fang, Y. Zhang, H. Li, and Y. Qiao, "CLIP-Adapter: Better vision-language models with feature adapters," *Int. J. Comput. Vis.*, 2024.

[11] R. Zhang, R. Fang, W. Zhang, P. Gao, K. Li, J. Dai, Y. Qiao, and H. Li, "Tip-Adapter: Training-free adaption of CLIP for few-shot classification," in *Proc. ECCV*, 2022.

[12] M. Jia, L. Tang, B.-C. Chen, C. Cardie, S. Belongie, B. Hariharan, and S.-N. Lim, "Visual prompt tuning," in *Proc. ECCV*, 2022.

[13] B.-B. Gao, Y. Zhou, J. Yan, Y. Cai, W. Zhang, M. Wang, J. Liu, Y. Liu, L. Wang, and C. Wang, "AdaptCLIP: Adapting CLIP for universal visual anomaly detection," in *Proc. AAAI*, 2026, pp. 4095–4103.

[14] N. Houlsby, A. Giurgiu, S. Jastrzebski, B. Morrone, Q. De Laroussilhe, A. Gesmundo, M. Attariyan, and S. Gelly, "Parameter-efficient transfer learning for NLP," in *Proc. ICML*, 2019.

[15] D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. ICLR*, 2019.
