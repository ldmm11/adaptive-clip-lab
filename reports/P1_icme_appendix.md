---
title: "Supplementary Material for: When Does the Language Prior Help? A Study of Few-Shot CLIP Adaptation"
---

# A. Ablations of the visual adaptation

All rows use the CIFAR-100 16-shot protocol of the main paper (validation-selected epoch, five seeds) unless stated otherwise.

**Insertion site.** Adapting only the MLP projections recovers 81.10 ± 0.09 at 83% of the parameters of the full configuration, while adapting only the attention output projection gives 79.77 ± 0.68; the two sets are complementary but not additive in equal parts.

Table A1: Insertion positions (CIFAR-100, 5 seeds, validation selected).

| Variant | Trainable params | Top-1 | Δ vs both |
|---|---:|---:|---:|
| `out_proj` only | 147,456 | 79.77 ± 0.68 | −1.53 |
| MLP only | 737,280 | 81.10 ± 0.09 | −0.21 |
| both | 884,736 | 81.30 ± 0.13 | — |

**Rank and scaling.** At a fixed $\alpha/r$, doubling the rank from 8 to 16 adds 0.44 points ($p=0.0013$) for 884,736 extra parameters, while raising $\alpha$ from 16 to 32 at $r=8$ adds 0.30 points ($p=0.0002$); $\alpha=8$ gives 80.96 ± 0.25. The apparent benefit of a larger rank is therefore largely the update magnitude $\alpha/r$, not the extra subspace, and $r=8$, $\alpha=16$ sits at the knee of the curve.

**Which tower is adapted.** With the classifier frozen, adapting only the text tower gives 78.04 ± 0.34 on CIFAR-100, 95.03 ± 0.22 on Flowers102 and 73.24 ± 0.87 on DTD; adapting both towers jointly gives 81.70 ± 0.24, 95.09 ± 0.33 and 73.91 ± 0.61. The main-paper ordering (text prototypes best on CIFAR-100, task-specific head best on Flowers102 and DTD) is therefore not an artefact of freezing the text tower: on Flowers102 and DTD the text tower helps but does not close the gap, and on CIFAR-100 it is the image tower that carries the gain.

**Alternating schedules.** Alternating five epochs of visual adaptation with five of textual adaptation, as AdaptCLIP [13] reports for anomaly detection, is worse than joint training on all three datasets at the same ten-epoch budget: 81.41 ± 0.26 against 81.70 ± 0.24 on CIFAR-100, 92.75 ± 0.26 against 95.09 ± 0.33 on Flowers102 and 71.38 ± 0.79 against 73.91 ± 0.61 on DTD. A matched twenty-epoch comparison (10 + 10 alternating against 20 joint) gives the same ordering.

# B. Head ordering under corruption

Table B1: LoRA adapted on clean 16-shot CIFAR-100 and evaluated on CIFAR-100-C severity 5 (10,000 test images per corruption set; Top-1, mean ± std over five seeds).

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

# C. Further analyses

**Data efficiency.** Under the same protocol, CIFAR-100 reaches 76.91 ± 0.55 with one image per class, 77.83 ± 0.57 with two, 78.60 ± 0.51 with four, 79.75 ± 0.36 with eight and 81.30 ± 0.13 with sixteen. A single shot already exceeds zero-shot (75.75) by 1.16 points and the span between one and sixteen shots (+4.39) is larger than the span between the worst and the best classifier at sixteen shots (+2.62), which is why we fix the shot budget and vary only the classifier.

**Parameter budget.** The classifiers we compare cost 0 parameters (frozen text prototypes) or 51,300 (tuned prototypes, random head) against 884,736 for the visual LoRA, i.e. the head choice is not a capacity trade-off but a specification choice; a 936k-parameter configuration reaches 96.61 on Flowers102 while a 131,712-parameter feature adapter reaches 93.79.

**Per-class anatomy.** On DTD the per-class gain of the 16-shot classifier over the class names is uncorrelated with how close a class name is to its nearest neighbour in text space (Spearman $\rho=-0.014$, $p=0.93$), and the classes with the most ambiguous names do not gain more than the rest; the same holds on the other two datasets. The failure of the text head is therefore not a property of individual crowded class names.

**Prompt sensitivity.** All main numbers use one template. With a generic prompt ensemble the zero-shot level moves to 76.11 on CIFAR-100 and 70.95 on Flowers102, and a dataset-specific template adds +4.95 on DTD ("a {class} texture."), but the sign of the diagnostic is unchanged in every case, so the ordinal conclusion does not depend on prompt engineering.

# D. Limitations

The rule is ordinal and rests on four datasets of small images, only one of which (Stanford Cars, −1.32) sits near the boundary; there the sign still selects the language family, but the frozen prototypes lose to a random head until they are tuned, so the rule picks a family rather than an exact head. All results use ViT-B/32 and one prompt template. With five seeds the exact non-parametric tests cannot reach $p<0.05$, so we rely on paired $t$-tests and bootstrap intervals. The corruption study covers CIFAR-100 only.
