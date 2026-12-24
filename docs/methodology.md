# Experimental methodology

## Task and protocol

Classify 256×256 RGB astronomical images into ten classes. The original training set contained 4,328 examples (83–744 per class); the unlabeled competition test set contained 14,736 examples. The competition metric is **support-weighted F1**. Test images were used without their ground-truth labels for the competition's transductive self-training and shift analysis.

EfficientNet-B0 embeddings (cosine threshold 0.70) retrieved contamination candidates for manual inspection. We excluded 332 confirmed contaminated images and one blank image. Near-duplicate groups were formed through connected components of mean-centered, L2-normalized 32×32 grayscale representations (cosine threshold 0.98 plus three visually verified pairs). The resulting 3,995 retained images form 3,639 groups. Evaluation used a fixed stratified group-aware hold-out and later five group-aware folds. Detected duplicates do not cross folds; undetected correlations remain possible.

## Experiment sequence

| Phase | Main question | Evidence (weighted F1 unless noted) |
| --- | --- | --- |
| E01 | How far can supervised CNN transfer learning go? | ENS07: 0.8506 hold-out / 0.7995 public; large gap motivated CV. |
| E02 | Does stronger representation learning help? | Same ConvNeXt-B recipe: 0.8335 ImageNet-22k vs 0.8526 DINOv3 OOF; DINOv3 + SigLIP2: 0.8656 OOF / 0.8537 public. |
| E03 | Can unlabeled images improve generalization? | Fold-specific student ensemble: 0.8692 OOF / 0.8571 public. |
| E04 | What explains the validation gap? | Photometric discriminator AUROC 0.9625; brightness matching reduced student-ensemble F1 to 0.8589. SKY normalization yielded up to 0.8592 public. Prior correction degraded public F1 to 0.8449. |
| E05 | Can we break photometric shortcuts? | Colornoise and anomalous pseudo-label filtering: DINOv3 fold-2 pilot reached 0.8719 public (0.8554 fold-2 TTA). |
| E06 | Does iterative self-training and aggregation help? | R2 geometric: 0.8678 OOF / 0.8818 public; uniform R1+R2 arithmetic: 0.8687 OOF / 0.8818 public. |

Scores from distinct evaluation protocols are marked explicitly and should not be treated as directly interchangeable. The two final submissions were selected before the private leaderboard was revealed. Final team private leaderboard weighted F1: 0.8802 (reported by the team); no per-submission private score is asserted.

## Final system

```mermaid
flowchart LR
    A[Clean labeled images] --> B[Group-aware CV]
    B --> C[Fold-specific DINOv3 + SigLIP2 teachers]
    U[Unlabeled test images] --> C
    C --> D[R1 soft labels + anomaly filtering]
    A --> E[R1 shift-aware students]
    D --> E
    E --> F[R2 geometric teacher + calibration]
    A --> G[R2 shift-aware students]
    F --> G
    E --> H[Uniform R1 + R2 arithmetic fusion]
    G --> H
    G --> I[R2 geometric fusion]
```

Each fold's backbone training uses its training split and unlabeled-image pseudo-labels. Students start from pretrained weights and use AdamW, head warm-up, fine-tuning, early stopping and stronger augmentations. Colornoise changes the color channels and introduces class-independent synthetic noise; R1 pseudo-label filtering excluded 3,060 anomalous test images. R2 generated new calibrated soft labels for all test images.

At inference, D4 test-time augmentation is averaged within each model, then probabilities across five folds within each backbone and round. The R2 geometric ensemble uses normalized geometric mean with equal backbone weights; the R1+R2 arithmetic ensemble uses equal weights across four backbone/round blocks.

## Limitations

- The pseudo-label pipeline is transductive; results do not establish inductive generalization to entirely unseen domains.
- Group-aware CV addresses detected duplicate leakage. A fold's teacher network excludes its validation labels, but calibration on other fold models' OOF predictions can indirectly depend on these labels. A strictly isolated outer-CV assessment would require nested calibration and teachers trained only within each outer training set.
- Most experiments used one seed. Fold dispersion is not independent-seed uncertainty; image-level bootstrap intervals ignore within-group dependence.
- Public leaderboard feedback influenced model selection. OOF-selected weights did not generalize better to public test. Private results should not be treated as a fresh independent external-domain study.
- Model and augmentation changes are partly coupled; additional controlled ablations are needed to identify causal effects. No hardware latency benchmark is claimed.
- Missing large replay inputs, pretrained/checkpoint availability and historical version differences constrain full retraining; see the reproduction guide.

## Selected references

- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Liu et al., *A ConvNet for the 2020s*, CVPR 2022.
- Xie et al., *Self-training with Noisy Student improves ImageNet classification*, CVPR 2020.
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024.
- Siméoni et al., *DINOv3*, 2025.
- Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features*, 2025.
- Lipton et al., *Detecting and Correcting for Label Shift with Black Box Predictors*, ICML 2018.
