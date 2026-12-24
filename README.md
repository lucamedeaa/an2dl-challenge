# Astronomical Image Classification under Distribution Shift

**AN2DL 2026–27 · Politecnico di Milano · 28-Team**

A data-centric computer vision study of ten-class astronomical image classification under class imbalance, contamination and photometric train–test shift. The competition dataset contains 4,328 labeled images and 14,736 unlabeled test images. We combine pretrained vision backbones, transductive teacher–student learning and shift-aware augmentation.

| Final private weighted F1 | Public weighted F1 | Historical OOF weighted F1 (20 models) |
| :---: | :---: | :---: |
| **0.8802** | **0.8818** | **0.8687** |

The public and private scores are reported by the team for the completed [Kaggle competition](https://www.kaggle.com/competitions/an2dl2627/leaderboard). The two selected submissions tied on the public split; the private score is the team-level final result. OOF scores are pooled over five group-aware validation folds.

## Approach

- **Data quality:** 4,328 labeled images → 3,995 after visual verification of contamination and one blank image; 3,639 near-duplicate groups for leakage-aware splitting.
- **Representation learning:** screened ten pretrained backbones; selected DINOv3 ConvNeXt-B (384 px) and SigLIP2 ViT-B (256 px).
- **Semi-supervised learning:** two rounds of fold-specific teacher–student training on labeled and unlabeled competition images, with calibrated, reliability-weighted soft labels.
- **Shift-aware training:** a photometric discriminator reached **0.9625 AUROC**; approximately 22% of training images were flagged as noisy versus 2% of test images. We introduced channel permutations, color jitter and class-independent noise injection, and excluded 3,060 chromatically anomalous test images from R1 pseudo-labels.
- **Inference:** dihedral test-time augmentation, five-fold probability averaging and arithmetic/geometric fusion.

## Final ensemble architectures

Each block consists of five separately trained fold-specific student models. At test time, each checkpoint averages the softmax probabilities of eight D4 views; the five checkpoint predictions are then averaged before the final fusion.

![R2 geometric ensemble: five DINOv3 and five SigLIP2 round-2 checkpoints, D4 test-time augmentation, five-fold means and equal-weight normalized geometric fusion.](docs/figures/ensemble-r2-geometric.svg)

Geometric fusion is computed in log space with a probability floor of `1e-12`.

![R1 and R2 uniform arithmetic ensemble: four backbone-round blocks of five checkpoints, D4 test-time augmentation, five-fold means and equal-weight arithmetic fusion.](docs/figures/ensemble-r1-r2-arithmetic.svg)

[Editable TikZ source](docs/figures/ensemble_architectures.tex) · [Regenerate the figures](docs/figures/README.md).

## Results

| Experiment | Weighted F1 (offline) | Public LB |
| --- | ---: | ---: |
| CNN ensemble (ENS07) | 0.8506 (hold-out) | 0.7995 |
| DINOv3 + SigLIP2 (60:40) | 0.8656 (OOF) | 0.8537 |
| First teacher–student ensemble (60:40) | 0.8692 (OOF) | 0.8571 |
| Shift-aware R1 geometric ensemble | 0.8654 (OOF) | 0.8802 |
| **R2 geometric ensemble (10 models)** | 0.8678 (OOF) | **0.8818** |
| **R1 + R2 uniform ensemble (20 models)** | 0.8687 (OOF) | **0.8818** |

**Key finding.** On the public split, shift-aware R1 geometric fusion reached 0.8802 versus 0.8571 for the earlier student ensemble, despite lower historical OOF F1. The 10-model and 20-model final ensembles tied at 0.8818; the 10-model variant uses half as many models. OOF-optimized weights increased OOF F1 to 0.8716 but reduced public F1 to 0.8792.

**Scope.** The pipeline uses unlabeled competition test images and is therefore transductive. Validation-based checkpoint selection, cross-fold calibration, single-seed evaluation and public-leaderboard feedback limit interpretation of the historical metrics. See [methodology and limitations](docs/methodology.md).

## Reproduce the analysis

With Python 3.11 or 3.12, from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/requirements-cpu.txt
python -m reproduction.replay --optimize
python -m unittest discover -s tests -v
```

The CPU replay validates the clean manifest, held-out fold coverage and probability matrices, and recomputes the final OOF ensemble scores from archived predictions. No dataset images, pretrained weights or accelerator are required for this step. The tests also verify the two archived submission CSVs against their uploaded copies; they do not regenerate test predictions. Full test-probability replay and retraining require separate inputs; see the [reproduction guide](reproduction/README.md).

## Repository

| Path | Purpose |
| --- | --- |
| [`reproduction/`](reproduction/) | Ten notebooks, training scripts, archived predictions and replay utilities |
| [`E04 – distribution shift`](reproduction/E04_distribution_shift.ipynb) · [`E05 – shift-aware training`](reproduction/E05_shift_aware_training.ipynb) · [`E06 – final ensembles`](reproduction/E06_iterative_self_training.ipynb) | Core experimental narrative |
| [`docs/methodology.md`](docs/methodology.md) | Experimental protocol, results and limitations |
| [`docs/code-review.md`](docs/code-review.md) | Code quality, validation checks and remaining reproducibility gaps |
| [`tests/`](tests/) | CPU regression and integrity tests |

## Authors

Luca Medea · Antonio Lauriano · Lorenzo De Simone · Nicola Iovino — team project for Artificial Neural Networks and Deep Learning, academic year 2026–27. See [individual contributions](docs/methodology.md#team-contributions).

## License

Original team code is licensed under [Apache-2.0](LICENSE). See [license scope](LICENSE-SCOPE.md) for exclusions and [NOTICE](NOTICE) for attribution.

Raw competition images and model checkpoints are not included. Replay artifacts contain competition-derived IDs, labels and predictions, which are not covered by the code license and remain subject to competition terms. Historical outputs are distinguished from the CPU replay.
