# Astronomical Image Classification under Distribution Shift

**AN2DL 2026–27 · Politecnico di Milano · 28-Team**

A data-centric computer vision study on classifying astronomical images under severe class imbalance, contamination and photometric train–test shift. We fine-tuned pretrained vision backbones, used fold-specific soft pseudo-labels and calibrated reliability weights, and compared shift-aware augmentation and ensemble aggregation.

| Private test weighted F1 | Public test weighted F1 | Best selected ensemble (OOF) |
| :---: | :---: | :---: |
| **0.8802** | **0.8818** | **0.8687** |

Private/public scores are from the completed [Kaggle competition](https://www.kaggle.com/competitions/an2dl2627/leaderboard); the OOF score is pooled over five group-aware validation folds. The two selected submissions tied on the public split. The private score is the team's final leaderboard score, not a separately verified score for each submission.

## Approach

- **Data quality:** 4,328 labeled images → 3,995 after visual verification of contamination and one blank image; 3,639 near-duplicate groups for leakage-aware splitting.
- **Representation learning:** screened ten pretrained backbones; selected DINOv3 ConvNeXt-B (384 px) and SigLIP2 ViT-B (256 px).
- **Semi-supervised learning:** two rounds of fold-specific teacher–student training on labeled and unlabeled competition images, with calibrated, reliability-weighted soft labels.
- **Robustness:** diagnosed photometric distribution shift (domain classifier AUROC **0.9625**); introduced channel permutations, color jitter and class-independent noise injection, and filtered anomalous pseudo-labels in R1.
- **Inference:** dihedral test-time augmentation, five-fold probability averaging and arithmetic/geometric fusion.

## Results

| Experiment | Weighted F1 (offline) | Public LB |
| --- | ---: | ---: |
| CNN ensemble (ENS07) | 0.8506 (hold-out) | 0.7995 |
| DINOv3 + SigLIP2 (60:40) | 0.8656 (OOF) | 0.8537 |
| First teacher–student ensemble (60:40) | 0.8692 (OOF) | 0.8571 |
| Shift-aware R1 geometric ensemble | 0.8654 (OOF) | 0.8802 |
| **R2 geometric ensemble (10 models)** | 0.8678 (OOF) | **0.8818** |
| **R1 + R2 uniform ensemble (20 models)** | 0.8687 (OOF) | **0.8818** |

The shift-aware interventions improved public performance despite little improvement on ordinary validation. The 10-model and 20-model final ensembles achieved identical public scores; the former uses half as many models. OOF-optimized weights increased OOF F1 to 0.8716 but reduced public F1 to 0.8792, illustrating selection risk under shift.

## Reproduce the analysis

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r reproduction/requirements-cpu.txt
python -m reproduction.replay
python -m unittest discover -s tests -v
```

The CPU replay validates the clean manifest, held-out fold coverage and probability matrices, and recomputes the final OOF ensemble scores from archived predictions. No dataset images, pretrained weights or accelerator are required for this step. Full test-probability replay and retraining require separate inputs; see the [reproduction guide](reproduction/README.md).

## Repository

| Path | Purpose |
| --- | --- |
| [`reproduction/`](reproduction/) | Ten experiment notebooks, historical training scripts, archived predictions, and replay utilities |
| [`docs/methodology.md`](docs/methodology.md) | Experimental protocol, results and limitations |
| [`docs/code-review.md`](docs/code-review.md) | Code quality, validation checks and remaining reproducibility gaps |
| [`tests/`](tests/) | CPU regression and integrity tests |

## Authors

Luca Medea · Antonio Lauriano · Lorenzo De Simone · Nicola Iovino — team project for Artificial Neural Networks and Deep Learning, academic year 2026–27.

Competition data and model checkpoints are not redistributed. The code and research artifacts are provided as a project record; external data and model licenses apply. Historical outputs and new CPU replay results are distinguished throughout the repository.
