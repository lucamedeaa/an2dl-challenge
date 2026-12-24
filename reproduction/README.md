# AN2DL 2026–27 Challenge — 28-Team

Reproducibility material accompanying the challenge report. Run notebooks from this `reproduction/` directory, not from the repository root. Text and tables saved in the notebooks are historical outputs; embedded figures were removed for a compact portfolio. The evaluation metric is weighted F1. H denotes the fixed group-aware hold-out; CV denotes pooled out-of-fold predictions over five folds; F2 denotes a fold-2 pilot.

## Notebook index

| Notebook | Contents |
|---|---|
| `00a_data_cleaning.ipynb` | Data inspection, cleaning, duplicate grouping and fixed hold-out; historical execution with raw images. |
| `00b_cv_folds.ipynb` | Group-aware cross-validation construction and fold manifest. |
| `E01_cnn_baselines.ipynb` | CNN transfer learning, fixed hold-out and CV ensembles. |
| `E01_C04_efficientnet_b3.ipynb` | Original executed EfficientNet-B3 training and complementarity analysis. |
| `E02_backbone_selection.ipynb` | Foundation-model screening, DINOv2 students and backbone comparison. |
| `LD_backbones_teacher_student_shift.ipynb` | E02/E03 backbone selection and teacher–student results, and supporting E04 experiments. |
| `E04_D00_shift_diagnosis.ipynb` | Image statistics, distribution shift and per-class errors. |
| `E04_distribution_shift.ipynb` | RADIO, photometric discriminator, normalization and adaptation. |
| `E05_shift_aware_training.ipynb` | Rotation, masking, Colornoise and pseudo-label filtering pilots. |
| `E06_iterative_self_training.ipynb` | Iterative teacher–student training, aggregation, weight selection and final submissions. |

`code/` contains training and evaluation scripts; `artifacts/` contains saved predictions, available configurations, logs and intermediate inputs. `submissions/` contains the two selected final CSVs as supplied with the challenge archive; `submissions/kaggle_uploaded/` keeps the files exactly as uploaded to Kaggle. The RADIO Python scripts under `code/radio/` preserve the code and Markdown of historical, unexecuted Kaggle source templates; they are not additional evaluation notebooks.

## Large replay inputs (separate archive)

In the original challenge handover, the 40 input files larger than 1 MB (fold-level test probabilities and pseudo-labels of E05/E06, the SHIFT02 feature tables of E04 and the image-statistics table of E04 D00) were distributed separately as `28-Team_Replay_Artifacts.zip` (request access from the project authors if permitted).

Extract it in the directory containing this README; it restores the files under `artifacts/` with the same paths. Most text and tabular outputs are retained; archived figures are omitted. The separate archive is required for full photometric, pseudo-label and submission replay. Optional missing-file sections in E04, E05 and E06 are skipped explicitly; E04 D00 still requires the separate statistics table.

## 1. Replay archived results

Open a terminal in the directory containing this README. The CPU OOF replay is available from the repository root after installing `requirements-cpu.txt` (`python -m reproduction.replay --optimize`). Use Python 3.11 or 3.12 (suggested environment, not a reconstruction of every original runtime):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python -m jupyter lab
```

Open the notebooks from this directory. The notebooks retain historical text/table outputs. For the artifact-based analyses (00b, E01 CNN, E02, LD, E04 D00, E04 distribution shift, E05 and E06), keep `RUN_TRAINING = False` wherever present. These analyses recompute weighted F1 and ensemble predictions from archived probabilities or use explicitly identified saved experimental outputs. No GPU is required for the numerical replay. Run in a disposable copy if preserving the supplied outputs and manifests is important. Notebook 00a requires the original images and PyTorch; C04 preserves its original GPU execution and is not an artifact-only replay.

## 2. Prepare inputs for retraining

Obtain the original competition dataset separately and extract it to a directory containing `train/`, `test/`, `train.csv` and `sample_submission.csv`. Raw images and model checkpoints are not included. Install a compatible PyTorch/torchvision build for the selected accelerator, then install the additional dependencies:

```bash
python -m pip install -r requirements-training.txt
python prepare_training.py --raw-dir /absolute/path/to/extracted/dataset
```

`prepare_training.py --check` is read-only. Without `--check`, the script stages archived manifests and pseudo-labels at the relative paths expected by the trainers and creates raw-dataset directory links. It refuses to overwrite different existing inputs. The staged copies are not needed for CPU replay. Run `python prepare_training.py --check --raw-dir /absolute/path/to/extracted/dataset` first; this check is expected to report missing archived inputs until the separate artifact archive has been restored.

Most historical commands run with `code/` as their working directory (and `--root .` where applicable). Use the commands and configurations documented in the corresponding notebooks and enable `RUN_TRAINING` only for the runs intended to be repeated. Training needs suitable GPU memory, access to the named pretrained model weights and compatible CUDA/library builds. For 00a, run from the submission root after staging the dataset; the original annotations are in `data/alien_annotations.csv`. C04's original notebook expects the trainer in its working directory: execute its historical training commands from `code/` with the staged dataset, or use the original repository layout. Its optional complementarity analysis additionally requires the reference and candidate prediction files at the paths expected by `an2dl_complementarity.py` (inspect its CLI with `--help`). RADIO's Python source templates use the historical Kaggle working paths and require the corresponding reference inputs and model weights; they are not drop-in local CPU notebooks.

Available historical configs record different PyTorch environments (including 2.11.0+cu130 and 2.15.0+cu132) and corresponding torchvision builds; timm 1.0.31 is recorded for the Colornoise/CV runs. The dependency files are practical environment specifications, not a single exact historical lockfile. The photometric-discriminator replay uses scikit-learn 1.8.0. Use the original recorded versions where exact numerical reproduction is needed.

## 3. Provenance and reproduction scope

- Archived probabilities are the basis for the numerical replay; replay does not imply newly trained networks. C04 retains original executed outputs (including weighted F1 0.8274); its individual prediction files are not included in the original archive. LD preserves historical command/output records separately under `artifacts/LD/`.
- R1 pseudo-labels and the initial teacher were recovered from team archives; X06/X07 inputs match the recorded pseudo-label SHA-256. For R2, the archived fold-0 pseudo-label CSV differs in SHA-256 from the historical training configuration. E06 documents the numerical reproduction and the unresolved byte-level provenance discrepancy.
- The SHIFT02 implementation reproduces the discriminator on saved photometric features. The included photometry source is recovered from a later compatible experiment; the exact original SHIFT02 raw-image extractor implementation and raw-image numerical replay are not independently certified.
- Some historical supporting diagnostics need checkpoints, intermediate outputs or the original execution environment. Not every historical configuration or intermediate is available. The included scripts and saved outputs are not a guarantee of bitwise-identical retraining across hardware or software versions. Workstation-specific `root` and `out` paths in config displays and two historical output paths were normalized. Model parameters, training script bytes and prediction CSVs were not changed.
- The selected final submissions are `submissions/dinov3_siglip2_r2_5fold_geo_50_50_tta.csv` and `submissions/R1R2_equal_arith.csv`. With the separate fold test probabilities installed, E06 writes regenerated submissions under `generated/submissions/` and recomputes their label decisions from the archived test probabilities and compares them, image by image, with the uploaded copies in `submissions/kaggle_uploaded/`.
