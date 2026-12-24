# Code review and validation

This review covers all ten submitted notebooks, their archived replay inputs, and the 33 supporting Python scripts. The portfolio is a cleaned presentation of the original project, not a new experiment or a claim of fully reproduced GPU training.

## Findings and changes

| Priority | Finding | Resolution |
| --- | --- | --- |
| High | Several ensemble notebooks matched row positions or only image IDs, without checking labels, probability validity or held-out fold membership. A stale prediction file could silently distort F1. | Strengthened notebook alignment checks; added independent E06 replay validating IDs, labels, groups, fold coverage, finite nonnegative normalized probabilities and ensemble weights. |
| High | The submitted notebook archive contains results but omits 40 large replay inputs. E04/E05/E06 crashed when optional inputs were absent; E04 D00 requires an external statistics table. | Added explicit availability checks for optional E04/E05/E06 analyses, preserving the original numerical recipe when the files are present. Documented required inputs and capability boundaries. |
| High | Fold-specific gradient updates exclude corresponding validation labels, but validation-based checkpoint selection and early stopping expose the validation scores; calibration on other fold models’ OOF predictions can depend indirectly on those labels. | Documented the methodological limitation. Strict outer-fold isolation requires nested model selection and teacher/calibration fitting and a new experimental run; historical scores are not changed. |
| Medium | Fold generation overwrote the archived CV manifest; E06 regenerated submissions in the same folder as archived files. | Fold notebook now verifies the generated split against the committed manifest; generated test submissions use an ignored `generated/` directory. |
| Medium | Training and replay require different dependencies and accelerators. Original notebooks include GPU/Colab/Kaggle-specific code. | Added a pinned CPU replay environment; kept historical training scripts and configurations separate. C04 remains a historical GPU notebook, not a portable CPU workflow. |
| Medium | A single shared validation split and one seed do not quantify uncertainty across experimental repetitions. Image-level bootstrap ignores near-duplicate group dependence. | Preserve reported results; recommend multi-seed group-aware evaluation and group bootstrap in future work. |
| Low | Notebook outputs included large plots/raw-image grids and paths specific to individual workstations. | Removed embedded images from notebook outputs, retained compact historical text/tables, and normalized workstation `root`/`out` paths. Prediction CSVs and training script bytes were retained. Two residual workstation paths in historical output were normalized in the final review. |

## Verification performed

- All 33 Python training/evaluation scripts compile. The historical EfficientNet notebook uses IPython shell commands and cell magics; it is not plain Python. No training was launched.
- Executed seven CPU notebook code-cell sequences against the supplied archive: 00b, E01 CNN, E02, LD, E04, E05 and E06. Optional unavailable sections in E04/E05/E06 were skipped as documented. This used a headless Python/IPython runner, not a fresh GPU or Jupyter server.
- Recomputed E06 pooled OOF scores from archived fold predictions and reproduced all six reported scores to four decimals, including the historical constrained OOF weight grid search: 0.8575, 0.8646, 0.8654, 0.8678, 0.8687, 0.8716.
- Verified exact CV manifest SHA-256 `e61d2679414c72a9b55819c9bcfbcf0bab4ee3db9e1081becd6780d47d1878e7` and confirmed 3,995 unique held-out IDs, 3,639 groups, five folds, no detected group crossing folds.
- Final review compared all 33 archived training/evaluation scripts, 99 artifact CSVs and four submission CSVs byte-for-byte against the submitted archive. Both selected submission files match their uploaded copies exactly (14,736 unique test IDs each).
- CPU regression suite: 13 tests, including the sixth grid-search score, invalid cleaning policies, missing prediction columns, and changed submission detection.
- Checked that original notebook cells contain no saved error outputs; historical figures omitted from portfolio notebooks can be regenerated when inputs are available.
- The original R2 fold-0 pseudo-label file has an unresolved byte-level SHA-256 discrepancy documented in the submitted materials. Reproduced OOF results do not resolve this provenance gap.

## Remaining work

A complete retraining audit needs authorized access to the competition images, separate replay archive and historical checkpoints/weights. Exact test submission regeneration and SHIFT02 feature-discriminator refitting were not independently executed here; the notebook retains the original results and commands. The GitHub CI workflow is intended to run the CPU checks, not train the 20 models.

## Publication hygiene

The reachable pre-publication Git history was audited separately from the current checkout. Historical embedded image outputs, input-derived standalone figures and internal planning documents were removed, and workstation-specific paths were normalized. The original code, commit messages, author attribution and experimental replay inputs were preserved (except for the documented path normalization). Numerical validation results were not changed.

Replay CSVs contain competition-derived identifiers, ground-truth training labels and predictions, not raw images or test ground-truth labels. The [Apache-2.0 license](../LICENSE) covers only [original team code](../LICENSE-SCOPE.md); it does not license the competition-derived data, third-party materials or historical notebook outputs.
