# AN2DL Challenge 2026-2027

## Setup

Run the following commands from the repository root.

```bash
uv sync
mkdir -p data/raw
unzip -q ~/Downloads/an2dl2627.zip -d data/raw
```

The original competition dataset is not tracked by Git.

## Dataset Usage

```python
from pathlib import Path
from src.data import GalaxyDataset

ROOT = Path.cwd()  # Repository root

train_dataset = GalaxyDataset(ROOT, split="train", policy="clean")
val_dataset = GalaxyDataset(ROOT, split="validation")
```

### Available Datasets

| Split | Policy | Samples |
|---|---|---:|
| `train` | `clean` | 3,196 |
| `train` | `strict_clean` | 2,479 |
| `validation` | — | 799 |
| `strict_validation` | — | 610 |
| `test` | — | 14,736 |

Pass model-specific preprocessing or augmentation through the `transform` parameter.

The loader returns `(image, label)` for labeled samples and `(image, id)` for test samples.

Use the same primary validation set across experiments and report weighted F1. The strict validation subset provides an additional diagnostic metric.

## Data Preparation

The versioned CSV files in `data/` define quality annotations, cleaning policies and the fixed group-aware validation split:

- `alien_annotations.csv`: manual contamination annotations.
- `train_manifest.csv`: sample quality flags and cleaning policies.
- `validation_split.csv`: fixed training and validation assignments.

Original images and labels remain unchanged. The raw dataset is not currently supported as a training policy by the shared loader.

### Reproducibility

To reproduce the exploratory data analysis:

```bash
uv run python src/an2dl_eda.py \
    --source data/raw \
    --output data/processed/eda_results
```

Then run `notebooks/01_data_cleaning.ipynb` from top to bottom using the project environment.

The notebook uses the stored manual annotations and regenerates the dataset manifest and validation split. The first run may download pretrained EfficientNet-B0 weights.

Statistical corruption flags do not prove that a sample is invalid. The group-aware split reduces detected near-duplicate leakage but does not guarantee that all related images have been identified.

Keep the committed validation split fixed for all training comparisons.
