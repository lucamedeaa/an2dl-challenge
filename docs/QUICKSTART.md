# Quickstart — fixed split
After integrating feature/data-cleaning into main and extracting the official Kaggle dataset into data/raw, install dependencies with uv sync (local) or use the existing CUDA runtime in Colab.

Smoke test (CUDA example, run from repository root):

```bash
python -u an2dl_cnn_ensemble_lean.py --member --root . --out results/smoke_resnext --arch resnext50 --size 224 --batch-size 16 --seed 123 --amp --tta --smoke
```

For a real run use a new output directory. Example C01 (CUDA):

```bash
python -u an2dl_cnn_ensemble_lean.py --member --root . \
  --out results/C01_resnext50 --arch resnext50 --policy clean \
  --size 224 --batch-size 16 --workers 2 --seed 123 \
  --head-epochs 3 --partial-epochs 0 --epochs 25 \
  --head-lr 1e-3 --backbone-lr 5e-5 --fine-head-lr 1e-4 \
  --weight-decay 1e-4 --dropout 0.30 --label-smoothing 0.05 \
  --patience 9 --augmentation standard --weighted --metric weighted_f1 \
  --checkpoint-every 3 --amp --tta
```

On Colab set --out to a unique persistent Google Drive path. On MPS omit --amp. For an interrupted run with a valid last.pt use the identical command with --resume. Do not resume a smoke directory. The trainer currently requires fixed split counts; the CV implementation is a separate planned task, not part of this package.

The baseline CSVs in baselines/predictions are from actual prior runs; baselines/metrics.csv records the individual metrics. R02, F04, F07 have TTA exports only in this package; H01–H03 include standard and TTA. Original configs/checkpoints and exact historical training code (especially F07 layerwise) must be collected separately from the training Drive. The inference script included here is specific to R02/F07, not a generic exporter for all new architectures. The verification script expects validation_reference_R02_F07.csv in repository root and checkpoints/R02_resnet50_higher_lr and checkpoints/F07_densenet121_layerwise.
