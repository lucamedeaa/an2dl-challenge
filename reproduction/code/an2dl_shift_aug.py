"""SHIFT pilot: training augmentation against the two train/test shifts that the CV cannot see.

Wrapper around an2dl_cv_convnext.py: it does NOT modify the trainer. It replaces get_transforms with
a version that inserts extra transforms into the TRAINING pipelines (real images and pseudo-labelled
test images), right before Normalize. Validation and test transforms are unchanged.

Shifts addressed (diagnosis of 6 Dec 2026):
  1. colour: about 20% of the test galaxies have colours that never occur in the training set
     (magenta, green, purple); the trainer profile d4rot has no colour augmentation at all;
  2. noise shortcut (Antonio, notebook D00): about 23% of the training images are noisy/bright/
     colour-imbalanced, almost only in classes 2, 3, 5, 6 (32-43%), and almost absent in the test.
     The network can learn "noisy image -> class 2/3/5/6". Adding the same kind of noise to images of
     ALL classes removes the correlation.

--shift-aug color       ColorShift only
--shift-aug colornoise  NoiseShortcutBreaker, then ColorShift
--exclude-ids FILE      optional: CSV with an `id` column; those images are removed from the TRAINING set
                        only (e.g. training images whose label is suspected to be wrong)

All other flags are passed unchanged to an2dl_cv_convnext.py. The chosen profile and its parameters
are written next to the run folder, in <out>_shift_aug.json.

Example (from the repository root):
    .venv\\Scripts\\python.exe -u an2dl_shift_aug.py --shift-aug color --fold 2 --model convnext_base.dinov3_lvd1689m ^
        --size 384 --amp --tta --test-modes both --pseudo-dir results/teacher_siglip_dinov3 ^
        --augmentation d4rot --pseudo-augmentation standardrot --out results/shift_pilot/color/fold_2
"""
import json
import random
import sys
from pathlib import Path

import torch
from torchvision import transforms
from torchvision.transforms import functional as TF

COLOR = {
    'p_perm': 0.5,                # random permutation of the RGB channels (identity included)
    'p_gain': 0.5, 'gain': (0.6, 1.4),   # independent gain per channel (magenta = low G, green = high G)
    'p_jitter': 0.8, 'hue': 0.5, 'saturation': (0.3, 1.7), 'brightness': (0.7, 1.2), 'contrast': (0.8, 1.2),
    'p_gray': 0.1,                # grayscale copy in the three channels
    'p_blur': 0.3, 'blur_sigma': (0.1, 0.6),  # the test is slightly smoother than the training set
}
NOISE = {
    'p': 0.3,
    'gamma': (0.5, 0.9),          # gamma < 1 lifts the background, like the bright noisy training images
    'sigma': (0.02, 0.08),        # independent Gaussian noise per pixel and channel (coloured noise)
}


class ColorShift:
    """Random colour changes on a [0, 1] tensor (C, H, W)."""

    def __init__(self, cfg=COLOR):
        self.cfg = cfg
        self.jitter = transforms.ColorJitter(brightness=cfg['brightness'], contrast=cfg['contrast'],
                                             saturation=cfg['saturation'], hue=cfg['hue'])

    def __call__(self, x):
        c = self.cfg
        if random.random() < c['p_perm']:
            x = x[torch.randperm(3)]
        if random.random() < c['p_gain']:
            g = torch.empty(3, 1, 1).uniform_(*c['gain'])
            x = (x * g).clamp(0, 1)
        if random.random() < c['p_jitter']:
            x = self.jitter(x)
        if random.random() < c['p_gray']:
            x = TF.rgb_to_grayscale(x, num_output_channels=3)
        if random.random() < c['p_blur']:
            x = TF.gaussian_blur(x, kernel_size=5, sigma=random.uniform(*c['blur_sigma']))
        return x.clamp(0, 1)


class NoiseShortcutBreaker:
    """With probability p: gamma brightening plus coloured Gaussian noise, for images of every class."""

    def __init__(self, cfg=NOISE):
        self.cfg = cfg

    def __call__(self, x):
        c = self.cfg
        if random.random() >= c['p']:
            return x
        x = x.clamp(0, 1) ** random.uniform(*c['gamma'])
        x = x + torch.randn_like(x) * random.uniform(*c['sigma'])
        return x.clamp(0, 1)


def extra_transforms(kind):
    if kind == 'color':
        return [ColorShift()]
    if kind == 'colornoise':
        return [NoiseShortcutBreaker(), ColorShift()]
    raise ValueError(f'Unknown --shift-aug {kind}')


def insert_before_normalize(compose, extra):
    steps = list(compose.transforms)
    idx = [i for i, t in enumerate(steps) if isinstance(t, transforms.Normalize)]
    if len(idx) != 1:
        raise RuntimeError('Expected exactly one Normalize in the training transform.')
    if not any(isinstance(t, transforms.ToTensor) for t in steps[:idx[0]]):
        raise RuntimeError('Expected ToTensor before Normalize in the training transform.')
    return transforms.Compose(steps[:idx[0]] + list(extra) + steps[idx[0]:])


def install(trainer, kind):
    original = trainer.get_transforms

    def get_transforms(*args, **kwargs):
        train, val = original(*args, **kwargs)
        return insert_before_normalize(train, extra_transforms(kind)), val

    trainer.get_transforms = get_transforms


def install_exclusion(trainer, path):
    """Drop the IDs listed in `path` (CSV with an `id` column) from the TRAINING set only.

    Validation and test are untouched. The trainer's own checks run first, on the full folds.
    """
    import pandas as pd
    ids = set(pd.read_csv(path, dtype={'id': str})['id'])
    original = trainer.load_folds

    def load_folds(*args, **kwargs):
        folds_path, train, val = original(*args, **kwargs)
        before = len(train.samples)
        keep = ~train.samples['id'].astype(str).isin(ids)
        train.samples = train.samples.loc[keep].reset_index(drop=True)
        print(f'Excluded from training: {before - len(train.samples)} images listed in {path} '
              f'(validation unchanged: {len(val.samples)} images)', flush=True)
        return folds_path, train, val

    trainer.load_folds = load_folds


def pop_flag(argv, name, required=True):
    if name not in argv:
        if required:
            raise SystemExit(f'{name} is required (color or colornoise)')
        return None
    i = argv.index(name)
    value = argv[i + 1]
    del argv[i:i + 2]
    return value


def run():
    kind = pop_flag(sys.argv, '--shift-aug')
    exclude = pop_flag(sys.argv, '--exclude-ids', required=False)
    extra_transforms(kind)  # validates the name before the long imports
    import an2dl_cv_convnext as trainer
    install(trainer, kind)
    if exclude:
        install_exclusion(trainer, exclude)
    if '--out' in sys.argv:
        # Written NEXT TO the run folder (e.g. color/fold_2_shift_aug.json): the trainer refuses to start
        # in a new output folder that already contains files it does not recognize.
        out = Path(sys.argv[sys.argv.index('--out') + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {'shift_aug': kind, 'color': COLOR, 'noise': NOISE if kind == 'colornoise' else None,
                   'where': 'training transforms only (real and pseudo-labelled), right before Normalize',
                   'exclude_ids': exclude}
        (out.parent / f'{out.name}_shift_aug.json').write_text(json.dumps(payload, indent=2))
    print(f'SHIFT augmentation: {kind}', flush=True)
    trainer.train_member()


if __name__ == '__main__':
    # Import this file as a module, so that DataLoader workers (spawn on Windows) find the
    # augmentation classes as an2dl_shift_aug.ColorShift and not as __main__.ColorShift.
    import an2dl_shift_aug
    an2dl_shift_aug.run()
