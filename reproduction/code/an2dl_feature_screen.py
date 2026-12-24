"""Representation screening: frozen pretrained backbones + linear probe on the canonical CV folds.

For every timm backbone the weights stay frozen (transfer learning / feature extraction):
  1. pooled features are extracted for the clean training images (view 0 and the mean of
     the eight D4 views), optionally also for the test images, and cached as .npz;
  2. a logistic regression is trained on four folds and predicts the fifth, for the five
     folds of cv_folds.csv, giving out-of-fold (OOF) probabilities for all clean images;
  3. the probe is compared with reference OOF predictions (for example the ConvNeXt and
     DenseNet CV blocks): weighted F1, F1 on classes 0/5/6/7, disagreement, reference
     errors it gets right, and the change when it is added to the reference ensemble.

A linear probe ranks representations, it does not replace fine-tuning: use it to choose
which backbones deserve a full CV fine-tuning run.

Example:
    python -u an2dl_feature_screen.py --root . --out results/screening \
        --models vit_base_patch16_siglip_256.v2_webli vit_base_patch16_dinov3.lvd1689m \
        --reference results/cv_convnext_base/aggregate/oof_tta.csv \
        --reference results/cv_densenet121/aggregate/oof_tta.csv
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PROBS = [f'p_{i}' for i in range(10)]
FOCUS = [0, 5, 6, 7]
EXCLUDED_TAGS = ('sat493m', 'sat_', 'satellite', 'galaxy', 'zoobot')


class Images(Dataset):
    def __init__(self, folder, ids, transform):
        self.folder, self.ids, self.transform = folder, ids, transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.folder / f'{self.ids[index]}.png') as image:
            return self.transform(image.convert('RGB'))


def model_transform(model, size=None):
    # Plain resize to the network input, no center crop: the context around a galaxy matters.
    cfg = model.pretrained_cfg
    side = size or cfg.get('input_size', (3, 224, 224))[-1]
    mode = InterpolationMode.BICUBIC if cfg.get('interpolation') == 'bicubic' else InterpolationMode.BILINEAR
    return transforms.Compose([transforms.Resize((side, side), interpolation=mode, antialias=True),
                               transforms.ToTensor(),
                               transforms.Normalize(cfg.get('mean', (0.485, 0.456, 0.406)), cfg.get('std', (0.229, 0.224, 0.225)))]), side


def create_backbone(name, pretrained, size=None):
    """Frozen backbone with pooled features; ViTs get resized position embeddings when size is set."""
    if size:
        try:
            return timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=size)
        except TypeError:
            pass
    return timm.create_model(name, pretrained=pretrained, num_classes=0)


@torch.inference_mode()
def extract(model, loader, device, views):
    """Return (view-0 features, mean of the D4 views) as float32 arrays."""
    first, mean = [], []
    for i, x in enumerate(loader):
        x = x.to(device, non_blocking=True)
        feats = []
        for flip in (False, True):
            z = x.flip(-1) if flip else x
            for k in range(4):
                if len(feats) == views:
                    break
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    f = model(torch.rot90(z, k, (-2, -1)))
                feats.append(f.float())
        stack = torch.stack(feats)
        first.append(stack[0].cpu().numpy())
        mean.append(stack.mean(0).cpu().numpy())
        if (i + 1) % 50 == 0:
            print(f'  {(i + 1) * loader.batch_size}/{len(loader.dataset)}', flush=True)
    return np.concatenate(first), np.concatenate(mean)


def probe_oof(features, labels, folds, c):
    oof = np.zeros((len(labels), 10))
    for k in sorted(np.unique(folds)):
        train, val = folds != k, folds == k
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
        clf.fit(features[train], labels[train])
        oof[np.ix_(val, clf.classes_)] = clf.predict_proba(features[val])
    return oof


def scores(y, probs):
    pred = probs.argmax(1)
    per_class = f1_score(y, pred, labels=FOCUS, average=None, zero_division=0)
    return {'weighted_f1': float(f1_score(y, pred, average='weighted')),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            **{f'f1_c{c}': float(v) for c, v in zip(FOCUS, per_class)}}


def compare(y, probe, reference):
    """Complementarity of the probe with the reference ensemble (uniform mean of references)."""
    n_ref = reference.shape[0]
    ref_mean = reference.mean(0)
    ref_pred, probe_pred = ref_mean.argmax(1), probe.argmax(1)
    joined = (ref_mean * n_ref + probe) / (n_ref + 1)
    return {'disagree_ref': float((probe_pred != ref_pred).mean()),
            'ref_errors_right': int(((probe_pred == y) & (ref_pred != y)).sum()),
            'ref_errors': int((ref_pred != y).sum()),
            'ref_f1': float(f1_score(y, ref_pred, average='weighted')),
            'ref_plus_probe_f1': float(f1_score(y, joined.argmax(1), average='weighted'))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--models', nargs='+', required=True, help='timm model names with pretrained tag')
    ap.add_argument('--size', type=int, default=None, help='Override the input size of every model')
    ap.add_argument('--folds-file', default='data/cv_folds.csv')
    ap.add_argument('--reference', type=Path, action='append', default=[], help='OOF CSV (id,label,...,p_0..p_9); repeatable')
    ap.add_argument('--views', type=int, default=8, choices=range(1, 9), help='D4 views averaged for the TTA features')
    ap.add_argument('--test', action='store_true', help='Also cache test features (view 0 and D4 mean)')
    ap.add_argument('--c', type=float, default=1.0, help='Inverse L2 strength of the logistic regression, same for all models')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true', help='Few images per fold, random weights; checks the pipeline only')
    a = ap.parse_args()

    device = torch.device(a.device)
    folds = pd.read_csv(a.root / a.folds_file).sort_values('id').reset_index(drop=True)
    if a.smoke:
        folds = folds.groupby('fold').head(20).reset_index(drop=True)
    ids, y, fold = folds.id.tolist(), folds.label.to_numpy(), folds.fold.to_numpy()
    references = []
    for path in a.reference:
        ref = pd.read_csv(path).set_index('id').loc[ids]
        if (ref.label.to_numpy() != y).any():
            raise ValueError(f'{path}: labels differ from the fold manifest.')
        references.append(ref[PROBS].to_numpy())
    reference = np.stack(references) if references else None
    a.out.mkdir(parents=True, exist_ok=True)
    summary_path = a.out / 'screening_summary.csv'
    test_ids = pd.read_csv(a.root / 'data/raw/sample_submission.csv', dtype={'id': str}).id.tolist() if a.test else []

    for name in a.models:
        if any(tag in name.lower() for tag in EXCLUDED_TAGS):
            print(f'SKIP {name}: domain-specific weights are not allowed by the challenge rules.', flush=True)
            continue
        slug = name.replace('/', '_')
        cache = a.out / f'features_{slug}.npz'
        start = time.monotonic()
        try:
            if cache.is_file() and not a.smoke:
                data = np.load(cache)
                if list(data['ids']) != ids:
                    raise ValueError(f'{cache} was built for different images.')
                f_std, f_tta, side = data['f_std'], data['f_tta'], int(data['size'])
                print(f'{name}: cached features {f_tta.shape}', flush=True)
            else:
                model = create_backbone(name, not a.smoke, a.size).to(device).eval()
                transform, side = model_transform(model, a.size)
                params = sum(p.numel() for p in model.parameters())
                print(f'{name}: {params / 1e6:.0f}M parameters | {side}px | {len(ids)} images x {a.views} views', flush=True)
                loader = DataLoader(Images(a.root / 'data/raw/train', ids, transform), batch_size=a.batch_size,
                                    num_workers=a.workers, pin_memory=device.type == 'cuda')
                f_std, f_tta = extract(model, loader, device, a.views)
                payload = {'ids': np.array(ids), 'f_std': f_std, 'f_tta': f_tta, 'size': side}
                if a.test:
                    tl = DataLoader(Images(a.root / 'data/raw/test', test_ids, transform), batch_size=a.batch_size,
                                    num_workers=a.workers, pin_memory=device.type == 'cuda')
                    t_std, t_tta = extract(model, tl, device, a.views)
                    payload.update(test_ids=np.array(test_ids), t_std=t_std, t_tta=t_tta)
                if not a.smoke:
                    np.savez_compressed(cache, **payload)
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            extract_s = time.monotonic() - start
            rows = []
            for mode, feats in (('standard', f_std), ('tta', f_tta)):
                oof = probe_oof(feats, y, fold, a.c)
                out = pd.DataFrame(oof, columns=PROBS)
                out.insert(0, 'fold', fold)
                out.insert(0, 'pred', oof.argmax(1))
                out.insert(0, 'label', y)
                out.insert(0, 'id', ids)
                if not a.smoke:
                    out.to_csv(a.out / f'oof_probe_{slug}_{mode}.csv', index=False)
                row = {'model': name, 'mode': mode, 'size': side, 'dim': feats.shape[1],
                       'extract_seconds': round(extract_s, 1), **scores(y, oof)}
                if reference is not None:
                    row.update(compare(y, oof, reference))
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if not a.smoke:
                table = pd.DataFrame(rows)
                if summary_path.is_file():
                    old = pd.read_csv(summary_path)
                    table = pd.concat([old[old.model != name], table])
                table.sort_values(['mode', 'weighted_f1'], ascending=[True, False]).to_csv(summary_path, index=False)
        except Exception:
            print(f'FAILED {name}:', flush=True)
            traceback.print_exc()
            continue

    if summary_path.is_file():
        print(pd.read_csv(summary_path).to_string(index=False), flush=True)
    if a.smoke:
        print('SMOKE PASSED: random weights, metrics are not meaningful.', flush=True)


if __name__ == '__main__':
    main()
