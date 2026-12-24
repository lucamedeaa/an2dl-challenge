"""Sensitivity of CV models to the overall brightness of the image.

In the training images some classes have a brighter sky background than in the test set,
while in the test set all classes share the same background level. A model that uses
brightness as a cue is rewarded on the usual validation folds and penalized on the test.
This script re-evaluates the fold models of one or more CV blocks on their validation
images after a label-free brightness normalization: every image is scaled so that its
median pixel (the sky) equals --target (default 0.14, the median sky level of the test
set). Images already at that level are almost unchanged.

It reports, per block and for the weighted ensemble, the weighted F1 on the original and
on the normalized images, the recall per class and how many predictions change class.
Only inference: the models are not changed.

Example:
    python an2dl_brightness_probe.py --runs results/cv_dinov3_student results/cv_siglip2_base_256_student \
        --weights 0.6 0.4 --folds 3 --amp
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


def weighted_f1(y, pred, classes=10):
    cm = np.zeros((classes, classes))
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float((f1 * cm.sum(1)).sum() / cm.sum())


def recall(y, pred, classes=10):
    return [float((pred[y == c] == c).mean()) if (y == c).any() else float('nan') for c in range(classes)]


class Images(Dataset):
    def __init__(self, folder, ids, transform, target):
        self.folder, self.ids, self.transform, self.target = folder, list(ids), transform, target

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.folder / f'{self.ids[index]}.png') as image:
            a = np.asarray(image.convert('RGB'), dtype=np.float32)
        if self.target is not None:
            a = np.clip(a * (self.target * 255.0 / max(np.median(a), 1.0)), 0, 255)
        return self.transform(Image.fromarray(a.astype(np.uint8))), index


@torch.no_grad()
def predict(model, loader, device, amp, n):
    out = np.zeros((n, 10), dtype=np.float32)
    for x, index in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        q = torch.zeros(x.shape[0], 10, device=device)
        for flip in (False, True):
            z = x.flip(-1) if flip else x
            for k in range(4):
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                    q += model(torch.rot90(z, k, (-2, -1))).float().softmax(1)
        out[index.numpy()] = (q / 8).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=Path, nargs='+', required=True)
    ap.add_argument('--weights', type=float, nargs='+', default=None, help='Ensemble weights, same order as --runs')
    ap.add_argument('--folds', type=int, nargs='+', default=[3])
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--target', type=float, default=0.14, help='Median pixel value after normalization, in [0, 1]')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--out', type=Path, default=Path('results/brightness_probe'))
    a = ap.parse_args()
    weights = a.weights or [1.0 / len(a.runs)] * len(a.runs)
    if len(weights) != len(a.runs):
        raise SystemExit('--weights needs one value per run')
    root = a.root.resolve()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = a.amp and device.type == 'cuda'
    folds = pd.read_csv(root / 'data/cv_folds.csv')
    # Fold order must match the order in which the fold models are evaluated below.
    val = folds[folds.fold.isin(a.folds)].sort_values('fold', kind='stable').reset_index(drop=True)
    y = val.label.to_numpy()
    probs = {}
    for run in a.runs:
        for name, target in (('original', None), ('normalized', a.target)):
            parts = []
            for k in a.folds:
                ids = val[val.fold == k].id
                cfg = json.loads((run / f'fold_{k}' / 'config.json').read_text())
                mode = InterpolationMode.BICUBIC if cfg.get('interpolation', 'bicubic') == 'bicubic' else InterpolationMode.BILINEAR
                tf = transforms.Compose([transforms.Resize((cfg['size'], cfg['size']), interpolation=mode, antialias=True),
                                         transforms.ToTensor(), transforms.Normalize(cfg['mean'], cfg['std'])])
                model = timm.create_model(cfg['model'], pretrained=False, num_classes=10)
                model.load_state_dict(torch.load(run / f'fold_{k}' / 'best.pt', map_location='cpu', weights_only=True)['model'])
                model.to(device).eval().to(memory_format=torch.channels_last)
                loader = DataLoader(Images(root / 'data/raw/train', ids, tf, target), batch_size=a.batch_size,
                                    num_workers=a.workers, pin_memory=device.type == 'cuda')
                parts.append(predict(model, loader, device, amp, len(ids)))
                del model
                torch.cuda.empty_cache()
            probs[(str(run), name)] = np.concatenate(parts)
            print(f'{run.name:32s} {name:10s} weighted F1 {weighted_f1(y, probs[(str(run), name)].argmax(1)):.4f}', flush=True)
    members = [(str(run), w) for run, w in zip(a.runs, weights)]
    for name in ('original', 'normalized'):
        probs[('ensemble', name)] = sum(w * probs[(r, name)] for r, w in members)

    a.out.mkdir(parents=True, exist_ok=True)
    summary = {'folds': a.folds, 'target': a.target, 'runs': [str(r) for r in a.runs], 'weights': weights, 'blocks': {}}
    print(f'\nFolds {a.folds}, {len(y)} images, brightness normalized to median {a.target}')
    for key in sorted({k[0] for k in probs}, key=lambda s: (s == 'ensemble', s)):
        po, pn = probs[(key, 'original')].argmax(1), probs[(key, 'normalized')].argmax(1)
        changed = po != pn
        moves = pd.Series([f'{i}->{j}' for i, j in zip(po[changed], pn[changed])]).value_counts().head(6).to_dict()
        ro, rn = recall(y, po), recall(y, pn)
        summary['blocks'][key] = {'f1_original': weighted_f1(y, po), 'f1_normalized': weighted_f1(y, pn),
                                  'recall_original': ro, 'recall_normalized': rn,
                                  'changed': int(changed.sum()), 'top_moves': moves}
        print(f'\n{Path(key).name}: weighted F1 {weighted_f1(y, po):.4f} -> {weighted_f1(y, pn):.4f} '
              f'({weighted_f1(y, pn) - weighted_f1(y, po):+.4f}) | predictions changed {changed.sum()} | {moves}')
        print('  recall per class, original  :', ' '.join(f'{c}:{r:.2f}' for c, r in enumerate(ro)))
        print('  recall per class, normalized:', ' '.join(f'{c}:{r:.2f}' for c, r in enumerate(rn)))
    (a.out / f'probe_folds_{"_".join(map(str, a.folds))}.json').write_text(json.dumps(summary, indent=2))
    for run in a.runs:
        for name in ('original', 'normalized'):
            frame = pd.DataFrame(probs[(str(run), name)], columns=[f'p_{i}' for i in range(10)])
            frame.insert(0, 'fold', val.fold.to_numpy())
            frame.insert(0, 'label', y)
            frame.insert(0, 'id', val.id.to_numpy())
            frame.to_csv(a.out / f'{run.name}_{name}_folds_{"_".join(map(str, a.folds))}.csv', index=False)
    print(f'\nWritten to {a.out}')


if __name__ == '__main__':
    main()
