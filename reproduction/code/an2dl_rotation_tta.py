"""Test-time augmentation with continuous rotations for a cross-validation block.

Galaxies have no preferred orientation, while the standard TTA only uses the eight
symmetries of the square (D4: quarter turns and flips). This script evaluates the five
fold models of a CV block on their validation images with A rotation angles in
[0, 360) x {no flip, flip}. Non-right angles are applied on the GPU with bilinear
sampling and reflection padding, so that rotated corners are filled with sky and not
with black triangles. Right angles use exact quarter turns.

Per fold it stores every view (rot_fold_k.npz), then reports the OOF weighted F1 of
nested view sets: identity, D4 (must match the block's own TTA), 8 angles x 2 flips,
A angles x 2 flips, with a paired bootstrap against D4.
With --test it also writes test probabilities averaged over the chosen view set
(fold_k/test_rot{A}.csv and aggregate/test_rot{A}.csv), which is the expensive part.

Example:
    python an2dl_rotation_tta.py --run results/cv_dinov3_student --angles 16 --amp
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PROBS = [f'p_{i}' for i in range(10)]


class Images(Dataset):
    def __init__(self, folder, ids, transform):
        self.folder, self.ids, self.transform = folder, list(ids), transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.folder / f'{self.ids[index]}.png') as image:
            return self.transform(image.convert('RGB')), index


def weighted_f1(y, pred, classes=10):
    cm = np.zeros((classes, classes))
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float((f1 * cm.sum(1)).sum() / cm.sum())


def rotate(x, degrees):
    """Rotate a batch (B, C, H, W) counter-clockwise; reflection padding outside the image."""
    if degrees % 90 == 0:
        return torch.rot90(x, int(degrees // 90) % 4, (-2, -1))
    t = math.radians(degrees)
    theta = torch.tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0]],
                         dtype=x.dtype, device=x.device).expand(x.shape[0], 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)


def views(angles):
    """(angle, flip) pairs; flip=True means a horizontal flip before the rotation."""
    return [(i * 360.0 / angles, flip) for flip in (False, True) for i in range(angles)]


@torch.no_grad()
def predict_views(model, loader, view_list, device, amp, n):
    out = np.zeros((n, len(view_list), 10), dtype=np.float32)
    for x, index in loader:
        x = x.to(device, non_blocking=True)
        for v, (angle, flip) in enumerate(view_list):
            z = rotate(x.flip(-1) if flip else x, angle).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                logits = model(z)
            out[index.numpy(), v] = logits.float().softmax(1).cpu().numpy()
    return out


def view_sets(angles):
    """Nested view subsets by index in views(angles)."""
    all_views = views(angles)
    pick = lambda step, flips: [i for i, (a, f) in enumerate(all_views)
                                if round(a / (360.0 / angles)) % step == 0 and (flips or not f)]
    sets = {'identity': [0], 'D4 (4 angles x 2 flips)': pick(angles // 4, True)}
    if angles >= 8 and angles % 8 == 0:
        sets['8 angles x 2 flips'] = pick(angles // 8, True)
    sets[f'{angles} angles, no flip'] = pick(1, False)
    sets[f'{angles} angles x 2 flips'] = pick(1, True)
    return sets


def bootstrap(y, a, b, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.array([weighted_f1(y[i], a[i]) - weighted_f1(y[i], b[i])
                  for i in (rng.integers(0, len(y), len(y)) for _ in range(reps))])
    return float(d.mean()), float((d > 0).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True, help='CV block folder with fold_0 ... fold_4 (config.json, best.pt)')
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--angles', type=int, default=16, help='Rotation angles per flip state; multiple of 4')
    ap.add_argument('--folds', type=int, nargs='+', default=list(range(5)))
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--test', action='store_true', help='Also export test probabilities (expensive)')
    ap.add_argument('--test-views', default=None, help='View set used for the test export; default: all views')
    ap.add_argument('--out', type=Path, default=None, help='Default: <run>/rotation')
    a = ap.parse_args()
    if a.angles < 4 or a.angles % 4:
        raise SystemExit('--angles must be a positive multiple of 4')
    out = a.out or a.run / 'rotation'
    out.mkdir(parents=True, exist_ok=True)
    root = a.root.resolve()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = a.amp and device.type == 'cuda'
    view_list = views(a.angles)
    folds = pd.read_csv(root / 'data/cv_folds.csv')

    for k in a.folds:
        target = out / f'rot_fold_{k}.npz'
        test_file = a.run / f'fold_{k}' / f'test_rot{a.angles}.csv'
        if target.is_file() and (not a.test or test_file.is_file()):
            print(f'fold {k}: done', flush=True)
            continue
        cfg = json.loads((a.run / f'fold_{k}' / 'config.json').read_text())
        mode = InterpolationMode.BICUBIC if cfg.get('interpolation', 'bicubic') == 'bicubic' else InterpolationMode.BILINEAR
        tf = transforms.Compose([transforms.Resize((cfg['size'], cfg['size']), interpolation=mode, antialias=True),
                                 transforms.ToTensor(), transforms.Normalize(cfg['mean'], cfg['std'])])
        model = timm.create_model(cfg['model'], pretrained=False, num_classes=10)
        model.load_state_dict(torch.load(a.run / f'fold_{k}' / 'best.pt', map_location='cpu', weights_only=True)['model'])
        model.to(device).eval().to(memory_format=torch.channels_last)
        if not target.is_file():
            val = folds[folds.fold == k].reset_index(drop=True)
            loader = DataLoader(Images(root / 'data/raw/train', val.id, tf), batch_size=a.batch_size,
                                num_workers=a.workers, pin_memory=device.type == 'cuda')
            start = time.time()
            p = predict_views(model, loader, view_list, device, amp, len(val))
            np.savez_compressed(target, ids=val.id.to_numpy().astype(str), labels=val.label.to_numpy(), probs=p.astype(np.float16),
                                angles=np.array([v[0] for v in view_list]), flips=np.array([v[1] for v in view_list]))
            d4p = p[:, view_sets(a.angles)['D4 (4 angles x 2 flips)']].mean(1)
            d4 = d4p.argmax(1)
            own = a.run / f'fold_{k}' / 'tta_predictions.csv'
            if own.is_file():
                # Replaying D4 must reproduce the block's own TTA export.
                ref = pd.read_csv(own).set_index('id').loc[val.id, PROBS].to_numpy()
                print(f'fold {k}: D4 replay vs exported TTA | max abs diff {np.abs(ref - d4p).max():.2e} | '
                      f'agreement {(ref.argmax(1) == d4).mean():.4f}', flush=True)
            print(f'fold {k}: {len(val)} images x {len(view_list)} views in {time.time() - start:.0f}s | '
                  f'D4 {weighted_f1(val.label.to_numpy(), d4):.4f} | all views '
                  f'{weighted_f1(val.label.to_numpy(), p.mean(1).argmax(1)):.4f}', flush=True)
        if a.test and not test_file.is_file():
            chosen = view_sets(a.angles)[a.test_views] if a.test_views else list(range(len(view_list)))
            ids = pd.read_csv(root / 'data/raw/sample_submission.csv', dtype={'id': str}).id
            loader = DataLoader(Images(root / 'data/raw/test', ids, tf), batch_size=a.batch_size,
                                num_workers=a.workers, pin_memory=device.type == 'cuda')
            start = time.time()
            q = predict_views(model, loader, [view_list[i] for i in chosen], device, amp, len(ids)).mean(1)
            frame = pd.DataFrame(q, columns=PROBS)
            frame.insert(0, 'id', ids)
            frame.to_csv(test_file, index=False)
            print(f'fold {k}: test {len(ids)} images x {len(chosen)} views in {time.time() - start:.0f}s', flush=True)
        del model
        torch.cuda.empty_cache()

    files = [out / f'rot_fold_{k}.npz' for k in range(5)]
    if not all(f.is_file() for f in files):
        print('Summary needs all five folds.')
        return
    data = [np.load(f) for f in files]
    y = np.concatenate([d['labels'] for d in data])
    fold = np.concatenate([np.full(len(d['labels']), k) for k, d in enumerate(data)])
    p = np.concatenate([d['probs'].astype(np.float32) for d in data])
    sets = view_sets(a.angles)
    preds = {name: p[:, idx].mean(1).argmax(1) for name, idx in sets.items()}
    reference = preds['D4 (4 angles x 2 flips)']
    summary = {'run': str(a.run), 'angles': a.angles, 'sets': {}}
    print(f'\n{"views":28s} {"OOF F1":>7s}  folds                               vs D4 (mean, P>0)')
    for name, pred in preds.items():
        per_fold = [weighted_f1(y[fold == k], pred[fold == k]) for k in range(5)]
        gain, prob = bootstrap(y, pred, reference) if name != 'D4 (4 angles x 2 flips)' else (0.0, None)
        summary['sets'][name] = {'oof_weighted_f1': weighted_f1(y, pred), 'folds': per_fold,
                                 'gain_vs_d4': gain, 'p_gain_positive': prob, 'views': len(sets[name])}
        print(f'{name:28s} {weighted_f1(y, pred):7.4f}  ' + ' '.join(f'{x:.3f}' for x in per_fold)
              + (f'   {gain:+.4f}, {prob:.2f}' if prob is not None else ''))
    # Per-angle accuracy: a drop at 45 degrees would reveal interpolation artefacts.
    angle_f1 = {f'{v[0]:.1f}{"f" if v[1] else ""}': weighted_f1(y, p[:, i].argmax(1)) for i, v in enumerate(view_list)}
    summary['single_view_f1'] = angle_f1
    worst = sorted(angle_f1.items(), key=lambda t: t[1])[:3]
    print('Single views: mean', f'{np.mean(list(angle_f1.values())):.4f}', '| worst', worst)
    oof = pd.DataFrame(p[:, sets[f'{a.angles} angles x 2 flips']].mean(1), columns=PROBS)
    oof.insert(0, 'fold', fold)
    oof.insert(0, 'label', y)
    oof.insert(0, 'id', np.concatenate([d['ids'] for d in data]))
    oof.to_csv(out / f'oof_rot{a.angles}.csv', index=False)
    (out / 'rotation_summary.json').write_text(json.dumps(summary, indent=2))
    tests = [a.run / f'fold_{k}' / f'test_rot{a.angles}.csv' for k in range(5)]
    if all(t.is_file() for t in tests):
        frames = [pd.read_csv(t, dtype={'id': str}) for t in tests]
        mean = frames[0][['id']].copy()
        mean[PROBS] = np.mean([f[PROBS].to_numpy() for f in frames], 0)
        (a.run / 'aggregate').mkdir(exist_ok=True)
        mean.to_csv(a.run / 'aggregate' / f'test_rot{a.angles}.csv', index=False)
        print(f'Test probabilities: {a.run / "aggregate" / f"test_rot{a.angles}.csv"}')
    print(f'Written to {out}')


if __name__ == '__main__':
    main()
