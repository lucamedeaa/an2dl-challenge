"""SHIFT pilot evaluation on one fold: baseline (rotations) vs colour / colour+noise augmentation.

For every run that has finished fold k (config.json, best.pt, metrics.json):
  1. validation weighted F1, clean images (from the predictions saved by the training run):
     all images, non-flagged and flagged (noise_flag of the train manifest, i.e. the noisy images
     that are almost absent in the test);
  2. RECOLOURED validation: every validation image gets one test-like colour change, drawn once
     with a fixed seed (same change for every model): channel permutation, low green (magenta),
     high green, hue shift, grayscale. Standard predictions, computed here;
  3. TEST, no labels: predicted class shares on test images with normal colours vs test images whose
     galaxy colour is outside the training range (about 20%). If the colour change of the test is
     independent of the class, a colour-robust model should predict the same shares on the two
     groups: total variation (TV) between the two distributions, lower is better;
  4. paired bootstrap (2000 draws) of the weighted F1 difference with the baseline;
  5. single-fold submissions from test_tta.csv (argmax), for a leaderboard check.

Caveat: the recoloured validation uses colour changes of the same family as the training
augmentation, so it measures robustness to that family; point 3 and the leaderboard are the
independent checks.

Output: results/shift_pilot/eval/fold_k/report.txt (+ cached predictions), submissions in
results/shift_pilot/submissions/.

Example (from the repository root):
    .venv\\Scripts\\python.exe an2dl_shift_eval.py --fold 2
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
from torchvision.transforms import functional as TF

from an2dl_cv_convnext import predict

P = [f'p_{i}' for i in range(10)]
PERMS = [(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
FAMILIES = ['permutation', 'magenta', 'green', 'hue', 'grayscale']


def wf1(y, pred):
    c = np.zeros((10, 10))
    np.add.at(c, (y, pred), 1)
    tp = np.diag(c)
    prec, rec = tp / np.maximum(c.sum(0), 1), tp / np.maximum(c.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float((f1 * c.sum(1)).sum() / max(c.sum(), 1))


def bootstrap(y, a, b, draws=2000, seed=0):
    """Weighted F1(a) - F1(b) on paired resamples: mean, 95% interval, P(diff > 0)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        d.append(wf1(y[i], a[i]) - wf1(y[i], b[i]))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean()


def recolour_plan(ids, seed=0):
    rng = np.random.default_rng(seed)
    fam = rng.integers(0, len(FAMILIES), len(ids))
    arg = rng.uniform(0, 1, len(ids))
    return pd.DataFrame({'id': ids, 'family': [FAMILIES[f] for f in fam], 'arg': arg})


def recolour(x, family, arg):
    """Deterministic test-like colour change of a [0, 1] tensor (C, H, W)."""
    if family == 'permutation':
        x = x[list(PERMS[int(arg * len(PERMS)) % len(PERMS)])]
    elif family == 'magenta':
        x = x * torch.tensor([1.05, 0.55 + 0.15 * arg, 1.05]).view(3, 1, 1)
    elif family == 'green':
        x = x * torch.tensor([0.85, 1.3 + 0.2 * arg, 0.85]).view(3, 1, 1)
    elif family == 'hue':
        x = TF.adjust_hue(x, (0.1 + 0.25 * arg) * (1 if arg > 0.5 else -1))
    elif family == 'grayscale':
        x = TF.rgb_to_grayscale(x, num_output_channels=3)
    return x.clamp(0, 1)


class ValImages(Dataset):
    def __init__(self, folder, frame, base, normalize, plan=None):
        self.folder, self.frame, self.base, self.normalize = folder, frame, base, normalize
        self.plan = plan.set_index('id') if plan is not None else None

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with Image.open(self.folder / f'{row.id}.png') as im:
            x = self.base(im.convert('RGB'))
        if self.plan is not None:
            r = self.plan.loc[row.id]
            x = recolour(x, r.family, float(r.arg))
        return self.normalize(x), int(row.label)


def load_model(run, device):
    cfg = json.loads((run / 'config.json').read_text())
    if cfg.get('stretch_k'):
        raise ValueError(f'{run} was trained with the stretch; this script assumes plain inputs.')
    model = timm.create_model(cfg['model'], pretrained=False, num_classes=len(cfg['labels']),
                              drop_rate=cfg['dropout'], drop_path_rate=cfg['drop_path'])
    model.load_state_dict(torch.load(run / 'best.pt', map_location='cpu', weights_only=True)['model'])
    model.to(device).eval()
    mode = InterpolationMode.BICUBIC if cfg['interpolation'] == 'bicubic' else InterpolationMode.BILINEAR
    base = transforms.Compose([transforms.Resize((cfg['size'], cfg['size']), interpolation=mode, antialias=True),
                               transforms.ToTensor()])
    return model, base, transforms.Normalize(cfg['mean'], cfg['std'])


def chroma(path):
    a = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)
    bg = np.median(np.concatenate([a[:20].reshape(-1, 3), a[-20:].reshape(-1, 3)]), 0)
    c = np.clip(a[104:152, 104:152].reshape(-1, 3) - bg, 0, None).mean(0) + 1e-3
    return c / c.sum()


def colour_flags(root, cache):
    """Test images whose galaxy chromaticity is outside the 0.5-99.5% range of the clean training images."""
    if cache.is_file():
        return pd.read_csv(cache, dtype={'id': str})
    folds = pd.read_csv(root / 'data/cv_folds.csv', dtype={'id': str})
    ct = np.array([chroma(root / 'data/raw/train' / f'{i}.png') for i in folds.id])
    lo, hi = np.percentile(ct, 0.5, 0), np.percentile(ct, 99.5, 0)
    ids = pd.read_csv(root / 'data/raw/sample_submission.csv', dtype={'id': str}).id
    ce = np.array([chroma(root / 'data/raw/test' / f'{i}.png') for i in ids])
    flags = pd.DataFrame({'id': ids, 'anomalous': ((ce < lo) | (ce > hi)).any(1)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    flags.to_csv(cache, index=False)
    return flags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--runs', nargs='+', default=['baseline=results/dinov3_student_rot',
                                                 'color=results/shift_pilot/color',
                                                 'colornoise=results/shift_pilot/colornoise'],
                    help='name=folder pairs; the first one is the reference for the bootstrap')
    ap.add_argument('--out', type=Path, default=Path('results/shift_pilot'))
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='Testing only: first N validation images')
    a = ap.parse_args()
    root = a.root.resolve()
    out = root / a.out / 'eval' / f'fold_{a.fold}'
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lines = []

    def say(text=''):
        print(text, flush=True)
        lines.append(text)

    folds = pd.read_csv(root / 'data/cv_folds.csv', dtype={'id': str})
    val = folds[folds.fold == a.fold].sort_values('id').reset_index(drop=True)
    if a.limit:
        val = val.head(a.limit)
    y = val.label.to_numpy()
    manifest = pd.read_csv(root / 'data/train_manifest.csv', dtype={'id': str}).set_index('id')
    flagged = manifest.loc[val.id, 'noise_flag'].astype(bool).to_numpy()
    plan = recolour_plan(val.id.tolist())
    fam = plan.family.to_numpy()

    runs = {}
    for spec in a.runs:
        name, _, path = spec.partition('=')
        run = root / path / f'fold_{a.fold}'
        if (run / 'metrics.json').is_file() and (run / 'best.pt').is_file():
            runs[name] = run
        else:
            say(f'{name}: fold {a.fold} not finished ({run}), skipped')
    if not runs:
        raise SystemExit('No finished run to evaluate.')

    clean, recol = {}, {}
    for name, run in runs.items():
        for mode in ('standard', 'tta'):
            df = pd.read_csv(run / f'{mode}_predictions.csv', dtype={'id': str}).set_index('id')
            clean[(name, mode)] = df.loc[val.id, P].to_numpy()
        cache = out / f'{name}_recoloured_standard.csv'
        if cache.is_file() and not a.limit:
            recol[name] = pd.read_csv(cache, dtype={'id': str}).set_index('id').loc[val.id, P].to_numpy()
            continue
        model, base, normalize = load_model(run, device)
        loader = DataLoader(ValImages(root / 'data/raw/train', val, base, normalize, plan),
                            batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                            pin_memory=device.type == 'cuda')
        targets, result = predict(model, loader, device, tta=False)
        if list(targets) != list(y):
            raise RuntimeError('Label order mismatch.')
        recol[name] = result['standard']
        if not a.limit:
            df = pd.DataFrame(recol[name], columns=P)
            df.insert(0, 'id', val.id)
            df.to_csv(cache, index=False)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(f'{name}: recoloured predictions done', flush=True)

    say(f'SHIFT pilot - fold {a.fold} - {len(val)} validation images ({flagged.sum()} flagged as noisy)')
    say('')
    say('1-2. Validation weighted F1')
    head = f'{"model":12s} {"std":>7s} {"tta":>7s} {"std non-flag":>13s} {"std flagged":>12s} {"RECOLOURED":>11s}'
    say(head)
    for name in runs:
        s, t = clean[(name, 'standard')].argmax(1), clean[(name, 'tta')].argmax(1)
        r = recol[name].argmax(1)
        say(f'{name:12s} {wf1(y, s):7.4f} {wf1(y, t):7.4f} {wf1(y[~flagged], s[~flagged]):13.4f} '
            f'{wf1(y[flagged], s[flagged]):12.4f} {wf1(y, r):11.4f}')
    say('')
    say('Recoloured validation, weighted F1 by colour change:')
    say(f'{"model":12s} ' + ' '.join(f'{f:>11s}' for f in FAMILIES))
    for name in runs:
        r = recol[name].argmax(1)
        say(f'{name:12s} ' + ' '.join(f'{wf1(y[fam == f], r[fam == f]):11.4f}' for f in FAMILIES))

    ref = next(iter(runs))
    if len(runs) > 1:
        say('')
        say(f'4. Paired bootstrap vs {ref} (weighted F1 difference, 2000 draws)')
        for name in list(runs)[1:]:
            for label, pa, pb in (('clean std', clean[(name, 'standard')], clean[(ref, 'standard')]),
                                  ('clean tta', clean[(name, 'tta')], clean[(ref, 'tta')]),
                                  ('recoloured', recol[name], recol[ref])):
                m, lo, hi, pos = bootstrap(y, pa.argmax(1), pb.argmax(1))
                say(f'  {name:11s} {label:11s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]  P(>0) {pos:.2f}')

    if not a.limit:
        flags = colour_flags(root, root / a.out / 'test_colour_flags.csv').set_index('id')
        say('')
        say(f'3. Test, no labels: {int(flags.anomalous.sum())} of {len(flags)} images with colours outside the training range')
        say(f'{"model":12s} {"TV normal vs anomalous":>23s}   predicted shares on anomalous - normal (classes 0-9)')
        subs = root / a.out / 'submissions'
        subs.mkdir(parents=True, exist_ok=True)
        for name, run in runs.items():
            f = run / 'test_tta.csv'
            if not f.is_file():
                say(f'{name:12s} test_tta.csv missing')
                continue
            t = pd.read_csv(f, dtype={'id': str}).set_index('id')
            pred = t.loc[flags.index, P].to_numpy().argmax(1)
            an = flags.anomalous.to_numpy()
            sa = np.bincount(pred[an], minlength=10) / an.sum()
            sn = np.bincount(pred[~an], minlength=10) / (~an).sum()
            say(f'{name:12s} {0.5 * np.abs(sa - sn).sum():23.3f}   ' + ' '.join(f'{d:+.3f}' for d in sa - sn))
            pd.DataFrame({'id': t.index, 'label': t[P].to_numpy().argmax(1)}).to_csv(
                subs / f'{name}_fold{a.fold}_tta.csv', index=False)
        say(f'Single-fold submissions (test_tta argmax) in {subs}')

    (out / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Report: {out / "report.txt"}')


if __name__ == '__main__':
    main()
