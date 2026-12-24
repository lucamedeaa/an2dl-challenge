"""MASK evaluation on one fold: normalized domain, ensembles with SigLIP2 SKY, bootstrap, Grad-CAM.

Compares the bulge-mask student (results/arms_pilot/A_mask/fold_k) with the continuous-rotation
baseline (results/dinov3_student_rot/fold_k), which uses exactly the same configuration without
the mask. Everything is computed on the validation images of fold k only.

1. Normalized-domain predictions (norm014, as defined by the team): median of all RGB values,
   image x 0.14*255/max(median, 1), clip to [0, 255], uint8, then the usual resize/normalization.
   Standard and 8-view D4 predictions are saved for both models.
2. Tables (clean and normalized domain): single models and fixed-weight ensembles with
   SigLIP2 SKY (standard and D4); S57 = 0.5 DINO original standard + 0.5 SKY D4 (clean domain
   only, because DINO original normalized predictions are not available locally).
   The SKY model normalizes its own input, so its OOF is used for both domains.
3. Paired bootstrap (2000 draws) of the main deltas, and corrected/introduced errors.
4. Grad-CAM (map of the TRUE class):
   * figure on a FIXED set of images chosen from the baseline only (its errors among classes
     5/6/7, most confident first), so the selection does not favour the new model;
   * share of the map inside the core disk (same geometry as the training mask) over all
     validation images: a lower share means the map extends more outside the core. This is a
     description of the maps, not proof of why the score changes.

Inputs expected in results/arms_pilot/ensemble_inputs/: dino_original_oof_standard.csv,
siglip_sky_oof_standard.csv, siglip_sky_oof_d4.csv (team OOF files, aligned by id).

Example (from the repository root):
    .venv\\Scripts\\python.exe an2dl_mask_eval.py --fold 2
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from an2dl_cv_convnext import BulgeMask, predict
from an2dl_gradcam import CLASSES, GradCAM, find_target_layer

P = [f'p_{i}' for i in range(10)]
SPIRALS = [5, 6, 7]


def norm014(image):
    a = np.asarray(image, dtype=np.float32)
    a = np.clip(a * (0.14 * 255 / max(float(np.median(a)), 1.0)), 0, 255).astype(np.uint8)
    return Image.fromarray(a)


class FoldImages(Dataset):
    def __init__(self, folder, frame, transform, normalized):
        self.folder, self.frame, self.transform, self.normalized = folder, frame, transform, normalized

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        with Image.open(self.folder / f'{row.id}.png') as im:
            image = im.convert('RGB')
        if self.normalized:
            image = norm014(image)
        return self.transform(image), int(row.label)


def load_model(run, device):
    cfg = json.loads((run / 'config.json').read_text())
    if cfg.get('stretch_k'):
        raise ValueError(f'{run} was trained with the stretch; this script assumes plain inputs.')
    model = timm.create_model(cfg['model'], pretrained=False, num_classes=len(cfg['labels']),
                              drop_rate=cfg['dropout'], drop_path_rate=cfg['drop_path'])
    model.load_state_dict(torch.load(run / 'best.pt', map_location='cpu', weights_only=True)['model'])
    model.to(device).eval()
    mode = InterpolationMode.BICUBIC if cfg['interpolation'] == 'bicubic' else InterpolationMode.BILINEAR
    base = [transforms.Resize((cfg['size'], cfg['size']), interpolation=mode, antialias=True), transforms.ToTensor()]
    return model, transforms.Compose(base), transforms.Normalize(cfg['mean'], cfg['std'])


def frame_of(ids, labels, fold, probs):
    df = pd.DataFrame(probs, columns=P)
    df.insert(0, 'id', ids)
    df.insert(1, 'label', labels)
    df.insert(2, 'fold', fold)
    df.insert(3, 'pred', probs.argmax(1))
    return df


def wf1(y, p):
    return f1_score(y, p.argmax(1), labels=list(range(10)), average='weighted', zero_division=0)


def bootstrap(y, p_new, p_old, draws=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = p_new.argmax(1), p_old.argmax(1)
    d = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        d.append(f1_score(y[i], a[i], labels=list(range(10)), average='weighted', zero_division=0)
                 - f1_score(y[i], b[i], labels=list(range(10)), average='weighted', zero_division=0))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f'{wf1(y, p_new) - wf1(y, p_old):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(>0) = {(d > 0).mean():.2f}'


def churn(y, p_new, p_old):
    a, b = p_new.argmax(1) == y, p_old.argmax(1) == y
    return f'corrected {int((~b & a).sum())}, introduced {int((b & ~a).sum())}'


def core_disk(x01):
    """Boolean H,W disk of the training mask geometry, computed on a [0,1] image tensor (C,H,W)."""
    m = BulgeMask(1.0)
    _, h, w = x01.shape
    gray = x01.mean(0)
    h0, w0 = h // 4, w // 4
    window = F.avg_pool2d(gray[h0:h - h0, w0:w - w0][None, None], 7, stride=1, padding=3)[0, 0]
    cy, cx = divmod(int(window.argmax()), window.shape[1])
    cy, cx = cy + h0, cx + w0
    sky, peak = gray.median(), window.max()
    r_core = math.sqrt((window > sky + m.core * (peak - sky)).sum().item() / math.pi)
    r_galaxy = math.sqrt((window > sky + 0.1 * (peak - sky)).sum().item() / math.pi)
    r = max(min(m.scale * r_core, m.max_galaxy * r_galaxy, m.max_side * min(h, w)), 3.0)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--baseline', type=Path, default=Path('results/dinov3_student_rot'))
    ap.add_argument('--mask', type=Path, default=Path('results/arms_pilot/A_mask'))
    ap.add_argument('--inputs', type=Path, default=Path('results/arms_pilot/ensemble_inputs'))
    ap.add_argument('--out', type=Path, default=Path('results/arms_pilot/eval'))
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--gradcam-figure', type=int, default=16, help='Images in the fixed Grad-CAM figure')
    ap.add_argument('--limit', type=int, default=0, help='Testing only: first N validation images')
    ap.add_argument('--ids', nargs='*', default=None, help='Testing only: restrict to these validation IDs')
    a = ap.parse_args()
    root = a.root.resolve()
    out = root / a.out / f'fold_{a.fold}'
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lines = []

    def say(text=''):
        print(text, flush=True)
        lines.append(text)

    folds = pd.read_csv(root / 'data/cv_folds.csv', dtype={'id': str})
    val = folds[folds.fold == a.fold].sort_values('id').reset_index(drop=True)
    if a.ids:
        val = val[val.id.isin(a.ids)].reset_index(drop=True)
        a.limit = len(val)
    elif a.limit:
        val = val.head(a.limit)
    y = val.label.to_numpy()
    runs = {'rot': root / a.baseline / f'fold_{a.fold}', 'mask': root / a.mask / f'fold_{a.fold}'}
    folder = root / 'data/raw/train'

    # 1. Clean predictions (from the training runs) and normalized-domain predictions (computed here).
    probs = {}
    for name, run in runs.items():
        for mode in ('standard', 'tta'):
            df = pd.read_csv(run / f'{mode}_predictions.csv', dtype={'id': str}).set_index('id')
            probs[(name, 'clean', mode)] = df.loc[val.id, P].to_numpy()
    models = {}
    for name, run in runs.items():
        model, to01, normalize = load_model(run, device)
        models[name] = (model, to01, normalize)
        cache = {m: out / f'{name}_norm014_{m}.csv' for m in ('standard', 'tta')}
        if not a.limit and all(c.is_file() for c in cache.values()):
            for m, c in cache.items():
                probs[(name, 'norm', m)] = pd.read_csv(c, dtype={'id': str}).set_index('id').loc[val.id, P].to_numpy()
            continue
        loader = DataLoader(FoldImages(folder, val, transforms.Compose([to01, normalize]), True),
                            batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=device.type == 'cuda')
        targets, result = predict(model, loader, device, tta=True)
        if list(targets) != list(y):
            raise RuntimeError('Label order mismatch in normalized predictions.')
        for m, key in (('standard', 'standard'), ('tta', 'tta')):
            probs[(name, 'norm', m)] = result[key]
            if not a.limit:
                frame_of(val.id, y, a.fold, result[key]).to_csv(cache[m], index=False)
        print(f'{name}: normalized-domain predictions done', flush=True)

    # Team OOF files.
    team = {}
    for key, file in (('dino_std', 'dino_original_oof_standard.csv'), ('sky_std', 'siglip_sky_oof_standard.csv'),
                      ('sky_d4', 'siglip_sky_oof_d4.csv')):
        df = pd.read_csv(root / a.inputs / file, dtype={'id': str}).set_index('id')
        if not (df.loc[val.id, 'label'].to_numpy() == y).all():
            raise ValueError(f'{file}: labels do not match the folds file')
        team[key] = df.loc[val.id, P].to_numpy()

    # 2. Tables.
    say(f'MASK evaluation | fold {a.fold} | {len(val)} validation images | weighted F1')
    for domain in ('clean', 'norm'):
        say(f'\n=== {domain.upper()} domain ===')
        r = lambda m: probs[('rot', domain, m)]
        k = lambda m: probs[('mask', domain, m)]
        rows = [('rot standard (baseline)', r('standard')), ('MASK standard', k('standard')),
                ('rot D4', r('tta')), ('MASK D4', k('tta'))]
        if domain == 'clean':
            rows.append(('DINO original standard', team['dino_std']))
        rows += [('rot std + SKY D4 50/50', .5 * r('standard') + .5 * team['sky_d4']),
                 ('MASK std + SKY D4 50/50', .5 * k('standard') + .5 * team['sky_d4']),
                 ('MASK D4 + SKY D4 50/50', .5 * k('tta') + .5 * team['sky_d4']),
                 ('MASK std + SKY std 50/50', .5 * k('standard') + .5 * team['sky_std']),
                 ('MASK D4 + SKY std 50/50', .5 * k('tta') + .5 * team['sky_std'])]
        if domain == 'clean':
            rows += [('S57 = DINO orig std + SKY D4 50/50', .5 * team['dino_std'] + .5 * team['sky_d4']),
                     ('DINO orig 25 + MASK std 25 + SKY D4 50', .25 * team['dino_std'] + .25 * k('standard') + .5 * team['sky_d4'])]
        for label, p in rows:
            say(f'  {label:42s} {wf1(y, p):.4f}')
        say('\n  Paired deltas (bootstrap 2000) and error churn:')
        pairs = [('MASK std vs rot std', k('standard'), r('standard')),
                 ('MASK D4 vs rot D4', k('tta'), r('tta')),
                 ('MASK std+SKY D4 vs rot std+SKY D4', .5 * k('standard') + .5 * team['sky_d4'], .5 * r('standard') + .5 * team['sky_d4'])]
        if domain == 'clean':
            pairs += [('MASK std vs DINO orig std', k('standard'), team['dino_std']),
                      ('MASK std+SKY D4 vs S57', .5 * k('standard') + .5 * team['sky_d4'], .5 * team['dino_std'] + .5 * team['sky_d4']),
                      ('DINO+MASK+SKY vs S57', .25 * team['dino_std'] + .25 * k('standard') + .5 * team['sky_d4'],
                       .5 * team['dino_std'] + .5 * team['sky_d4'])]
        for label, p_new, p_old in pairs:
            say(f'  {label:36s} {bootstrap(y, p_new, p_old)} | {churn(y, p_new, p_old)}')
        for label, p in (('rot std', r('standard')), ('MASK std', k('standard'))):
            cm = pd.crosstab(pd.Series(y, name='true'), pd.Series(p.argmax(1), name='pred')).reindex(
                index=SPIRALS, columns=SPIRALS, fill_value=0)
            say(f'\n  Confusion 5/6/7, {label} ({domain}):\n' + '\n'.join('    ' + s for s in cm.to_string().splitlines()))

    # 3. Grad-CAM on the true class.
    say('\n=== Grad-CAM (true class) ===')
    cams = {}
    share = {name: [] for name in models}
    for name, (model, to01, normalize) in models.items():
        for p in model.parameters():
            p.requires_grad_(False)
        probe = normalize(to01(Image.new('RGB', (256, 256)))).unsqueeze(0).to(device)
        layer, kind = find_target_layer(model, probe)
        cam = GradCAM(model, layer, kind)
        cams[name] = (cam, to01, normalize)
        for i, row in val.iterrows():
            with Image.open(folder / f'{row.id}.png') as im:
                x01 = to01(im.convert('RGB'))
            x = normalize(x01).unsqueeze(0).to(device).requires_grad_(True)
            (m,), _ = cam(x, [int(row.label)])
            disk = core_disk(x01)
            share[name].append(float(m[disk].sum() / max(m.sum(), 1e-8)))
        print(f'{name}: Grad-CAM shares done', flush=True)
    s = pd.DataFrame({k: np.array(v) for k, v in share.items()})
    s['label'] = y
    say('  Share of the true-class map inside the core disk (lower = map extends more outside the core):')
    say(f'    all classes:  rot {s.rot.mean():.3f} | MASK {s["mask"].mean():.3f}')
    spiral = s.label.isin(SPIRALS)
    say(f'    classes 5-7:  rot {s.rot[spiral].mean():.3f} | MASK {s["mask"][spiral].mean():.3f}')
    for c in sorted(s.label.unique()):
        say(f'    class {c} {CLASSES[c]:17s} rot {s.rot[s.label == c].mean():.3f} | MASK {s["mask"][s.label == c].mean():.3f}')

    # Fixed figure: baseline errors among 5/6/7, chosen from the baseline only.
    p_rot, p_mask = probs[('rot', 'clean', 'standard')], probs[('mask', 'clean', 'standard')]
    pred_rot = p_rot.argmax(1)
    sel = np.where(np.isin(y, SPIRALS) & np.isin(pred_rot, SPIRALS) & (pred_rot != y))[0]
    sel = sel[np.argsort(-p_rot[sel].max(1))][:a.gradcam_figure]
    if len(sel):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(sel), 3, figsize=(9, 3 * len(sel)))
        axes = np.atleast_2d(axes)
        for ax_row, i in zip(axes, sel):
            row = val.iloc[i]
            with Image.open(folder / f'{row.id}.png') as im:
                image = im.convert('RGB')
            ax_row[0].imshow(image)
            ax_row[0].set_title(f'{row.id}\ntrue {row.label} {CLASSES[row.label]}', fontsize=8)
            for ax, name, p in ((ax_row[1], 'rot', p_rot), (ax_row[2], 'mask', p_mask)):
                cam, to01, normalize = cams[name]
                x01 = to01(image)
                (m,), _ = cam(normalize(x01).unsqueeze(0).to(device).requires_grad_(True), [int(row.label)])
                shown = x01.permute(1, 2, 0).numpy()
                ax.imshow(shown)
                ax.imshow(m, cmap='jet', alpha=0.45)
                pred = int(p[i].argmax())
                ax.set_title(f'{"baseline rot" if name == "rot" else "MASK"}: true-class map\n'
                             f'pred {pred} {CLASSES[pred]} | p(true) = {p[i, row.label]:.2f}', fontsize=8)
            for ax in ax_row:
                ax.axis('off')
        fig.suptitle(f'Grad-CAM fold {a.fold}: baseline errors among classes 5-7 (fixed set)', fontsize=10,
                     y=1 - 0.2 / fig.get_figheight())
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
        fig.savefig(out / 'gradcam_rot_vs_mask.png', dpi=100)
        say(f'\n  Figure: {out / "gradcam_rot_vs_mask.png"} ({len(sel)} images)')

    (out / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'\nReport saved in {out / "report.txt"}', flush=True)


if __name__ == '__main__':
    main()
