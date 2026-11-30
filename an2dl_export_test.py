"""Export standard and/or D4 TTA probabilities using the shared AN2DL trainer.
Run from the repository root. No training or pretrained weight downloads.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from an2dl_cnn_ensemble_lean import build_model, get_transforms

COLS = [f'p_{i}' for i in range(10)]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_probs(p, n):
    if (p.shape != (n, 10) or not np.isfinite(p).all() or
            (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5, rtol=0)):
        raise ValueError(f'Invalid probabilities: shape {p.shape}, expected ({n}, 10)')


class TestImages(Dataset):
    def __init__(self, folder, ids, transform):
        self.folder, self.ids, self.transform = folder, ids, transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.folder / f'{self.ids[index]}.png') as im:
            return self.transform(im.convert('RGB'))


@torch.inference_mode()
def predict(model, x, modes):
    p = model(x).float().softmax(1)
    result = {}
    if 'standard' in modes:
        result['standard'] = p.cpu().numpy()
    if 'tta' in modes:
        q = p.clone()
        for flip in (False, True):
            z = x.flip(-1) if flip else x
            for k in range(4):
                if not flip and k == 0:
                    continue
                q.add_(model(torch.rot90(z, k, (-2, -1))).float().softmax(1))
        result['tta'] = (q / 8).cpu().numpy()
    return result


def atomic_npz(path, probs, signature):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, probs=probs, signature=json.dumps(signature, sort_keys=True))
    os.replace(tmp, path)


def read_cache(path, expected, legacy=False):
    with np.load(path, allow_pickle=False) as data:
        p = data['probs']
        sig = json.loads(str(data['signature'].item()))
    if legacy:
        required = {k: expected[k] for k in ('checkpoint', 'config', 'ids')}
        if (sig.get('version') != 1 or any(sig.get(k) != v for k, v in required.items())
                or sig.get('mode', 'tta') != expected['mode']):
            raise ValueError(f'Legacy cache does not match checkpoint/config/IDs/mode: {path}')
    elif sig != expected:
        raise ValueError(f'Incompatible cache: {path}. Use a fresh --out directory.')
    check_probs(p, len(p))
    return p, sig


def write_csv(path, ids, p):
    check_probs(p, len(ids))
    df = pd.DataFrame(p, columns=COLS)
    df.insert(0, 'id', ids)
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    print(f'Exported {path} | {len(df)} rows', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--checkpoint-dir', type=Path, required=True, help='Directory with best.pt and config.json')
    parser.add_argument('--out', type=Path, help='Defaults to checkpoint directory')
    parser.add_argument('--mode', choices=['standard', 'tta', 'both'], default='both')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--smoke', action='store_true', help='8 images, no outputs')
    parser.add_argument('--legacy-cache', type=Path, help='Convert a complete existing submission NPZ; single mode only, no inference')
    a = parser.parse_args()
    if a.batch_size < 1 or a.workers < 0:
        parser.error('Invalid batch size or workers')
    if a.legacy_cache and (a.smoke or a.mode == 'both'):
        parser.error('--legacy-cache requires one mode and no --smoke')
    folder = a.checkpoint_dir.resolve()
    out = (a.out or folder).resolve()
    config_path, checkpoint = folder / 'config.json', folder / 'best.pt'
    cfg = json.loads(config_path.read_text())
    if cfg.get('labels') != list(range(10)) or cfg.get('normalization') != 'ImageNet':
        raise ValueError('Expected labels 0..9 and ImageNet normalization')
    size, arch, dropout = int(cfg['size']), cfg['arch'], float(cfg['dropout'])
    if size <= 0 or not 0 <= dropout < 1:
        raise ValueError('Invalid size or dropout')
    raw = a.root.resolve() / 'data/raw'
    sample = pd.read_csv(raw / 'sample_submission.csv', dtype={'id': str})
    if (list(sample.columns) != ['id', 'label'] or sample.empty or
            sample.id.isna().any() or not sample.id.is_unique):
        raise ValueError('Invalid sample_submission.csv')
    ids = sample.id.tolist()
    if a.smoke:
        ids = ids[:8]
    modes = ['standard', 'tta'] if a.mode == 'both' else [a.mode]
    base_sig = {'checkpoint': sha256(checkpoint), 'config': sha256(config_path),
                'ids': hashlib.sha256('\n'.join(ids).encode()).hexdigest()}
    if a.legacy_cache:
        mode = modes[0]
        p, source = read_cache(a.legacy_cache, {**base_sig, 'mode': mode}, legacy=True)
        check_probs(p, len(ids))
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / f'test_{mode}.csv', ids, p)
        (out / f'test_{mode}_metadata.json').write_text(json.dumps({'source': str(a.legacy_cache), 'signature': source}, indent=2))
        return
    device = a.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if (device == 'cuda' and not torch.cuda.is_available()) or (device == 'mps' and not torch.backends.mps.is_available()):
        raise RuntimeError(f'{device} unavailable')
    device = torch.device(device)
    sigs = {mode: {**base_sig, 'version': 2, 'mode': mode, 'device': str(device),
                   'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                   'trainer': sha256(Path(__file__).with_name('an2dl_cnn_ensemble_lean.py'))}
            for mode in modes}
    caches = {mode: out / f'export_{mode}_progress.npz' for mode in modes}
    results = {}
    for mode in modes:
        results[mode] = (read_cache(caches[mode], sigs[mode])[0]
                         if not a.smoke and caches[mode].exists() else np.empty((0, 10), dtype=np.float32))
        if len(results[mode]) > len(ids):
            raise ValueError(f'Cache longer than sample: {mode}')
    print(f'{arch} | {size}px | {device} | {len(ids)} images | {a.mode}', flush=True)
    if not a.smoke:
        out.mkdir(parents=True, exist_ok=True)
    if any(len(p) < len(ids) for p in results.values()):
        start = min(map(len, results.values()))
        missing = [i for i in ids[start:] if not (raw / 'test' / f'{i}.png').is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} images missing; first: {missing[:3]}')
        model, _, _ = build_model(arch, 10, dropout, pretrained=False)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'], strict=True)
        model = model.to(device).eval()
        _, transform = get_transforms(size)
        loader = DataLoader(TestImages(raw / 'test', ids[start:], transform), batch_size=a.batch_size,
                            shuffle=False, num_workers=a.workers, pin_memory=device.type == 'cuda')
        chunks = {m: [p] for m, p in results.items()}
        counts = {m: len(p) for m, p in results.items()}
        cursor, t0 = start, time.monotonic()
        for step, x in enumerate(loader, 1):
            end = cursor + len(x)
            active = [m for m in modes if counts[m] < end]
            for m, p in predict(model, x.to(device), active).items():
                check_probs(p, len(x))
                chunks[m].append(p[max(0, counts[m] - cursor):])
                counts[m] = end
            cursor = end
            if step == 1 or step % 10 == 0 or cursor == len(ids):
                print(f'{cursor}/{len(ids)} | {(time.monotonic()-t0):.1f}s', flush=True)
                if not a.smoke:
                    for m in modes:
                        atomic_npz(caches[m], np.concatenate(chunks[m]), sigs[m])
        results = {m: np.concatenate(chunks[m]) for m in modes}
    for m, p in results.items():
        check_probs(p, len(ids))
    if a.smoke:
        print('Smoke test passed. No files written.', flush=True)
        return
    for m, p in results.items():
        write_csv(out / f'test_{m}.csv', ids, p)
        (out / f'test_{m}_metadata.json').write_text(json.dumps(sigs[m], indent=2))


if __name__ == '__main__':
    main()
