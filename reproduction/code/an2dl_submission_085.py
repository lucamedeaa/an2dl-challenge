"""Equal soft voting: R02/F04/F07/H02 D4 TTA, H01 standard. Reuse validated R02/F07 caches."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

MEMBERS = [('R02_resnet50_higher_lr', 'resnet50', 224, 'tta'),
           ('F04_densenet121', 'densenet121', 256, 'tta'),
           ('F07_densenet121_layerwise', 'densenet121', 256, 'tta'),
           ('H01_densenet_high_lr', 'densenet121', 256, 'standard'),
           ('H02_densenet_unweighted', 'densenet121', 256, 'tta')]
REUSE = {'R02_resnet50_higher_lr', 'F07_densenet121_layerwise'}


class TestImages(Dataset):
    def __init__(self, folder, ids, size):
        self.folder, self.ids = folder, ids
        self.transform = transforms.Compose([
            transforms.Resize((size, size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.folder / f'{self.ids[index]}.png') as im:
            return self.transform(im.convert('RGB'))


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_model(folder, arch, size):
    cfg = json.loads((folder / 'config.json').read_text())
    if cfg.get('arch') != arch or cfg.get('size') != size or cfg.get('labels') != list(range(10)):
        raise ValueError(f'Unexpected architecture, size or labels: {folder}')
    if arch == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(cfg['dropout']), nn.Linear(model.fc.in_features, 10))
    else:
        model = models.densenet121(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(cfg['dropout']), nn.Linear(model.classifier.in_features, 10))
    checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.eval()


@torch.inference_mode()
def predict_tta(model, x):
    total = None
    for flip in (False, True):
        z = x.flip(-1) if flip else x
        for k in range(4):
            p = model(torch.rot90(z, k, (-2, -1))).float().softmax(1)
            total = p if total is None else total + p
    return (total / 8).cpu().numpy()


def valid_probs(p, n):
    return (p.shape == (n, 10) and np.isfinite(p).all() and
            (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5))


def save_progress(path, probs, signature):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, probs=probs, signature=signature)
    os.replace(tmp, path)


def run_member(folder, name, arch, size, image_dir, ids, device, batch, workers, out, smoke, mode):
    cache = out / (f'{name}_progress.npz' if mode == 'tta' else f'{name}_standard_progress.npz')
    # Do not silently reuse predictions from a different checkpoint, sample order or backend.
    signature = json.dumps({'version': 1, 'checkpoint': sha256(folder / 'best.pt'),
                            'config': sha256(folder / 'config.json'),
                            'ids': hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                            'device': str(device), 'torch': torch.__version__})
    if mode == 'standard':
        signature = json.dumps({**json.loads(signature), 'mode': 'standard'})
    previous = np.empty((0, 10), dtype=np.float32)
    if not smoke and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if str(data['signature'].item()) != signature:
                raise ValueError(f'Incompatible saved predictions: {cache}. Choose a new --out directory.')
            previous = data['probs']
        if len(previous) > len(ids) or not valid_probs(previous, len(previous)):
            raise ValueError(f'Invalid saved predictions: {cache}')
    start_at = len(previous)
    if start_at == len(ids):
        print(f'{name}: complete predictions reused.', flush=True)
        return previous
    model = load_model(folder, arch, size).to(device)
    dataset = TestImages(image_dir, ids[start_at:], size)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers,
                        pin_memory=device.type == 'cuda')
    chunks = [previous]
    start = time.monotonic()
    count = start_at
    print(f'\n{name} | {size}px | {device} | {mode} | starting at {count}/{len(ids)}', flush=True)
    for step, x in enumerate(loader, 1):
        with torch.inference_mode():
            x = x.to(device)
            p = (predict_tta(model, x) if mode == 'tta' else
                 model(x).float().softmax(1).cpu().numpy())
        if not valid_probs(p, len(x)):
            raise RuntimeError('Non-finite or invalid probabilities')
        chunks.append(p)
        count += len(p)
        if step % 10 == 0 or step == len(loader) or step == 1:
            elapsed = time.monotonic() - start
            eta = elapsed / (count - start_at) * (len(ids) - count) / 60
            print(f'{name}: {count}/{len(ids)} ({100*count/len(ids):.1f}%) | ETA {eta:.1f} min', flush=True)
            if not smoke:
                save_progress(cache, np.concatenate(chunks), signature)
    result = np.concatenate(chunks)
    if not valid_probs(result, len(ids)):
        raise RuntimeError('Invalid final member probabilities')
    del model, loader, dataset
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--checkpoints', type=Path, default=Path('checkpoints'))
    p.add_argument('--out', type=Path, default=Path('results/submission_085'))
    p.add_argument('--reuse-from', type=Path, default=Path('results/submission_R02_F07'))
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=0, help='0 avoids macOS multiprocessing issues')
    p.add_argument('--device', choices=['auto', 'mps', 'cuda', 'cpu'], default='auto')
    p.add_argument('--smoke', action='store_true', help='Test all five models on 8 images, do not save submission')
    a = p.parse_args()
    if a.batch_size < 1 or a.workers < 0:
        p.error('Invalid batch size or workers')
    root = a.root.resolve()
    checkpoints = (root / a.checkpoints).resolve()
    out = (root / a.out).resolve()
    reuse = (root / a.reuse_from).resolve()
    raw = root / 'data/raw'
    sample = pd.read_csv(raw / 'sample_submission.csv', dtype={'id': str})
    if list(sample.columns) != ['id', 'label'] or len(sample) != 14736 or sample.id.isna().any() or not sample.id.is_unique:
        raise ValueError('Expected sample_submission.csv with 14,736 unique IDs and id,label columns')
    ids = sample.id.tolist()
    missing = [i for i in ids if not (raw / 'test' / f'{i}.png').is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} test images missing, first: {missing[:3]}')
    for name, _, _, _ in MEMBERS:
        for file in ('config.json', 'best.pt'):
            path = checkpoints / name / file
            if not path.is_file():
                raise FileNotFoundError(path)
    device = a.device
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable in this Python environment')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    device = torch.device(device)
    if a.smoke:
        ids = ids[:8]
    else:
        out.mkdir(parents=True, exist_ok=True)
        reuse.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device} | images: {len(ids)} | batch: {a.batch_size} | 4 TTA models (8 views) + 1 standard model', flush=True)
    results = [run_member(checkpoints / name, name, arch, size, raw / 'test', ids,
                          device, a.batch_size, a.workers,
                          reuse if name in REUSE else out, a.smoke, mode)
               for name, arch, size, mode in MEMBERS]
    probs = np.mean(np.stack(results).astype(np.float64), axis=0)
    if not valid_probs(probs, len(ids)):
        raise RuntimeError('Invalid ensemble probabilities')
    if a.smoke:
        print('Smoke test passed. No submission written.', flush=True)
        return
    submission = pd.DataFrame({'id': ids, 'label': probs.argmax(1)})
    assert submission.id.tolist() == sample.id.tolist()
    assert submission.label.between(0, 9).all()
    path = out / 'submission.csv'
    tmp = path.with_suffix('.tmp')
    submission.to_csv(tmp, index=False)
    os.replace(tmp, path)
    print(f'\nSubmission ready: {path} | {len(submission)} rows', flush=True)
    print(submission.label.value_counts().sort_index().to_string(), flush=True)


if __name__ == '__main__':
    main()
