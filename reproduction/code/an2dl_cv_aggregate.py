"""Aggregate the five folds of a cross-validation block.

Outputs, in --out:
  oof_standard.csv / oof_tta.csv   id,label,fold,pred,p_0..p_9 for every clean image, each
                                   predicted only by the model that did not train on it;
  test_standard.csv / test_tta.csv id,p_0..p_9, uniform mean of the five fold models;
  cv_summary.json                  pooled OOF metrics, per-fold metrics, mean and std.

Example:
    python an2dl_cv_aggregate.py --root . --runs results/cv_convnext_base --out results/cv_convnext_base/aggregate
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROBS = [f'p_{i}' for i in range(10)]


def scores(y, pred):
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y, pred, average='weighted', zero_division=0))}


def check_probs(p, n):
    if p.shape[0] != n or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-4):
        raise ValueError('Invalid probability matrix.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--runs', type=Path, required=True, help='Folder containing fold_0 ... fold_4')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--folds-file', default='data/cv_folds.csv')
    a = ap.parse_args()

    folds = pd.read_csv(a.root / a.folds_file)
    sample = pd.read_csv(a.root / 'data/raw/sample_submission.csv', dtype={'id': str})
    test_ids = sample.id.tolist()
    dirs = [a.runs / f'fold_{k}' for k in range(5)]
    missing = [str(d) for d in dirs if not (d / 'metrics.json').is_file()]
    if missing:
        raise FileNotFoundError(f'Incomplete folds: {missing}')
    a.out.mkdir(parents=True, exist_ok=True)

    # The same backbone, data and hyperparameters are required in every fold.
    configs = [json.loads((d / 'config.json').read_text()) for d in dirs]
    per_fold_keys = ('fold', 'pseudo_sha256', 'train_fingerprint', 'val_fingerprint', 'class_counts', 'train_samples', 'val_samples', 'out', 'root')
    environment_keys = ('gpu', 'cuda', 'torch', 'torchvision', 'timm', 'device', 'batch_size', 'accum_steps')
    for k in environment_keys:
        if len({str(c.get(k)) for c in configs}) > 1:
            print(f'WARNING: folds differ in {k}: {[c.get(k) for c in configs]}')
    effective = {c.get('effective_batch') for c in configs}
    if len(effective) > 1:
        raise ValueError(f'Folds differ in effective batch size: {effective}')
    keys = [k for k in configs[0] if k not in per_fold_keys + environment_keys]
    for k in keys:
        if any(c.get(k) != configs[0][k] for c in configs[1:]):
            raise ValueError(f'Folds differ in configuration key "{k}".')

    summary = {'runs': str(a.runs), 'folds_sha256': configs[0].get('folds_sha256'), 'model': configs[0].get('model'), 'folds': {}}
    for mode in ('standard', 'tta'):
        files = [d / f'{mode}_predictions.csv' for d in dirs]
        if not all(f.is_file() for f in files):
            continue
        parts = []
        for k, f in enumerate(files):
            df = pd.read_csv(f)
            expected = set(folds.loc[folds.fold == k, 'id'])
            if set(df.id) != expected or not df.id.is_unique:
                raise ValueError(f'{f}: IDs do not match fold {k} of the manifest.')
            check_probs(df[PROBS].to_numpy(), len(df))
            df.insert(2, 'fold', k)
            parts.append(df)
            summary['folds'].setdefault(f'fold_{k}', {})[mode] = scores(df.label, df.pred)
        oof = pd.concat(parts).set_index('id').loc[folds.id].reset_index()
        if (oof.label.to_numpy() != folds.label.to_numpy()).any():
            raise ValueError('OOF labels do not match the manifest.')
        oof.to_csv(a.out / f'oof_{mode}.csv', index=False)
        per_fold = [summary['folds'][f'fold_{k}'][mode]['weighted_f1'] for k in range(5)]
        summary[f'oof_{mode}'] = {**scores(oof.label, oof.pred), 'rows': len(oof),
                                  'fold_weighted_f1_mean': float(np.mean(per_fold)),
                                  'fold_weighted_f1_std': float(np.std(per_fold, ddof=1))}

    for mode in ('standard', 'tta'):
        files = [d / f'test_{mode}.csv' for d in dirs]
        if not all(f.is_file() for f in files):
            continue
        stack = []
        for f in files:
            df = pd.read_csv(f, dtype={'id': str})
            if df.id.tolist() != test_ids:
                raise ValueError(f'{f}: IDs or order differ from sample_submission.csv')
            p = df[PROBS].to_numpy()
            check_probs(p, len(test_ids))
            stack.append(p)
        mean = np.mean(stack, axis=0)
        check_probs(mean, len(test_ids))
        out = pd.DataFrame(mean, columns=PROBS)
        out.insert(0, 'id', test_ids)
        out.to_csv(a.out / f'test_{mode}.csv', index=False)
        summary[f'test_{mode}'] = {'rows': len(out), 'models': 5,
                                   'sha256': hashlib.sha256((a.out / f'test_{mode}.csv').read_bytes()).hexdigest(),
                                   'class_share': np.bincount(mean.argmax(1), minlength=10).tolist()}

    (a.out / 'cv_summary.json').write_text(json.dumps(summary, indent=2))
    for mode in ('standard', 'tta'):
        if f'oof_{mode}' in summary:
            s = summary[f'oof_{mode}']
            print(f'OOF {mode}: weighted F1 {s["weighted_f1"]:.4f} | folds {s["fold_weighted_f1_mean"]:.4f} '
                  f'± {s["fold_weighted_f1_std"]:.4f}')
    print(f'Written to {a.out}')


if __name__ == '__main__':
    main()
