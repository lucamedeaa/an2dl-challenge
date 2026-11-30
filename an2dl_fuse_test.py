"""Fuse test probability CSVs by ID; each input is one model or one aggregate block.
No inference or leaderboard-based selection. Run from repository root.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = [f'p_{i}' for i in range(10)]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_probs(path, ids):
    df = pd.read_csv(path, dtype={'id': str})
    if list(df.columns) != ['id', *COLS]:
        raise ValueError(f'Unexpected columns: {path}')
    if df.id.isna().any() or not df.id.is_unique or set(df.id) != set(ids):
        raise ValueError(f'Invalid ID membership: {path}')
    p = df.set_index('id').loc[ids, COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError(f'Invalid probabilities: {path}')
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--member', type=Path, action='append', required=True,
                        help='Probability CSV; repeat for each member or aggregate block')
    parser.add_argument('--weights', type=float, nargs='+', help='Optional nonnegative weights in member order; normalized to sum to one')
    parser.add_argument('--sample', type=Path, default=Path('data/raw/sample_submission.csv'))
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    paths = [p.resolve() for p in args.member]
    if len(set(paths)) != len(paths):
        parser.error('Duplicate member path')
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error('Output directory must be new or empty')
    sample = pd.read_csv(args.sample, dtype={'id': str})
    if list(sample.columns) != ['id', 'label'] or len(sample) != 14736 or sample.id.isna().any() or not sample.id.is_unique:
        raise ValueError('Expected official sample submission with 14,736 unique IDs')
    ids = sample.id.tolist()
    w = np.asarray(args.weights if args.weights is not None else np.ones(len(paths)), dtype=float)
    if w.shape != (len(paths),) or not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(w.sum()) or w.sum() <= 0:
        parser.error('Provide one finite nonnegative weight per member with positive finite sum')
    w /= w.sum()
    p = np.zeros((len(ids), 10), dtype=np.float64)
    members = []
    for path, weight in zip(paths, w):
        p += weight * load_probs(path, ids)
        members.append({'path': str(path), 'sha256': digest(path), 'weight': float(weight)})
        print(f'{weight:.6f}  {path}')
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError('Invalid fused probabilities')
    probs = pd.DataFrame(p, columns=COLS)
    probs.insert(0, 'id', ids)
    sub = pd.DataFrame({'id': ids, 'label': p.argmax(1)})
    args.out.mkdir(parents=True, exist_ok=True)
    probs.to_csv(args.out / 'test_probabilities.csv', index=False)
    sub.to_csv(args.out / 'submission.csv', index=False)
    (args.out / 'fusion.json').write_text(json.dumps({
        'method': 'weighted_soft_voting', 'members': members,
        'sample_sha256': digest(args.sample), 'rows': len(ids),
        'probabilities_sha256': digest(args.out / 'test_probabilities.csv'),
        'submission_sha256': digest(args.out / 'submission.csv')
    }, indent=2) + '\n')
    print(sub.label.value_counts().sort_index().reindex(range(10), fill_value=0).to_string())
    print(f'Fusion completed: {args.out} | {len(sub)} rows')


if __name__ == '__main__':
    main()
