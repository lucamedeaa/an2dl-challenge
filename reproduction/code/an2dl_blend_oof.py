"""Choose ensemble weights on out-of-fold probabilities and report how much of the gain is real.

Weights are a grid on the simplex (probability average, as an2dl_fuse_test.py does). Reported:
each member alone, the reference blend (--ref, default equal weights), the best grid weights
in-sample, a nested estimate (weights chosen on four folds, scored on the fifth) and the paired
bootstrap standard error of the gain over the reference. Run from the repository root.

Example:
    python an2dl_blend_oof.py \
        --oof results/cv_dinov3_student_sky/aggregate/oof_tta.csv \
              results/cv_siglip2_base_256_student_sky/cv_siglip2_base_256_student_sky/aggregate/oof_tta.csv \
              results/cv_siglip2_so400m_256_student_sky/aggregate/oof_tta.csv \
        --ref 0.6 0.4 0
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

COLS = [f'p_{i}' for i in range(10)]


def wf1(y, p):
    return f1_score(y, p.argmax(1), average='weighted')


def grid(m, step):
    n = round(1 / step)
    for c in itertools.product(range(n + 1), repeat=m - 1):
        if sum(c) <= n:
            yield np.array([*c, n - sum(c)]) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--oof', nargs='+', required=True, help='OOF files with id,label,fold,p_0..p_9')
    ap.add_argument('--ref', type=float, nargs='+', help='Reference weights (default: equal)')
    ap.add_argument('--step', type=float, default=0.05)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    frames = [pd.read_csv(f, dtype={'id': str}).sort_values('id').reset_index(drop=True) for f in a.oof]
    base = frames[0]
    for f, df in zip(a.oof, frames):
        if not (df.id.values == base.id.values).all() or not (df.label.values == base.label.values).all() \
                or not (df.fold.values == base.fold.values).all():
            raise ValueError(f'{f}: ids, labels or folds differ from {a.oof[0]}')
    y, fold = base.label.to_numpy(), base.fold.to_numpy()
    P = np.stack([df[COLS].to_numpy() for df in frames])  # members x images x classes
    m = len(frames)
    ref = np.ones(m) / m if a.ref is None else np.array(a.ref) / sum(a.ref)
    if len(ref) != m:
        raise ValueError('--ref needs one weight per OOF file')
    blend = lambda w, idx=slice(None): np.tensordot(w, P[:, idx], 1)
    weights = list(grid(m, a.step))

    for f, p in zip(a.oof, P):
        print(f'{wf1(y, p):.4f}  {f}')
    ref_score = wf1(y, blend(ref))
    print(f'{ref_score:.4f}  reference blend {np.round(ref, 3).tolist()}')
    scores = [wf1(y, blend(w)) for w in weights]
    best = weights[int(np.argmax(scores))]
    print(f'{max(scores):.4f}  best grid weights {np.round(best, 3).tolist()} (in-sample, optimistic)')

    nested = np.zeros((len(y), 10))
    chosen = []
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        w = weights[int(np.argmax([wf1(y[tr], blend(w, tr)) for w in weights]))]
        chosen.append(np.round(w, 3).tolist())
        nested[va] = blend(w, va)
    nested_score = wf1(y, nested)
    print(f'{nested_score:.4f}  nested estimate (weights per fold: {chosen})')

    rng = np.random.default_rng(a.seed)
    pb, pr = blend(best).argmax(1), blend(ref).argmax(1)
    gains = []
    for _ in range(a.bootstrap):
        i = rng.integers(0, len(y), len(y))
        gains.append(f1_score(y[i], pb[i], average='weighted') - f1_score(y[i], pr[i], average='weighted'))
    print(f'gain of best over reference: {max(scores) - ref_score:+.4f} (bootstrap SE {np.std(gains):.4f}); '
          f'nested gain {nested_score - ref_score:+.4f}')
    print(json.dumps({'weights': np.round(best, 3).tolist(), 'members': a.oof}))


if __name__ == '__main__':
    main()
