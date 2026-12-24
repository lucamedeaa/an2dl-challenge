"""ARMS01 pilot: compare the arm-focused variants with the rotation baseline on one fold.

For each variant (and for both standard and D4-TTA predictions) it prints:
  * weighted F1 (primary metric) and macro F1, with the delta against the baseline;
  * recall of classes 5, 6, 7 and the number of errors inside the 5/6/7 block;
  * errors corrected and introduced with respect to the baseline (same image IDs);
  * the GO/STOP decision fixed BEFORE looking at the results:
      GO   = weighted F1 (standard) >= baseline + 0.005  AND  fewer errors in the 5/6/7 block
      STOP = anything else.

Example (from the repository root):
    .venv\\Scripts\\python.exe an2dl_arms_compare.py --fold 0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score

SPIRALS = [5, 6, 7]
GO_DELTA = 0.005
VARIANTS = {'A_mask': 'mask only', 'B_stretch': 'stretch only', 'C_both': 'mask + stretch'}


def load(path):
    df = pd.read_csv(path, dtype={'id': str})
    if not df.id.is_unique:
        raise ValueError(f'Duplicate IDs in {path}')
    return df.set_index('id').sort_index()


def summary(df):
    y, p = df.label.to_numpy(), df.pred.to_numpy()
    labels = sorted(df.label.unique())
    block = df.label.isin(SPIRALS) & df.pred.isin(SPIRALS) & (df.label != df.pred)
    return {'weighted_f1': f1_score(y, p, labels=labels, average='weighted', zero_division=0),
            'macro_f1': f1_score(y, p, labels=labels, average='macro', zero_division=0),
            **{f'recall_{c}': recall_score(y, p, labels=[c], average='macro', zero_division=0) for c in SPIRALS},
            'errors': int((y != p).sum()), 'errors_567': int(block.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--baseline', type=Path, default=Path('results/dinov3_student_rot'))
    ap.add_argument('--pilot', type=Path, default=Path('results/arms_pilot'))
    args = ap.parse_args()

    for mode in ('standard', 'tta'):
        base = load(args.baseline / f'fold_{args.fold}' / f'{mode}_predictions.csv')
        b = summary(base)
        rows = [{'run': 'baseline (rot)', **b, 'fixed': 0, 'introduced': 0}]
        decisions = []
        extra = {}
        for name, desc in VARIANTS.items():
            path = args.pilot / name / f'fold_{args.fold}' / f'{mode}_predictions.csv'
            if not path.is_file():
                continue  # variant not run on this fold
            var = load(path)
            if not var.index.equals(base.index) or not (var.label == base.label).all():
                raise ValueError(f'{path}: IDs or labels differ from the baseline')
            s = summary(var)
            base_ok, var_ok = base.pred == base.label, var.pred == var.label
            extra[name] = (var, s)
            rows.append({'run': f'{name} ({desc})', **s,
                         'fixed': int((~base_ok & var_ok).sum()), 'introduced': int((base_ok & ~var_ok).sum())})
            if mode == 'standard':
                delta = s['weighted_f1'] - b['weighted_f1']
                go = delta >= GO_DELTA and s['errors_567'] < b['errors_567']
                decisions.append(f'{name}: delta weighted F1 {delta:+.4f}, errors 5/6/7 '
                                 f'{b["errors_567"]} -> {s["errors_567"]}  =>  {"GO" if go else "STOP"}')
        table = pd.DataFrame(rows).set_index('run')
        print(f'\n=== Fold {args.fold} | {mode.upper()} predictions ===')
        print(table.to_string(float_format=lambda v: f'{v:.4f}'))
        if mode == 'standard' and decisions:
            print('\nDecision (criterion fixed before the runs, on STANDARD predictions):')
            for d in decisions:
                print('  ' + d)
        y = base.label.to_numpy()
        labels = sorted(base.label.unique())
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
        for name, (var, _) in extra.items():
            d = np.array([f1_score(y[i], var.pred.to_numpy()[i], labels=labels, average='weighted', zero_division=0)
                          - f1_score(y[i], base.pred.to_numpy()[i], labels=labels, average='weighted', zero_division=0)
                          for i in draws])
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f'\n{name} ({mode}): paired bootstrap of delta weighted F1, 2000 draws: '
                  f'95% CI [{lo:+.4f}, {hi:+.4f}], P(delta > 0) = {(d > 0).mean():.2f}')
        print(f'\nConfusion matrices ({mode}), rows = true class, columns = predicted:')
        for name, frame in [('baseline', base)] + [(n, v) for n, (v, _) in extra.items()]:
            cm = pd.DataFrame(confusion_matrix(y, frame.pred, labels=labels), index=labels, columns=labels)
            print(f'-- {name}\n{cm.to_string()}')


if __name__ == '__main__':
    main()
