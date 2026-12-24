"""Fold-wise teacher for self-training: pseudo-labels on the test set without fold leakage.

For fold k the teacher is the GEOMETRIC mean (mean of log-probabilities, renormalized)
of the fold-k models of the given CV blocks (variant of an2dl_cv_teacher.py used for round 2).
None of them has seen the labels of fold k, so a student trained on fold k's training
images plus these pseudo-labels can still be evaluated on fold k.

For each fold the script also:
  * fits a temperature on the OOF predictions of the OTHER folds (calibration);
  * estimates P(teacher correct | confidence) on those OOF predictions, in confidence bins;
  * writes pseudo_fold_k.csv: id, calibrated soft labels p_0..p_9, confidence and a weight
    equal to the estimated probability that the teacher is right at that confidence.
With --label-shift-alpha > 0 the soft labels are also corrected for the difference between
training and test class proportions: for fold k the test proportions are estimated with
soft BBSE (an2dl_label_shift.py) from the calibrated OOF of the other folds, and the soft
labels are multiplied by (pi_test / pi_train) ** alpha and renormalized. Confidence and
weights still come from the uncorrected calibrated probabilities, where the reliability
table was measured.
teacher_summary.json reports OOF F1, calibration error before/after, the bins and the
class distribution of the pseudo-labels.

Example:
    python an2dl_cv_teacher_geo.py --blocks results/cv_siglip2_base_256 results/cv_convnext_dinov3 \
        --mode tta --out results/teacher_siglip_dinov3
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from an2dl_label_shift import bbse

PROBS = [f'p_{i}' for i in range(10)]
BINS = np.array([0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001])


def weighted_f1(y, pred, classes=10):
    cm = np.zeros((classes, classes))
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float((f1 * cm.sum(1)).sum() / cm.sum())


def temper(p, t):
    logits = np.log(np.clip(p, 1e-12, 1)) / t
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p, y):
    grid = np.exp(np.linspace(np.log(0.3), np.log(5.0), 200))
    nll = [-np.log(np.clip(temper(p, t)[np.arange(len(y)), y], 1e-12, 1)).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def ece(p, y):
    conf, hit = p.max(1), p.argmax(1) == y
    idx = np.digitize(conf, BINS) - 1
    return float(sum(abs(hit[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(len(BINS) - 1) if (idx == b).any()))


def reliability(p, y):
    conf, hit = p.max(1), p.argmax(1) == y
    idx = np.digitize(conf, BINS) - 1
    table = []
    for b in range(len(BINS) - 1):
        m = idx == b
        table.append({'from': float(BINS[b]), 'to': float(min(BINS[b + 1], 1.0)), 'n': int(m.sum()),
                      'accuracy': float(hit[m].mean()) if m.any() else None})
    return table


def bin_accuracy(table, conf):
    """Weight of each pseudo-label: OOF accuracy of its confidence bin (monotone, empty bins filled)."""
    acc = np.array([row['accuracy'] if row['accuracy'] is not None else np.nan for row in table])
    acc = pd.Series(acc).ffill().bfill().to_numpy()
    acc = np.maximum.accumulate(acc)
    return acc[np.clip(np.digitize(conf, BINS) - 1, 0, len(acc) - 1)]


def gmean(ps):
    l = np.mean([np.log(np.clip(p, 1e-12, 1)) for p in ps], 0)
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--blocks', type=Path, nargs='+', required=True, help='CV block folders with fold_0 ... fold_4')
    ap.add_argument('--mode', choices=['standard', 'tta'], default='tta')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--label-shift-alpha', type=float, default=0.0,
                    help='Strength of the class-proportion correction of the soft labels; 0 disables it')
    a = ap.parse_args()

    folds = range(5)
    oof, test = {}, {}
    for k in folds:
        vals, tests = [], []
        for block in a.blocks:
            v = pd.read_csv(block / f'fold_{k}' / f'{a.mode}_predictions.csv').set_index('id').sort_index()
            t = pd.read_csv(block / f'fold_{k}' / f'test_{a.mode}.csv', dtype={'id': str}).set_index('id')
            vals.append(v)
            tests.append(t)
        for v in vals[1:]:
            if not (v.index.equals(vals[0].index) and (v.label == vals[0].label).all()):
                raise ValueError(f'Blocks disagree on the validation images of fold {k}.')
        for t in tests[1:]:
            if not t.index.equals(tests[0].index):
                raise ValueError(f'Blocks disagree on the test ids of fold {k}.')
        oof[k] = (vals[0].label.to_numpy(), gmean([v[PROBS].to_numpy() for v in vals]), vals[0].index)
        test[k] = (tests[0].index, gmean([t[PROBS].to_numpy() for t in tests]))

    y_all = np.concatenate([oof[k][0] for k in folds])
    p_all = np.concatenate([oof[k][1] for k in folds])
    summary = {'blocks': [str(b) for b in a.blocks], 'mode': a.mode, 'label_shift_alpha': a.label_shift_alpha,
               'teacher_oof_weighted_f1': weighted_f1(y_all, p_all.argmax(1)),
               'teacher_oof_ece': ece(p_all, y_all), 'folds': {}}
    a.out.mkdir(parents=True, exist_ok=True)
    for k in folds:
        others = [j for j in folds if j != k]
        y_o = np.concatenate([oof[j][0] for j in others])
        p_o = np.concatenate([oof[j][1] for j in others])
        t = fit_temperature(p_o, y_o)
        table = reliability(temper(p_o, t), y_o)
        ids, p_test = test[k]
        q = temper(p_test, t)
        conf = q.max(1)
        weight = bin_accuracy(table, conf)
        shift = None
        if a.label_shift_alpha > 0:
            pi_train = np.bincount(y_o, minlength=10) / len(y_o)
            pi_test = np.maximum(bbse(temper(p_o, t), y_o, q), 1e-3)
            pi_test /= pi_test.sum()
            q = q * (pi_test / pi_train) ** a.label_shift_alpha
            q /= q.sum(1, keepdims=True)
            shift = {'pi_train': pi_train.round(4).tolist(), 'pi_test': pi_test.round(4).tolist()}
        out = pd.DataFrame(q, columns=PROBS)
        out.insert(0, 'id', ids)
        out['confidence'] = conf
        out['weight'] = weight
        out.to_csv(a.out / f'pseudo_fold_{k}.csv', index=False)
        y_k, p_k, _ = oof[k]
        summary['folds'][f'fold_{k}'] = {
            'temperature': t, 'teacher_f1_on_fold': weighted_f1(y_k, p_k.argmax(1)),
            'ece_fold_before': ece(p_k, y_k), 'ece_fold_after': ece(temper(p_k, t), y_k),
            'reliability_other_folds': table,
            'test_mean_confidence': float(conf.mean()), 'test_mean_weight': float(weight.mean()),
            'test_share_conf_above_0.9': float((conf > 0.9).mean()),
            'test_class_share': (np.bincount(q.argmax(1), minlength=10) / len(q)).round(4).tolist(),
            'label_shift': shift}
        f = summary['folds'][f'fold_{k}']
        print(f'fold {k}: T={t:.2f} | teacher F1 {f["teacher_f1_on_fold"]:.4f} | ECE {f["ece_fold_before"]:.3f} -> '
              f'{f["ece_fold_after"]:.3f} | test conf {f["test_mean_confidence"]:.3f}, weight {f["test_mean_weight"]:.3f}, '
              f'>0.9: {f["test_share_conf_above_0.9"]:.2f}', flush=True)
        if shift:
            print(f'        test proportions {shift["pi_test"]} | pseudo-label argmax share {f["test_class_share"]}', flush=True)
    (a.out / 'teacher_summary.json').write_text(json.dumps(summary, indent=2))
    print(f'Teacher OOF weighted F1 {summary["teacher_oof_weighted_f1"]:.4f} | ECE {summary["teacher_oof_ece"]:.3f}')
    print('Reliability on folds 1-4 (calibrated), used for the fold-0 weights:')
    for row in summary['folds']['fold_0']['reliability_other_folds']:
        if row['n']:
            print(f'  conf {row["from"]:.2f}-{row["to"]:.2f}: n={row["n"]:4d}  accuracy {row["accuracy"]:.3f}')
    print(f'Written to {a.out}')


if __name__ == '__main__':
    main()
