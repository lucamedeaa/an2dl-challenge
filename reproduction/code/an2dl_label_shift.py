"""Label-shift correction of an ensemble: estimate the test class proportions and reweight.

Under label shift p(x | y) is the same in train and test while p(y) changes, so the
Bayes-optimal test posterior is  p_test(y | x) ~ p_train(y | x) * pi_test(y) / pi_train(y).
The training proportions are known; the test proportions are estimated without labels:
  * BBSE (black-box shift estimation): solve C w = mu, where C is the joint distribution of
    (predicted class, true class) on the OOF predictions and mu the predicted-class
    distribution on the test set; pi_test = w * pi_train. A soft version uses probabilities
    instead of argmax counts. Bootstrap over test images gives an interval;
  * EM (Saerens et al. 2002) on the test probabilities, reported as a cross-check only,
    since it assumes calibrated probabilities.

The strength of the correction (posterior * (pi_test / pi_train) ** alpha) is chosen
before looking at any leaderboard, by simulation on the OOF predictions: for each fold k
the estimator is calibrated on the other folds, fold k is resampled to the estimated test
proportions, its proportions are re-estimated and the weighted F1 with and without
correction is compared. alpha = 0 (no correction) is always among the candidates, and a
control with no shift checks the cost of correcting when nothing changed.

Example:
    python an2dl_label_shift.py \
        --oof results/cv_dinov3_student/aggregate/oof_tta.csv:0.6 results/cv_siglip2_base_256_student/aggregate/oof_tta.csv:0.4 \
        --test results/cv_dinov3_student/aggregate/test_tta.csv:0.6 results/cv_siglip2_base_256_student/aggregate/test_tta.csv:0.4 \
        --out results/label_shift/students_60_40
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROBS = [f'p_{i}' for i in range(10)]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def weighted_f1(y, pred, classes=10):
    cm = np.zeros((classes, classes))
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1e-9), tp / np.maximum(cm.sum(1), 1e-9)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float((f1 * cm.sum(1)).sum() / cm.sum())


def weighted_mix(specs, labelled):
    """'file:weight' list -> weighted mean probabilities (rows sorted by id)."""
    frames, weights = [], []
    for spec in specs:
        path, _, weight = spec.rpartition(':')
        frames.append(pd.read_csv(path, dtype={'id': str}).set_index('id').sort_index())
        weights.append(float(weight))
    for f in frames[1:]:
        if not f.index.equals(frames[0].index):
            raise ValueError('Input files do not share the same ids.')
    w = np.array(weights) / sum(weights)
    p = sum(wi * f[PROBS].to_numpy() for wi, f in zip(w, frames))
    extra = frames[0][['label', 'fold']] if labelled else None
    return frames[0].index, p, extra


def bbse(p_cal, y_cal, p_target, soft=True):
    """Test class proportions from a calibration set with labels and an unlabelled target."""
    k = p_cal.shape[1]
    pi_cal = np.bincount(y_cal, minlength=k) / len(y_cal)
    if soft:
        C = np.zeros((k, k))
        for c in range(k):
            C[:, c] = p_cal[y_cal == c].sum(0) / len(y_cal)
        mu = p_target.mean(0)
    else:
        C = np.zeros((k, k))
        np.add.at(C, (p_cal.argmax(1), y_cal), 1 / len(y_cal))
        mu = np.bincount(p_target.argmax(1), minlength=k) / len(p_target)
    w = np.clip(np.linalg.lstsq(C, mu, rcond=None)[0], 0, None)
    pi = w * pi_cal
    return pi / pi.sum()


def em(p, pi_train, iterations=200):
    pi = pi_train.copy()
    for _ in range(iterations):
        q = p * pi / pi_train
        q /= q.sum(1, keepdims=True)
        pi = q.mean(0)
    return pi


def adjust(p, ratio, alpha):
    q = p * ratio ** alpha
    return q / q.sum(1, keepdims=True)


def simulate(p, y, fold, pi_train, target, n, reps, rng, soft):
    """Mean weighted F1 per alpha when fold k is resampled to `target` proportions."""
    scores = np.zeros((reps, len(ALPHAS)))
    for r in range(reps):
        k = r % 5
        cal = fold != k
        ev = np.where(fold == k)[0]
        idx = np.concatenate([rng.choice(ev[y[ev] == c], int(round(target[c] * n)), replace=True)
                              for c in range(10) if target[c] > 0 and (y[ev] == c).any()])
        pt, yt = p[idx], y[idx]
        ratio = bbse(p[cal], y[cal], pt, soft) / pi_train
        scores[r] = [weighted_f1(yt, adjust(pt, ratio, a).argmax(1)) for a in ALPHAS]
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--oof', nargs='+', required=True, help='OOF files (id,label,fold,p_*) as path:weight')
    ap.add_argument('--test', nargs='+', required=True, help='Test files (id,p_*) as path:weight, same order and weights')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reps', type=int, default=500, help='Simulation repetitions')
    ap.add_argument('--bootstrap', type=int, default=500, help='Bootstrap repetitions over test images')
    ap.add_argument('--hard', action='store_true', help='Argmax BBSE instead of the soft version')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    soft = not a.hard

    _, p, meta = weighted_mix(a.oof, labelled=True)
    y, fold = meta.label.to_numpy().astype(int), meta.fold.to_numpy().astype(int)
    test_ids, q, _ = weighted_mix(a.test, labelled=False)
    pi_train = np.bincount(y, minlength=10) / len(y)

    pi_bbse = bbse(p, y, q, soft)
    boot = np.array([bbse(p, y, q[rng.integers(0, len(q), len(q))], soft) for _ in range(a.bootstrap)])
    pi_em = em(q, pi_train)
    pi_check = em(p, pi_train)  # should return the training proportions on OOF itself
    ratio = pi_bbse / pi_train

    shifted = simulate(p, y, fold, pi_train, pi_bbse, len(q), a.reps, rng, soft)
    control = simulate(p, y, fold, pi_train, pi_train, len(q), a.reps // 2, rng, soft)
    gain = shifted - shifted[:, [0]]
    best = int(np.argmax(shifted.mean(0)))
    alpha = ALPHAS[best]

    print(f'OOF weighted F1 (no shift): {weighted_f1(y, p.argmax(1)):.4f}')
    print(f'\n{"class":>5s} {"train":>7s} {"test BBSE":>10s} {"95% interval":>16s} {"EM":>7s} {"ratio":>6s}')
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    for c in range(10):
        print(f'{c:5d} {pi_train[c]:7.3f} {pi_bbse[c]:10.3f}   [{lo[c]:.3f}, {hi[c]:.3f}] {pi_em[c]:7.3f} {ratio[c]:6.2f}')
    print(f'EM sanity check on OOF (max deviation from train proportions): {np.abs(pi_check - pi_train).max():.3f}')
    print(f'\nSimulation, fold resampled to the estimated test proportions ({a.reps} repetitions):')
    for i, al in enumerate(ALPHAS):
        print(f'  alpha {al:4.2f}: weighted F1 {shifted[:, i].mean():.4f} | gain {gain[:, i].mean():+.4f} | '
              f'P(gain > 0) {(gain[:, i] > 0).mean():.2f} | no-shift control {control[:, i].mean() - control[:, 0].mean():+.4f}')
    print(f'Chosen alpha: {alpha}')

    adjusted = adjust(q, ratio, alpha)
    before, after = q.argmax(1), adjusted.argmax(1)
    a.out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(adjusted, columns=PROBS)
    frame.insert(0, 'id', test_ids)
    frame.to_csv(a.out / 'test_adjusted.csv', index=False)
    pd.DataFrame({'id': test_ids, 'label': after}).to_csv(a.out / f'submission_alpha{alpha:g}.csv', index=False)
    summary = {
        'oof': a.oof, 'test': a.test, 'soft_bbse': soft,
        'pi_train': pi_train.round(4).tolist(), 'pi_test_bbse': pi_bbse.round(4).tolist(),
        'pi_test_bbse_interval': [lo.round(4).tolist(), hi.round(4).tolist()], 'pi_test_em': pi_em.round(4).tolist(),
        'simulation': {str(al): {'weighted_f1': float(shifted[:, i].mean()), 'gain': float(gain[:, i].mean()),
                                 'p_gain_positive': float((gain[:, i] > 0).mean()),
                                 'no_shift_control_gain': float(control[:, i].mean() - control[:, 0].mean())}
                       for i, al in enumerate(ALPHAS)},
        'alpha': alpha, 'test_labels_changed': int((before != after).sum()),
        'predicted_counts_before': np.bincount(before, minlength=10).tolist(),
        'predicted_counts_after': np.bincount(after, minlength=10).tolist()}
    (a.out / 'label_shift_summary.json').write_text(json.dumps(summary, indent=2))
    print(f'\nTest labels changed: {summary["test_labels_changed"]} of {len(q)}')
    print('Predicted counts before:', summary['predicted_counts_before'])
    print('Predicted counts after: ', summary['predicted_counts_after'])
    print(f'Written to {a.out}')


if __name__ == '__main__':
    main()
