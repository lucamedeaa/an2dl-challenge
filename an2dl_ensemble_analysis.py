"""CPU-only diagnostics for the two submitted ensembles. No model fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, classification_report

CLASSES = np.arange(10)
COLS = [f'p_{i}' for i in CLASSES]
MEMBERS = {
    'R02': ('R02_resnet50_higher_lr', 'tta'),
    'F04': ('F04_densenet121', 'tta'),
    'F07': ('F07_densenet121_layerwise', 'tta'),
    'H01': ('H01_densenet_high_lr', 'standard'),
    'H02': ('H02_densenet_unweighted', 'tta'),
}
OLD = ['R02', 'F07']
NEW = list(MEMBERS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_probs(p, n, name):
    require(p.shape == (n, 10) and np.isfinite(p).all() and (p >= 0).all()
            and np.allclose(p.sum(1), 1, atol=1e-5), f'Invalid probabilities: {name}')
    return p.astype(np.float64)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_val(root, name, mode, ids, y):
    path = root / 'baselines/predictions' / name / f'{mode}_predictions.csv'
    df = pd.read_csv(path, dtype={'id': str})
    require(df.id.is_unique and set(df.id) == set(ids), f'Wrong validation IDs: {path}')
    df = df.set_index('id').loc[ids]
    require(np.array_equal(df.label.to_numpy(), y), f'Wrong validation labels: {path}')
    p = validate_probs(df[COLS].to_numpy(), len(ids), name)
    require(np.array_equal(p.argmax(1), df.pred.to_numpy()), f'Argmax mismatch: {path}')
    return p


def load_test(root, name, folder, mode, ids):
    run = 'submission_R02_F07' if name in OLD else 'submission_085'
    suffix = '_standard_progress.npz' if mode == 'standard' else '_progress.npz'
    path = root / 'results' / run / (folder + suffix)
    with np.load(path, allow_pickle=False) as data:
        sig = json.loads(str(data['signature'].item()))
        p = validate_probs(data['probs'], len(ids), name)
    require(sig.get('ids') == hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
            f'Test ID order mismatch: {path}')
    require(sig.get('mode', 'tta') == mode, f'Wrong inference mode: {path}')
    for key, file in [('checkpoint', 'best.pt'), ('config', 'config.json')]:
        require(sig.get(key) == sha256(root / 'checkpoints' / folder / file),
                f'Cache {key} mismatch: {path}')
    return p


def average(probs, names):
    return np.stack([probs[n] for n in names]).mean(0)


def score(y, pred):
    return f1_score(y, pred, labels=CLASSES, average='weighted', zero_division=0)


def metrics(y, p):
    pred = p.argmax(1)
    correct = pred == y
    confidence = p.max(1)
    bins = np.minimum((confidence * 10).astype(int), 9)
    ece = sum((bins == b).mean() * abs(correct[bins == b].mean() - confidence[bins == b].mean())
              for b in range(10) if (bins == b).any())
    return dict(weighted_f1=score(y, pred), accuracy=correct.mean(),
                macro_f1=f1_score(y, pred, labels=CLASSES, average='macro', zero_division=0),
                errors=int((~correct).sum()), ece_10=ece,
                nll=-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean(),
                brier=np.square(p - np.eye(10)[y]).sum(1).mean(),
                confidence_correct=confidence[correct].mean() if correct.any() else np.nan,
                confidence_wrong=confidence[~correct].mean() if (~correct).any() else np.nan)


def group_bootstrap(y, old, new, groups, reps=2000):
    # Resample whole detected duplicate groups, keeping old/new paired.
    _, g = np.unique(groups, return_inverse=True)
    n = g.max() + 1
    cms = np.zeros((2, n, 10, 10), dtype=np.int64)
    for i, pred in enumerate([old, new]):
        np.add.at(cms[i], (g, y, pred), 1)
    rng = np.random.default_rng(42)
    result = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        cm = np.einsum('g,mgij->mij', w, cms)
        support, predicted = cm.sum(2), cm.sum(1)
        denom = support + predicted
        f = np.divide(2 * np.diagonal(cm, axis1=1, axis2=2), denom,
                      out=np.zeros_like(denom, dtype=float), where=denom != 0)
        scores = (f * support).sum(1) / support.sum(1)
        result.append([*scores, scores[1] - scores[0]])
    a = np.array(result)
    return pd.DataFrame({'estimate': [score(y, old), score(y, new), score(y, new)-score(y, old)],
                         'p025': np.quantile(a, .025, axis=0), 'p975': np.quantile(a, .975, axis=0)},
                        index=['ENS_old', 'ENS_new', 'delta_new_minus_old'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    args = ap.parse_args()
    root = args.root.resolve()
    out = root / 'results/ensemble_analysis'
    out.mkdir(parents=True, exist_ok=True)
    val = pd.read_csv(root / 'data/validation_split.csv', dtype={'id': str, 'group_id': str})
    val = val.loc[val.split == 'validation'].sort_values('id')
    require(len(val) == 799 and val.id.is_unique and val.group_id.notna().all(), 'Unexpected validation split')
    ids, y = val.id.tolist(), val.label.to_numpy(dtype=int)
    require(np.isin(y, CLASSES).all(), 'Invalid validation labels')
    sample = pd.read_csv(root / 'data/raw/sample_submission.csv', dtype={'id': str})
    test_ids = sample.id.tolist()
    require(len(sample) == 14736 and sample.id.is_unique and sample.id.notna().all(), 'Unexpected test IDs')
    v = {n: load_val(root, n, mode, ids, y) for n, (_, mode) in MEMBERS.items()}
    t = {n: load_test(root, n, folder, mode, test_ids) for n, (folder, mode) in MEMBERS.items()}
    for p in (v, t):
        p['ENS_old'] = average(p, OLD)
        p['ENS_new'] = average(p, NEW)
    for name, run in [('ENS_old', 'submission_R02_F07'), ('ENS_new', 'submission_085')]:
        path = root / 'results' / run / 'submission.csv'
        if not path.exists():
            print(f'WARNING: Missing original CSV: {path}')
            reconstructed = pd.DataFrame({
                'id': test_ids,
                'label': t[name].argmax(1)
            })
            reconstructed.to_csv(
                out / f'{name}_reconstructed.csv', index=False
            )
            print(reconstructed.label.value_counts().sort_index())
            continue
        sub = pd.read_csv(path, dtype={'id': str})
        require(sub.id.is_unique and set(sub.id) == set(test_ids), f'Submission IDs mismatch: {run}')
        require(np.array_equal(sub.set_index('id').loc[test_ids].label, t[name].argmax(1)),
                f'Cache ensemble does not reproduce submission: {run}')
    print('Validation IDs, labels, cache signatures and available submission checks passed.')
    m = pd.DataFrame({n: metrics(y, p) for n, p in v.items()}).T
    m.to_csv(out / 'validation_metrics.csv')
    print('\nVALIDATION METRICS\n', m.round(5).to_string())
    correct = np.stack([v[n].argmax(1) == y for n in NEW], axis=1)
    oracle = correct.any(1).mean()
    print(f'\nOracle accuracy: {oracle:.5f}; all five wrong: {(~correct.any(1)).sum()} / {len(y)}')
    wrong = (~correct).astype(int)
    pd.DataFrame(wrong.T @ wrong, index=NEW, columns=NEW).to_csv(out / 'shared_errors.csv')
    rows = []
    for i, n in enumerate(NEW):
        p = average(v, [k for k in NEW if k != n])
        rows.append(dict(model=n, unique_correct=int((correct[:, i] & (correct.sum(1)==1)).sum()),
                         f1_without=score(y, p.argmax(1)),
                         delta_without=score(y, p.argmax(1))-m.loc['ENS_new','weighted_f1']))
    loo = pd.DataFrame(rows).set_index('model')
    loo.to_csv(out / 'leave_one_out.csv')
    print('\nCOMPLEMENTARITY\n', loo.round(5).to_string())
    old, new = v['ENS_old'].argmax(1), v['ENS_new'].argmax(1)
    classes = pd.DataFrame({'support': np.bincount(y, minlength=10),
                            'old_errors': np.bincount(y[old != y], minlength=10),
                            'new_errors': np.bincount(y[new != y], minlength=10)})
    for n, pred in [('old', old), ('new', new)]:
        classes[f'{n}_f1'] = f1_score(y, pred, labels=CLASSES, average=None, zero_division=0)
        pd.DataFrame(confusion_matrix(y, pred, labels=CLASSES), index=CLASSES, columns=CLASSES).to_csv(out / f'confusion_{n}.csv')
    classes.to_csv(out / 'class_errors.csv')
    print('\nPER CLASS\n', classes.round(4).to_string())
    detail = val[['id','label','group_id']].copy()
    for n,p in v.items():
        detail[n+'_pred'] = p.argmax(1)
        detail[n+'_confidence'] = p.max(1)
    detail['all_wrong'] = ~correct.any(1)
    detail.loc[new != y].to_csv(out / 'ensemble_errors.csv', index=False)
    print(f'New correct / old wrong: {((new == y) & (old != y)).sum()}; new wrong / old correct: {((new != y) & (old == y)).sum()}')
    shift, priors, reliability = [], [], []
    for split,p in [('validation', v), ('test', t)]:
        votes = np.stack([p[n].argmax(1) for n in NEW], axis=1)
        agree = (votes == votes[:, :1]).all(1)
        for n,q in p.items():
            conf = q.max(1)
            shift.append(dict(split=split, model=n, mean_confidence=conf.mean(),
                              entropy=-(q*np.log(np.clip(q,1e-15,1))).sum(1).mean(),
                              high_confidence=(conf>=.9).mean(),
                              all_five_agree=agree.mean() if n=='ENS_new' else np.nan,
                              high_conf_disagreement=((conf>=.9)&~agree).mean() if n=='ENS_new' else np.nan))
            priors.append(pd.DataFrame({'split':split,'model':n,'class':CLASSES,
                                        'predicted_fraction':np.bincount(q.argmax(1),minlength=10)/len(q)}))
            if split=='validation':
                bins=np.minimum((conf*10).astype(int),9)
                for b in range(10):
                    mask=bins==b
                    if mask.any():
                        reliability.append(dict(model=n,bin=b,count=mask.sum(),confidence=conf[mask].mean(),accuracy=(q.argmax(1)[mask]==y[mask]).mean()))
    shift = pd.DataFrame(shift)
    shift.to_csv(out / 'prediction_shift.csv', index=False)
    pd.concat(priors).to_csv(out / 'predicted_priors.csv', index=False)
    pd.DataFrame(reliability).to_csv(out / 'reliability.csv', index=False)
    print('\nENSEMBLE SHIFT (unlabelled test; not test accuracy)\n', shift[shift.model=='ENS_new'].round(4).to_string(index=False))
    boot = group_bootstrap(y, old, new, val.group_id.to_numpy())
    boot.to_csv(out / 'paired_group_bootstrap.csv')
    print('\nPAIRED GROUP BOOTSTRAP (conditional on selected models)\n',boot.round(5).to_string())
    print('\nNote: selection on this same validation can bias the estimated gain; bootstrap does not fix that.')
    print('Oracle accuracy is not achievable performance and is not weighted F1.')
    print(f'Outputs: {out}')


if __name__ == '__main__':
    main()
