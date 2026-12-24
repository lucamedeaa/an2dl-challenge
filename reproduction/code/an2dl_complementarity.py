"""Complementarity of a candidate model with the R02+F07 reference ensemble.

For every candidate run it reports, on the fixed 799-image validation split:
  * its own weighted F1 (all / strict / flagged subsets) and per-class F1;
  * the weighted F1 of the reference ensemble (R02+F07, uniform soft voting)
    and of reference + candidate (uniform soft voting over all members);
  * the gain, with a paired bootstrap 95% interval and P(gain > 0);
  * error complementarity: how many reference errors the candidate gets right,
    how often the two disagree, and how many images the fusion fixes/breaks.

Only validation predictions are used: no training, no GPU, a few seconds on CPU.

Examples (from the repository root):
    python an2dl_complementarity.py \
        --candidate C01=results/C01_resnext50/tta_predictions.csv
    python an2dl_complementarity.py \
        --candidate H01=baselines/predictions/H01/standard_predictions.csv \
        --candidate F04=baselines/predictions/F04/tta_predictions.csv

Caveat: the 799 images were already used for early stopping and model
selection, so every number here is optimistic. Use the gain to rank
candidates, not as an estimate of the leaderboard score.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = list(range(10))
PROB_COLS = [f"p_{c}" for c in CLASSES]


def weighted_f1(y, p):
    """Weighted F1 as in the leaderboard: per-class F1 weighted by support."""
    f1 = per_class_f1(y, p)
    support = np.bincount(y, minlength=10)
    return float((f1 * support).sum() / support.sum())


def per_class_f1(y, p):
    out = np.zeros(10)
    for c in CLASSES:
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        out[c] = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return out


def load_reference(path, ids):
    ref = pd.read_csv(path).set_index("id").loc[ids]
    members = sorted({c.rsplit("_p_", 1)[0] for c in ref.columns if "_p_" in c})
    probs = {m: ref[[f"{m}_p_{c}" for c in CLASSES]].to_numpy(float) for m in members}
    return probs, ref["label"].to_numpy(int)


def load_candidate(path, ids, y):
    df = pd.read_csv(path)
    if not df["id"].is_unique or set(df["id"]) != set(ids):
        raise ValueError(f"{path}: ids differ from the fixed 799-image validation split")
    df = df.set_index("id").loc[ids]
    if "label" in df and not np.array_equal(df["label"].to_numpy(int), y):
        raise ValueError(f"{path}: labels differ from the manifest")
    probs = df[PROB_COLS].to_numpy(float)
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError(f"{path}: probabilities must be finite and non-negative")
    if not np.allclose(probs.sum(1), 1, atol=1e-3):
        raise ValueError(f"{path}: probabilities do not sum to 1")
    return probs


def bootstrap_gain(y, p_base, p_new, reps, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    gains = np.empty(reps)
    for r in range(reps):
        i = rng.integers(0, n, n)
        gains[r] = weighted_f1(y[i], p_new[i]) - weighted_f1(y[i], p_base[i])
    return np.percentile(gains, [2.5, 97.5]), float((gains > 0).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--reference", type=Path, default=None,
                    help="Default: <root>/validation_reference_R02_F07.csv")
    ap.add_argument("--candidate", action="append", required=True, metavar="NAME=CSV",
                    help="Validation predictions (id,label,pred,p_0..p_9). Repeatable.")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()

    root = a.root
    split = pd.read_csv(root / "data/validation_split.csv")
    manifest = pd.read_csv(root / "data/train_manifest.csv").set_index("id")
    ids = split.loc[split["split"] == "validation", "id"].tolist()
    noisy = manifest.loc[ids, "noise_flag"].to_numpy(bool)

    ref_probs, y = load_reference(a.reference or root / "validation_reference_R02_F07.csv", ids)
    y_manifest = manifest.loc[ids, "label"].to_numpy(int)
    if not np.array_equal(y, y_manifest):
        raise ValueError("Reference labels differ from the manifest")

    p_ref = np.mean(list(ref_probs.values()), axis=0)
    pred_ref = p_ref.argmax(1)
    f1_ref = weighted_f1(y, pred_ref)
    ref_name = "+".join(ref_probs)
    print(f"Validation images: {len(ids)}  (strict {(~noisy).sum()}, flagged {noisy.sum()})")
    print(f"Reference {ref_name}: weighted F1 = {f1_ref:.4f}\n")

    rows, per_class = [], {}
    all_new = []
    for spec in a.candidate:
        name, path = spec.split("=", 1)
        p_new = load_candidate(root / path if not Path(path).is_absolute() else Path(path), ids, y)
        all_new.append(p_new)
        pred_new = p_new.argmax(1)

        p_ens = np.mean(list(ref_probs.values()) + [p_new], axis=0)
        pred_ens = p_ens.argmax(1)
        f1_ens = weighted_f1(y, pred_ens)
        (lo, hi), p_pos = bootstrap_gain(y, pred_ref, pred_ens, a.bootstrap, a.seed)

        ref_wrong = pred_ref != y
        rows.append({
            "model": name,
            "F1": weighted_f1(y, pred_new),
            "F1_strict": weighted_f1(y[~noisy], pred_new[~noisy]),
            "F1_flagged": weighted_f1(y[noisy], pred_new[noisy]),
            f"{ref_name}+model": f1_ens,
            "gain": f1_ens - f1_ref,
            "gain_CI95": f"[{lo:+.4f}, {hi:+.4f}]",
            "P(gain>0)": p_pos,
            "disagree_%": 100 * (pred_new != pred_ref).mean(),
            "ref_errors_it_gets_right": int((ref_wrong & (pred_new == y)).sum()),
            "fixed": int((ref_wrong & (pred_ens == y)).sum()),
            "broken": int((~ref_wrong & (pred_ens != y)).sum()),
        })
        per_class[name] = per_class_f1(y, pred_new)

    pd.set_option("display.width", 200)
    table = pd.DataFrame(rows).set_index("model")
    print(table.round(4).to_string())
    print(f"\n(reference errors: {(pred_ref != y).sum()} of {len(y)})")

    if len(all_new) > 1:
        p_all = np.mean(list(ref_probs.values()) + all_new, axis=0)
        print(f"\nReference + all candidates: weighted F1 = {weighted_f1(y, p_all.argmax(1)):.4f}")

    pc = pd.DataFrame(per_class, index=[f"class {c}" for c in CLASSES])
    pc.insert(0, ref_name, per_class_f1(y, pred_ref))
    pc["support"] = np.bincount(y, minlength=10)
    print("\nPer-class F1:")
    print(pc.round(3).to_string())
    print("\nCaveat: the validation set was used for early stopping/selection; "
          "numbers are optimistic. Use them to rank candidates.")


if __name__ == "__main__":
    main()
