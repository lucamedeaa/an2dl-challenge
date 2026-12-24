"""Validate archived held-out predictions and replay E06 without model training."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
CLASSES = tuple(range(10))
PROBS = [f"p_{i}" for i in CLASSES]
FOLDS = tuple(range(5))
BLOCKS = {"D1": "R1_dino", "S1": "R1_sig", "D2": "R2_dino", "S2": "R2_sig"}
SUBMISSION_NAMES = ("dinov3_siglip2_r2_5fold_geo_50_50_tta.csv", "R1R2_equal_arith.csv")
SUBMISSIONS = Path(__file__).resolve().parent / "submissions"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_columns(frame, columns, path):
    missing = set(columns) - set(frame.columns)
    require(not missing, f"Missing columns in {path}: {sorted(missing)}")


def validate_probabilities(values):
    p = np.asarray(values, dtype=float)
    require(p.ndim == 2 and p.shape[1] == len(CLASSES) and len(p) > 0, "Expected nonempty N×10 probabilities")
    require(np.isfinite(p).all() and (p >= 0).all(), "Invalid probabilities")
    require(np.allclose(p.sum(axis=1), 1, atol=1e-5, rtol=0), "Probability rows must sum to 1")
    return p


def load_manifest(artifacts=ARTIFACTS):
    source = artifacts / "cv_folds.csv"
    folds = pd.read_csv(source, dtype={"id": str, "group_id": str})
    manifest = pd.read_csv(artifacts / "train_manifest.csv", dtype={"id": str, "group_id": str})
    require_columns(folds, ["id", "label", "group_id", "fold"], source)
    require_columns(manifest, ["id", "label", "group_id", "alien_confirmed", "blank_confirmed", "keep_clean"], artifacts / "train_manifest.csv")
    require(len(manifest) == 4328 and manifest.id.notna().all() and manifest.id.is_unique, "Training manifest must contain 4,328 unique IDs")
    require(manifest.label.isin(CLASSES).all(), "Invalid training labels")
    for flag in ("alien_confirmed", "blank_confirmed", "keep_clean"):
        require(pd.api.types.is_bool_dtype(manifest[flag]) and not manifest[flag].isna().any(), f"Invalid boolean flag: {flag}")
    require(int(manifest.alien_confirmed.sum()) == 332 and int(manifest.blank_confirmed.sum()) == 1, "Unexpected cleaning counts")
    require(not (manifest.alien_confirmed & manifest.blank_confirmed).any(), "Exclusion flags overlap")
    require(manifest.keep_clean.equals(~(manifest.alien_confirmed | manifest.blank_confirmed)), "Clean policy disagrees with exclusion flags")
    clean = manifest.loc[manifest.keep_clean, ["id", "label", "group_id"]].sort_values("id").reset_index(drop=True)
    folds = folds.sort_values("id").reset_index(drop=True)
    require(len(folds) == 3995 and folds.id.is_unique, "Expected 3,995 unique held-out IDs")
    require(not folds.isna().any().any(), "Fold manifest contains missing values")
    require(clean.equals(folds[clean.columns]), "Clean manifest and CV membership disagree")
    require(set(folds.fold) == set(FOLDS), "Unexpected folds")
    require(set(folds.label) == set(CLASSES), "Unexpected labels")
    require(folds.groupby("group_id").fold.nunique().max() == 1, "A duplicate group crosses folds")
    require(folds.group_id.nunique() == 3639, "Unexpected group count")
    return folds


def load_predictions(path):
    df = pd.read_csv(path, dtype={"id": str})
    require_columns(df, ["id", "label", *PROBS], path)
    require(df.id.notna().all() and df.id.str.strip().ne("").all() and df.id.is_unique, f"Missing or duplicate IDs in {path}")
    require(df.label.isin(CLASSES).all(), f"Invalid class labels in {path}")
    p = validate_probabilities(df[PROBS])
    if "pred" in df:
        require(np.array_equal(df.pred, p.argmax(axis=1)), f"Predicted labels disagree with probabilities in {path}")
    return df.set_index("id").sort_index()


def load_block(artifacts, block, folds):
    """Use each prediction only on the fold for which its model was held out."""
    parts = []
    for k in FOLDS:
        path = artifacts / "E06" / block / f"fold_{k}" / "tta_predictions.csv"
        expected = folds.loc[folds.fold == k].set_index("id").sort_index()
        df = load_predictions(path)
        require(df.index.equals(expected.index), f"Incorrect held-out IDs in {path}")
        require(np.array_equal(df.label, expected.label), f"Incorrect labels in {path}")
        if "fold" in df:
            require(df.fold.eq(k).all(), f"Incorrect fold metadata in {path}")
        parts.append(df[PROBS])
    return validate_probabilities(pd.concat(parts).sort_index().to_numpy())


def fuse(probabilities, *, geometric=False, weights=None):
    matrices = [validate_probabilities(p) for p in probabilities]
    require(bool(matrices), "At least one matrix is required")
    require(all(p.shape == matrices[0].shape for p in matrices), "Probability shapes differ")
    w = np.full(len(matrices), 1 / len(matrices)) if weights is None else np.asarray(weights, dtype=float)
    require(w.shape == (len(matrices),) and np.isfinite(w).all() and (w >= 0).all() and np.isclose(w.sum(), 1), "Invalid ensemble weights")
    stacked = np.stack(matrices)
    if geometric:
        logp = np.tensordot(w, np.log(np.clip(stacked, 1e-12, 1)), axes=1)
        result = np.exp(logp - logp.max(axis=1, keepdims=True))
    else:
        result = np.tensordot(w, stacked, axes=1)
    return result / result.sum(axis=1, keepdims=True)


def weighted_f1(y, p):
    return float(f1_score(y, p.argmax(axis=1), average="weighted", zero_division=0))


def replay(artifacts=ARTIFACTS, *, optimize=False):
    folds = load_manifest(artifacts)
    y = folds.label.to_numpy()
    p = {key: load_block(artifacts, block, folds) for key, block in BLOCKS.items()}
    result = {
        "R1 DINOv3": weighted_f1(y, p["D1"]),
        "R1 arithmetic (50:50)": weighted_f1(y, fuse([p["D1"], p["S1"]])),
        "R1 geometric (50:50)": weighted_f1(y, fuse([p["D1"], p["S1"]], geometric=True)),
        "R2 geometric (50:50)": weighted_f1(y, fuse([p["D2"], p["S2"]], geometric=True)),
        "R1+R2 uniform arithmetic": weighted_f1(y, fuse(list(p.values()))),
    }
    if optimize:
        stack = np.stack(list(p.values()))
        # Same constrained 0.05 grid as the historical E06 notebook.
        grid = (np.array(w) / 20 for w in itertools.product(range(10), repeat=4) if sum(w) == 20)
        # The grid uses many small BLAS operations; avoid thread oversubscription.
        with threadpool_limits(limits=1, user_api="blas"):
            result["R1+R2 OOF-optimized arithmetic"] = max(weighted_f1(y, np.tensordot(w, stack, 1)) for w in grid)
    return result


def verify_submission_copies(submissions=SUBMISSIONS):
    """Verify shipped CSVs against their archived uploaded copies, not test labels."""
    reference_ids = None
    for name in SUBMISSION_NAMES:
        path = submissions / name
        uploaded = submissions / "kaggle_uploaded" / name
        require(path.read_bytes() == uploaded.read_bytes(), f"Archived submission differs from uploaded copy: {name}")
        frame = pd.read_csv(path, dtype={"id": str})
        require(list(frame.columns) == ["id", "label"], f"Invalid submission schema: {name}")
        require(len(frame) == 14736 and frame.id.notna().all() and frame.id.is_unique, f"Invalid test ID coverage: {name}")
        require(frame.label.isin(CLASSES).all(), f"Invalid submitted class labels: {name}")
        ids = pd.Index(frame.id).sort_values()
        if reference_ids is None:
            reference_ids = ids
        else:
            require(ids.equals(reference_ids), "Submission test IDs disagree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--optimize", action="store_true", help="Also replay historical OOF grid search (slower)")
    args = parser.parse_args()
    print("CV manifest SHA-256:", hashlib.sha256((args.artifacts / "cv_folds.csv").read_bytes()).hexdigest())
    for name, value in replay(args.artifacts, optimize=args.optimize).items():
        print(f"{name:32} {value:.4f}")
    print("Archived OOF replay only; no model training or Kaggle test labels used.")


if __name__ == "__main__":
    main()
