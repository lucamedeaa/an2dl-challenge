"""SHIFT02: train-vs-test domain discriminator on photometric image features (reproduction).

Provenance. The original SHIFT02 source file was not archived. This module reimplements its
classifier from the saved SHIFT02 features and metadata; it is derived from the team's
reproduction script `reproduce_shift02.py` (same data, folds, weights and model settings,
split into functions so that the notebook can show and call them). The classifier reads the 28 photometric features from the original saved CSV files.
The recovered SHIFT03 photometry module is included separately in photometry.py;
its numerical agreement with the original SHIFT02 images has not been verified.

Protocol. Domain label 0 = clean training image, 1 = test image. Training images keep their
shared CV fold (data/cv_folds.csv); test images get a seeded random five-way split. Each
domain has equal total weight. Out-of-fold domain probabilities give AUC, balanced accuracy
and balanced Brier score.

Reproducibility. With scikit-learn <= 1.8 the scores match the saved domain_classifier.csv
to at least six decimals (clean AUC 0.962489, norm014 AUC 0.998836): exactly with numpy 2.5.5,
with differences up to 1.1e-6 with numpy 2.5.3. scikit-learn 1.9 changes
HistGradientBoostingClassifier and gives AUC 0.962594 for clean (0.9626 at four decimals).

Usage (from code/):
    python an2dl_shift02.py ../artifacts/E04/shift02
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

SEED = 42
N_FOLDS = 5
NON_FEATURES = ('id', 'width', 'height')     # identifiers and constant image size, not features


def load_features(folder, domain='clean'):
    """Saved photometric features of the training images and of the test images.

    domain: 'clean' = original training images, 'norm014' = training images rescaled to a
    median pixel of 0.14 (the test sky level). Returns the two feature tables and the CV fold
    of every training image."""
    folder = Path(folder)
    train = pd.read_csv(folder / f'features_{domain}.csv')
    test = pd.read_csv(folder / 'features_test.csv')
    meta = pd.read_csv(folder / 'train_meta.csv')
    test_meta = pd.read_csv(folder / 'test_meta.csv')
    assert train.id.is_unique and test.id.is_unique
    assert train.id.equals(meta.id) and test.id.equals(test_meta.id)
    assert set(meta.fold) == set(range(N_FOLDS))
    return train, test, meta.fold.to_numpy()


def domain_dataset(train, test):
    """Stack training (label 0) and test (label 1) images into one feature matrix."""
    cols = [c for c in train if c not in NON_FEATURES]
    X = np.vstack([train[cols].to_numpy(), test[cols].to_numpy()])
    y = np.r_[np.zeros(len(train), int), np.ones(len(test), int)]
    return X, y, cols


def domain_folds(train_folds, n_test, seed=SEED):
    """Training images keep their CV fold; test images are spread over the folds at random (seeded)."""
    test_folds = np.empty(n_test, int)
    test_folds[np.random.default_rng(seed).permutation(n_test)] = np.arange(n_test) % N_FOLDS
    return np.r_[train_folds, test_folds]


def balanced_weights(y):
    """Sample weights that give the two domains equal total weight (mean weight 1)."""
    return np.where(y == 1, .5 / (y == 1).sum(), .5 / (y == 0).sum()) * len(y)


def histgb():
    """Gradient-boosted trees used as the domain discriminator."""
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1, random_state=SEED)


def oof_domain_probabilities(X, y, folds):
    """Out-of-fold probability that each image is a test image."""
    pred = np.zeros(len(y))
    for f in range(N_FOLDS):
        fit = folds != f
        model = histgb()
        with threadpool_limits(limits=2):
            model.fit(X[fit], y[fit], sample_weight=balanced_weights(y[fit]))
            pred[~fit] = model.predict_proba(X[~fit])[:, 1]
    return pred


def domain_scores(y, pred):
    """AUC, balanced accuracy (threshold 0.5) and domain-balanced Brier score."""
    w = np.where(y == 1, .5 / (y == 1).sum(), .5 / (y == 0).sum())
    return {'auc': roc_auc_score(y, pred),
            'balanced_acc': balanced_accuracy_score(y, pred >= .5),
            'balanced_brier': np.average((y - pred) ** 2, weights=w)}


def discriminate(folder, domain='clean'):
    """Full SHIFT02 discriminator for one training domain: scores and number of features."""
    train, test, train_folds = load_features(folder, domain)
    X, y, cols = domain_dataset(train, test)
    pred = oof_domain_probabilities(X, y, domain_folds(train_folds, len(test)))
    return domain_scores(y, pred), len(cols)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help='folder with features_*.csv, train_meta.csv, test_meta.csv')
    args = parser.parse_args()
    saved_path = args.folder / 'domain_classifier.csv'
    saved = pd.read_csv(saved_path) if saved_path.exists() else None
    for domain in ('clean', 'norm014'):
        scores, n_features = discriminate(args.folder, domain)
        print(f'{domain}: {n_features} features')
        for key, value in scores.items():
            line = f'  {key}: {value:.12f}'
            if saved is not None:
                ref = saved[(saved.domain == domain) & (saved.block == 'all_photometry') & (saved.method == 'histgb')]
                line += f' | saved: {float(ref[key].iloc[0]):.12f}'
            print(line)


if __name__ == '__main__':
    main()
