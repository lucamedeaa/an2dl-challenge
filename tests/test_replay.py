"""Regression and integrity tests for CPU-only archived prediction replay."""

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from reproduction.replay import ARTIFACTS, PROBS, SUBMISSIONS, SUBMISSION_NAMES, fuse, load_block, load_manifest, load_predictions, replay, validate_probabilities, verify_submission_copies


class ReplayTests(unittest.TestCase):
    def test_group_integrity(self):
        folds = load_manifest()
        self.assertEqual(len(folds), 3995)
        self.assertEqual(folds.groupby("group_id").fold.nunique().max(), 1)

    def test_reported_ensemble_scores(self):
        expected = {
            "R1 DINOv3": 0.8575,
            "R1 arithmetic (50:50)": 0.8646,
            "R1 geometric (50:50)": 0.8654,
            "R2 geometric (50:50)": 0.8678,
            "R1+R2 uniform arithmetic": 0.8687,
            "R1+R2 OOF-optimized arithmetic": 0.8716,
        }
        self.assertEqual({name: round(value, 4) for name, value in replay(optimize=True).items()}, expected)

    def test_geometric_and_arithmetic_fusion(self):
        a = np.array([[0.9, 0.1] + [0.0] * 8])
        b = np.array([[0.2, 0.8] + [0.0] * 8])
        np.testing.assert_allclose(fuse([a, b]), 0.5 * (a + b))
        g = fuse([a, b], geometric=True)
        self.assertAlmostEqual(g.sum(), 1)
        self.assertAlmostEqual(g[0, 0] / g[0, 1], 1.5)

    def test_invalid_probability_rows(self):
        for bad in [np.zeros((1, 10)), np.full((1, 10), np.nan), np.full((1, 9), 1 / 9), np.array([[-0.1, 1.1] + [0] * 8])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_probabilities(bad)

    def test_invalid_weights(self):
        valid = np.full((1, 10), 0.1)
        with self.assertRaises(ValueError):
            fuse([valid, valid], weights=[0.6, 0.6])

    def test_duplicate_ids_rejected(self):
        row = {"id": "train_1", "label": 0, **dict.fromkeys(PROBS, 0.1)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.csv"
            pd.DataFrame([row, row]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate IDs"):
                load_predictions(path)

    def test_group_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copyfile(ARTIFACTS / "train_manifest.csv", path / "train_manifest.csv")
            folds = pd.read_csv(ARTIFACTS / "cv_folds.csv")
            group = folds.loc[folds.group_id.duplicated(), "group_id"].iloc[0]
            index = folds.index[folds.group_id == group][0]
            folds.loc[index, "fold"] = (folds.loc[index, "fold"] + 1) % 5
            folds.to_csv(path / "cv_folds.csv", index=False)
            with self.assertRaisesRegex(ValueError, "crosses folds"):
                load_manifest(path)

    def test_wrong_held_out_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            relative = Path("E06/R2_dino/fold_0/tta_predictions.csv")
            dest = path / relative
            dest.parent.mkdir(parents=True)
            frame = pd.read_csv(ARTIFACTS / relative)
            frame.loc[0, "id"] = "wrong_id"
            frame.to_csv(dest, index=False)
            with self.assertRaisesRegex(ValueError, "Incorrect held-out IDs"):
                load_block(path, "R2_dino", load_manifest())

    def test_inconsistent_cleaning_policy_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copyfile(ARTIFACTS / "cv_folds.csv", path / "cv_folds.csv")
            manifest = pd.read_csv(ARTIFACTS / "train_manifest.csv")
            excluded = manifest.index[manifest.alien_confirmed][0]
            manifest.loc[excluded, "keep_clean"] = True
            manifest.to_csv(path / "train_manifest.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Clean policy"):
                load_manifest(path)

    def test_missing_prediction_columns_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.csv"
            pd.DataFrame([{"id": "train_1", "label": 0}]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                load_predictions(path)

    def test_submission_archive_integrity(self):
        verify_submission_copies()

    def test_modified_submission_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copytree(SUBMISSIONS, path, dirs_exist_ok=True)
            submission = path / SUBMISSION_NAMES[0]
            submission.write_bytes(submission.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "differs from uploaded copy"):
                verify_submission_copies(path)

    def test_predictions_have_expected_classes(self):
        path = ARTIFACTS / "E06/R2_dino/fold_0/tta_predictions.csv"
        frame = load_predictions(path)
        self.assertTrue(frame.index.is_unique)
        self.assertEqual(frame[PROBS].shape[1], 10)


if __name__ == "__main__":
    unittest.main()
