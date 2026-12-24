"""Image-to-feature replay for SHIFT02 using the recovered SHIFT03 photometry module.
This driver was written after the original experiment. It is not the historical SHIFT02 source.
Usage: python verify_shift02_features.py DATASET.zip ARTIFACT_FOLDER
DATASET may also be an extracted directory. Use --limit 20 for a small check.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
from contextlib import ExitStack
import numpy as np
import pandas as pd
from PIL import Image
from photometry import features, exact_median, normalize014

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("artifacts", type=Path)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tolerance", type=float, default=1e-6)
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    with ExitStack() as stack:
        z = None if a.dataset.is_dir() else stack.enter_context(ZipFile(a.dataset))
        paths = a.dataset.rglob("*.png") if z is None else z.namelist()
        train = pd.read_csv(a.artifacts / "train_meta.csv")
        test = pd.read_csv(a.artifacts / "test_meta.csv")
        ids = set(train.id) | set(test.id)
        image_paths = {}
        for path in paths:
            name = Path(path).stem
            if name in ids and Path(path).suffix.lower() == ".png":
                if name in image_paths:
                    raise ValueError(f"Duplicate image: {name}")
                image_paths[name] = path
        for domain, meta, normalize in [
            ("clean", train, False), ("norm014", train, True), ("test", test, False)
        ]:
            ref = pd.read_csv(a.artifacts / f"features_{domain}.csv")
            assert ref.id.is_unique and meta.id.is_unique
            assert set(ref.id) == set(meta.id), f"ID mismatch: {domain}"
            ref = ref.set_index("id").loc[meta.id]
            if a.limit is not None:
                ref = ref.iloc[:a.limit]
            errors = np.zeros(len(ref.columns))
            for image_id, row in ref.iterrows():
                path = image_paths[image_id]
                with (open(path, "rb") if z is None else z.open(path)) as fp:
                    with Image.open(fp) as image:
                        x = np.asarray(image.convert("RGB"))
                if normalize:
                    x = normalize014(x, exact_median(x))
                values = features(x)
                assert set(values) == set(ref.columns)
                error = np.abs(np.array([values[k] for k in ref.columns]) - row.to_numpy(float))
                if not np.isfinite(error).all():
                    raise ValueError(f"Nonfinite comparison: {image_id}")
                errors = np.maximum(errors, error)
            print(f"{domain}: {len(ref)} images, max absolute error {errors.max():.8g}")
            for name, error in zip(ref.columns, errors):
                if error > a.tolerance:
                    print(f"  {name}: {error:.8g}")
            assert errors.max() <= a.tolerance, f"Feature replay mismatch: {domain}"

if __name__ == "__main__":
    main()
