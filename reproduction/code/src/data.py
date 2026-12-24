"""Shared dataset loader for the AN2DL challenge.
The fixed split and quality annotations are read from versioned CSV files.
Model-specific resize, normalization and augmentation are supplied by callers.
"""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor


def select_samples(root, split, policy="clean"):
    """Return samples for a fixed split and a training-only cleaning policy."""
    root = Path(root)
    if split not in {"train", "validation", "strict_validation", "test"}:
        raise ValueError(f"Unknown split: {split}")
    if policy not in {"clean", "strict_clean"}:
        raise ValueError(f"Unsupported policy: {policy}")

    if split == "test":
        samples = pd.read_csv(root / "data/raw/sample_submission.csv")[["id"]]
    else:
        manifest = pd.read_csv(root / "data/train_manifest.csv")
        assignments = pd.read_csv(root / "data/validation_split.csv")
        samples = manifest.merge(
            assignments, on=["id", "label", "group_id"],
            how="inner", validate="one_to_one",
        )
        if len(samples) != len(manifest) or len(samples) != len(assignments):
            raise ValueError("Manifest and split do not match.")

        fixed_split = "validation" if split == "strict_validation" else split
        samples = samples.loc[samples["split"] == fixed_split]
        if split == "strict_validation" or (
            split == "train" and policy == "strict_clean"
        ):
            samples = samples.loc[samples["keep_strict_clean"]]

        samples = samples[["id", "label"]]

    if not samples["id"].is_unique or samples.empty:
        raise ValueError("Selected samples are empty or contain duplicate IDs.")
    return samples.reset_index(drop=True)


class GalaxyDataset(Dataset):
    """Return (image, label) for labeled data and (image, id) for test data."""

    def __init__(self, root, split, policy="clean", transform=None):
        self.root = Path(root)
        self.split = split
        self.samples = select_samples(self.root, split, policy)
        self.transform = ToTensor() if transform is None else transform
        folder = "test" if split == "test" else "train"
        self.image_dir = self.root / "data" / "raw" / folder

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples.iloc[index]
        image_id = row["id"]
        with Image.open(self.image_dir / f"{image_id}.png") as image:
            image = self.transform(image.convert("RGB"))

        target = image_id if self.split == "test" else int(row["label"])
        return image, target
