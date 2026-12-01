"""D03 - Targeted photometric augmentation (workstream D).

Riusa il trainer comune SENZA modificarlo: prende get_transforms originale e
sostituisce solo il blocco ColorJitter(brightness=0.1, contrast=0.1, p=0.5)
con un profilo fotometrico calibrato sulle statistiche train/test (EDA).
Uso (dalla root della repo): stessi flag del trainer, con --augmentation erase|standard.
"""
import json
import sys
from pathlib import Path

from torchvision import transforms

import an2dl_cnn_ensemble_lean as T

PHOTO = {
    "brightness": (0.65, 1.0), "contrast": (0.85, 1.05), "saturation": (0.85, 1.0), "p_color": 0.5,
    "blur_kernel": 5, "blur_sigma": (0.1, 0.5), "p_blur": 0.3,
    "replaces": "RandomApply(ColorJitter(brightness=0.1, contrast=0.1), p=0.5)",
    "calibration": "2 giri su 400 immagini di train vs test (image_statistics.csv)",
}
ORIGINAL = T.get_transforms


def get_transforms_d03(size, profile="standard"):
    if profile not in ("standard", "erase"):
        raise ValueError("D03 usa solo --augmentation standard o erase")
    train, val = ORIGINAL(size, profile)
    steps = list(train.transforms)
    jitter = [i for i, t in enumerate(steps)
              if isinstance(t, transforms.RandomApply)
              and any(isinstance(x, transforms.ColorJitter) for x in t.transforms)]
    assert len(jitter) == 1, "atteso esattamente un blocco ColorJitter nel trainer"
    photo = [
        transforms.RandomApply([transforms.ColorJitter(brightness=PHOTO["brightness"],
                                                       contrast=PHOTO["contrast"],
                                                       saturation=PHOTO["saturation"])], p=PHOTO["p_color"]),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=PHOTO["blur_kernel"],
                                                        sigma=PHOTO["blur_sigma"])], p=PHOTO["p_blur"]),
    ]
    steps[jitter[0]:jitter[0] + 1] = photo
    return transforms.Compose(steps), val


if __name__ == "__main__":
    T.get_transforms = get_transforms_d03
    args = [a for a in sys.argv[1:] if a != "--member"]
    out = Path(args[args.index("--out") + 1])
    print("D03 photometric profile:", json.dumps(PHOTO), flush=True)
    sys.argv = [sys.argv[0]] + args
    T.train_member()
    (out / "d03_photometric.json").write_text(json.dumps(PHOTO, indent=2))
