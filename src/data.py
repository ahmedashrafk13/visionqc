"""Data pipeline for MVTec AD.

Fair-comparison protocol
------------------------
MVTec AD ships defect images only in the official test set, while the official
train set contains exclusively good parts. The autoencoder trains on good parts
alone, but a supervised classifier needs defect examples. To compare the two
paradigms honestly:

  * The official test set is split 50/50 (stratified by defect type) into a
    SUPERVISED-TRAIN pool and a shared EVAL set.
  * Supervised model: trains on official-train good images + the supervised
    pool (with a small stratified validation split carved out of it).
  * Autoencoder: trains on official-train good images only (10% held out as
    good-only validation for threshold calibration).
  * Both models are scored on the identical shared EVAL set, which neither
    has ever seen.
"""
import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import (DATA_ROOT, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE_AE,
                     IMG_SIZE_CLS, RESULTS_DIR, SEED, get_profile)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def _images_in(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def make_splits(category: str, seed: int = SEED, data_root: Path = DATA_ROOT) -> dict:
    """Build the fair-comparison splits. Records are (path, label, defect_type),
    label 0 = good, 1 = defective."""
    root = data_root / category
    if not (root / "train" / "good").exists():
        raise FileNotFoundError(f"MVTec category not found at {root}")

    rng = random.Random(seed)
    train_good = [(str(p), 0, "good") for p in _images_in(root / "train" / "good")]

    sup_pool: list[tuple[str, int, str]] = []
    eval_set: list[tuple[str, int, str]] = []
    for defect_dir in sorted((root / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        defect = defect_dir.name
        label = 0 if defect == "good" else 1
        records = [(str(p), label, defect) for p in _images_in(defect_dir)]
        rng.shuffle(records)
        half = len(records) // 2
        sup_pool.extend(records[:half])
        eval_set.extend(records[half:])

    # supervised val: stratified carve from the pool (fraction per profile)
    val_frac = get_profile(category)["val_frac"]
    by_defect: dict[str, list] = {}
    for rec in sup_pool:
        by_defect.setdefault(rec[2], []).append(rec)
    sup_train, sup_val = [], []
    for defect, records in sorted(by_defect.items()):
        rng.shuffle(records)
        k = max(1, round(len(records) * val_frac))
        sup_val.extend(records[:k])
        sup_train.extend(records[k:])

    # AE: hold out 10% of good train images for threshold calibration
    goods = train_good[:]
    rng.shuffle(goods)
    k = max(1, round(len(goods) * 0.1))
    ae_val, ae_train = goods[:k], goods[k:]

    # supervised model also gets the official-train good images
    sup_train = sup_train + ae_train  # share the same good pool as the AE

    splits = {
        "category": category,
        "seed": seed,
        "sup_train": sup_train,
        "sup_val": sup_val,
        "ae_train": ae_train,
        "ae_val": ae_val,
        "eval": eval_set,
    }
    out = RESULTS_DIR / category / "splits.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({k: v for k, v in splits.items()}, indent=1))
    return splits


class ImageListDataset(Dataset):
    """Dataset over (path, label, defect_type) records."""

    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        path, label, _ = self.records[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def classifier_transforms(train: bool, img_size: int = IMG_SIZE_CLS,
                          rotation: int = 10, jitter: bool = True):
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        ops = [transforms.Resize((img_size, img_size)),
               transforms.RandomHorizontalFlip(),
               transforms.RandomVerticalFlip(),
               transforms.RandomRotation(rotation)]
        if jitter:
            ops.append(transforms.ColorJitter(brightness=0.1, contrast=0.1))
        ops += [transforms.ToTensor(), norm]
        return transforms.Compose(ops)
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])


def autoencoder_transforms(train: bool, img_size: int = IMG_SIZE_AE):
    ops = [transforms.Resize((img_size, img_size))]
    if train:
        ops += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    ops += [transforms.ToTensor()]  # no normalisation: AE reconstructs [0, 1]
    return transforms.Compose(ops)


def load_splits(category: str) -> dict:
    path = RESULTS_DIR / category / "splits.json"
    if path.exists():
        data = json.loads(path.read_text())
        for key in ("sup_train", "sup_val", "ae_train", "ae_val", "eval"):
            data[key] = [tuple(r) for r in data[key]]
        return data
    return make_splits(category)
