"""Convert HF-mirror parquet files (TheoM55/mvtec_all_objects_split) into the
standard MVTec AD folder layout:

    data/mvtec/<category>/train/good/*.png
    data/mvtec/<category>/test/<defect_type>/*.png
    data/mvtec/<category>/ground_truth/<defect_type>/*_mask.png

Usage:
    python scripts/convert_parquet.py bottle grid screw
"""
import argparse
import io
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARQUET_DIR = PROJECT_ROOT / "data" / "parquet"
OUT_DIR = PROJECT_ROOT / "data" / "mvtec"


def _to_pil(cell) -> Image.Image | None:
    if cell is None:
        return None
    if isinstance(cell, dict) and cell.get("bytes"):
        return Image.open(io.BytesIO(cell["bytes"]))
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell))
    return None


def convert_category(category: str) -> None:
    files = sorted(PARQUET_DIR.glob(f"{category}.*.parquet"))
    if not files:
        sys.exit(f"no parquet files for '{category}' in {PARQUET_DIR}")

    counters: dict[tuple[str, str], int] = defaultdict(int)
    n_images = 0
    for pq in files:
        df = pd.read_parquet(pq)
        for _, row in df.iterrows():
            split = str(row["split"])          # train / test
            defect = str(row["defect"])        # good / crack / ...
            img = _to_pil(row["image_path"])
            if img is None:
                continue
            idx = counters[(split, defect)]
            counters[(split, defect)] += 1

            img_dir = OUT_DIR / category / split / defect
            img_dir.mkdir(parents=True, exist_ok=True)
            img.convert("RGB").save(img_dir / f"{idx:03d}.png")
            n_images += 1

            mask = _to_pil(row.get("mask_path"))
            if mask is not None and defect != "good":
                mask_dir = OUT_DIR / category / "ground_truth" / defect
                mask_dir.mkdir(parents=True, exist_ok=True)
                mask.convert("L").save(mask_dir / f"{idx:03d}_mask.png")
    print(f"[done] {category}: {n_images} images -> {OUT_DIR / category}")
    for (split, defect), n in sorted(counters.items()):
        print(f"    {split}/{defect}: {n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("categories", nargs="+")
    args = parser.parse_args()
    for cat in args.categories:
        convert_category(cat)
