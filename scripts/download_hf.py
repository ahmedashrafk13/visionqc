"""Download MVTec AD categories from the Hugging Face mirror
(TheoM55/mvtec_all_objects_split) as parquet files.

Usage:
    python scripts/download_hf.py bottle grid screw
"""
import argparse
from pathlib import Path

import requests
from tqdm import tqdm

REPO = "TheoM55/mvtec_all_objects_split"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/data"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "parquet"

CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
              "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
              "transistor", "wood", "zipper"]
# carpet's train split is sharded in two files on the mirror
SHARDS = {("carpet", "train"): 2}


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1 << 20:
        print(f"[skip] {dest.name}")
        return
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                     desc=dest.name) as bar:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            bar.update(len(chunk))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("categories", nargs="+", choices=CATEGORIES)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cat in args.categories:
        for split in ("train", "test"):
            n = SHARDS.get((cat, split), 1)
            for i in range(n):
                name = f"{cat}.{split}-{i:05d}-of-{n:05d}.parquet"
                fetch(f"{BASE}/{name}", OUT_DIR / name)
    print("done. next: python scripts/convert_parquet.py", *args.categories)


if __name__ == "__main__":
    main()
