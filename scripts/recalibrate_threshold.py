"""Recompute an autoencoder's anomaly threshold from the good-validation
scores stored in its checkpoint (no retraining needed).

Usage:
    python scripts/recalibrate_threshold.py bottle --percentile 95
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CHECKPOINT_DIR  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("category")
    p.add_argument("--percentile", type=float, default=95)
    args = p.parse_args()

    ckpt_path = CHECKPOINT_DIR / f"{args.category}_autoencoder.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    scores = np.asarray(ckpt["good_val_scores"])
    old = ckpt.get("threshold")
    ckpt["threshold"] = float(np.percentile(scores, args.percentile))
    torch.save(ckpt, ckpt_path)
    print(f"{args.category}: threshold {old:.5f} -> {ckpt['threshold']:.5f} "
          f"(p{args.percentile:g} of {len(scores)} good-val scores)")


if __name__ == "__main__":
    main()
