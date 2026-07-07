"""Shared visualisation helpers (used by evaluate.py and the Streamlit app)."""
import cv2
import numpy as np
from PIL import Image


def heatmap_overlay(image: Image.Image, heatmap: np.ndarray,
                    alpha: float = 0.45) -> np.ndarray:
    """Overlay a [0,1] heatmap on a PIL image. Returns RGB uint8 array."""
    img = np.asarray(image.convert("RGB"))
    hm = cv2.resize(heatmap.astype(np.float32), (img.shape[1], img.shape[0]))
    hm = np.clip(hm, 0, 1)
    colored = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return (alpha * colored + (1 - alpha) * img).astype(np.uint8)


def normalize_map(amap: np.ndarray, lo: float | None = None,
                  hi: float | None = None) -> np.ndarray:
    """Scale an anomaly map to [0,1] for display."""
    lo = amap.min() if lo is None else lo
    hi = amap.max() if hi is None else hi
    if hi - lo < 1e-12:
        return np.zeros_like(amap)
    return np.clip((amap - lo) / (hi - lo), 0, 1)
