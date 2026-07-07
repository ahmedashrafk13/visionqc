from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "mvtec"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
IMG_SIZE_CLS = 224   # supervised classifier input
IMG_SIZE_AE = 256    # autoencoder input

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Per-category training profiles. Categories with tiny, fine-grained defects
# (thin bent wires, small thread scratches) need higher input resolution and
# gentler augmentation; grayscale textures gain nothing from colour jitter.
DEFAULT_PROFILE = {"img_size": IMG_SIZE_CLS, "rotation": 10, "jitter": True,
                   "epochs": 15, "val_frac": 0.2}
PROFILES = {
    # grid: defects are subtle and the defect pool is tiny; use a larger
    # validation carve so model selection is not decided by 7 images
    "grid": {"img_size": 384, "rotation": 5, "jitter": False, "epochs": 20,
             "val_frac": 0.35},
    "screw": {"img_size": 384, "rotation": 15, "jitter": False, "epochs": 20},
}


def get_profile(category: str) -> dict:
    return {**DEFAULT_PROFILE, **PROFILES.get(category, {})}

for _d in (CHECKPOINT_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
