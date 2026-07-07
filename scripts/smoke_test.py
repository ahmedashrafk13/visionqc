"""End-to-end smoke test of the inference path used by the demo app.

Loads both models for every trained category, runs one good and one defective
eval image through classifier + Grad-CAM + autoencoder + heatmap overlay, and
prints the verdicts.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import CHECKPOINT_DIR  # noqa: E402
from src.data import (autoencoder_transforms, classifier_transforms,  # noqa: E402
                      load_splits)
from src.gradcam import GradCAM  # noqa: E402
from src.models.autoencoder import (anomaly_map, anomaly_score,  # noqa: E402
                                    load_autoencoder)
from src.models.supervised import (gradcam_target_layer,  # noqa: E402
                                   load_classifier)
from src.visualize import heatmap_overlay, normalize_map  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

failures = 0
for ae_ckpt_path in sorted(CHECKPOINT_DIR.glob("*_autoencoder.pt")):
    category = ae_ckpt_path.name.replace("_autoencoder.pt", "")
    sup_paths = sorted(CHECKPOINT_DIR.glob(f"{category}_supervised_*.pt"))
    if not sup_paths:
        continue
    try:
        sup_model, sup_ckpt = load_classifier(sup_paths[0], device)
        arch = sup_paths[0].stem.replace(f"{category}_supervised_", "")
        ae_model, ae_ckpt = load_autoencoder(ae_ckpt_path, device)
        img_size = sup_ckpt.get("img_size", 224)

        splits = load_splits(category)
        good = next(r for r in splits["eval"] if r[1] == 0)
        bad = next(r for r in splits["eval"] if r[1] == 1)

        for path, label, dtype in (good, bad):
            img = Image.open(path).convert("RGB")
            x = classifier_transforms(False, img_size)(img).unsqueeze(0).to(device)
            with torch.no_grad():
                p_defect = torch.softmax(sup_model(x), 1)[0, 1].item()
            cam = GradCAM(sup_model, gradcam_target_layer(sup_model, arch))
            heat = cam(x)
            xa = autoencoder_transforms(False)(img).unsqueeze(0).to(device)
            with torch.no_grad():
                amap = anomaly_map(xa, ae_model(xa))
                score = anomaly_score(amap)[0].item()
            overlay = heatmap_overlay(img, normalize_map(amap[0].cpu().numpy()))
            assert overlay.shape[2] == 3 and heat.shape == (img_size, img_size)
            print(f"  {category}/{dtype}: P(defect)={p_defect:.3f}, "
                  f"anomaly={score:.4f} (thr {ae_ckpt['threshold']:.4f})")
        print(f"[ok] {category}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"[FAIL] {category}: {exc!r}")

sys.exit(1 if failures else 0)
