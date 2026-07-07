"""VisionQC — industrial defect detection demo.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.config import CHECKPOINT_DIR, RESULTS_DIR
from src.data import autoencoder_transforms, classifier_transforms, load_splits
from src.gradcam import GradCAM
from src.models.autoencoder import anomaly_map, anomaly_score, load_autoencoder
from src.models.supervised import gradcam_target_layer, load_classifier
from src.visualize import heatmap_overlay, normalize_map

st.set_page_config(page_title="VisionQC — AI Defect Detection",
                   page_icon="🔍", layout="wide")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def available_categories() -> list[str]:
    cats = []
    for ckpt in sorted(CHECKPOINT_DIR.glob("*_autoencoder.pt")):
        cat = ckpt.name.replace("_autoencoder.pt", "")
        if list(CHECKPOINT_DIR.glob(f"{cat}_supervised_*.pt")):
            cats.append(cat)
    return cats


@st.cache_resource
def load_models(category: str):
    sup_path = sorted(CHECKPOINT_DIR.glob(f"{category}_supervised_*.pt"))[0]
    arch = sup_path.stem.replace(f"{category}_supervised_", "")
    sup_model, sup_ckpt = load_classifier(sup_path, DEVICE)
    ae_model, ae_ckpt = load_autoencoder(
        CHECKPOINT_DIR / f"{category}_autoencoder.pt", DEVICE)
    return sup_model, arch, sup_ckpt.get("img_size", 224), ae_model, ae_ckpt


@st.cache_data
def eval_samples(category: str) -> dict[str, list[str]]:
    """Eval-split images grouped by defect type (models never trained on these)."""
    groups: dict[str, list[str]] = {}
    try:
        for path, _, dtype in load_splits(category)["eval"]:
            if Path(path).exists():
                groups.setdefault(dtype, []).append(path)
    except FileNotFoundError:
        pass
    return groups


def inspect(image: Image.Image, sup_model, arch, sup_img_size, ae_model, ae_thr):
    cls_x = classifier_transforms(False, sup_img_size)(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(sup_model(cls_x), dim=1)[0]
    p_defect = float(probs[1])

    cam = GradCAM(sup_model, gradcam_target_layer(sup_model, arch))
    heat = cam(cls_x)

    ae_x = autoencoder_transforms(False)(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        recon = ae_model(ae_x)
        amap = anomaly_map(ae_x, recon)[0].cpu().numpy()
        score = float(anomaly_score(anomaly_map(ae_x, recon))[0])
    return p_defect, heat, amap, score, recon[0].cpu().permute(1, 2, 0).numpy()


def verdict_card(col, title, is_defect, detail):
    color = "#dc2626" if is_defect else "#16a34a"
    label = "DEFECT" if is_defect else "PASS"
    col.markdown(
        f"""<div style="border:2px solid {color}; border-radius:12px;
        padding:14px 18px; margin-bottom:8px;">
        <div style="font-size:0.85rem; color:#6b7280;">{title}</div>
        <div style="font-size:1.6rem; font-weight:700; color:{color};">{label}</div>
        <div style="font-size:0.9rem;">{detail}</div></div>""",
        unsafe_allow_html=True)


st.title("🔍 VisionQC — AI-Powered Industrial Defect Detection")
st.caption("Supervised transfer learning vs. unsupervised anomaly detection "
           "on MVTec AD — trained and evaluated with a leakage-free protocol.")

cats = available_categories()
if not cats:
    st.warning("No trained checkpoints found. Run the training pipeline first "
               "(see README).")
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    category = st.selectbox("Product category", cats)
    sup_model, arch, sup_img_size, ae_model, ae_ckpt = load_models(category)
    default_thr = float(ae_ckpt.get("threshold", 0.01))
    ae_thr = st.slider("Autoencoder anomaly threshold", 0.0,
                       max(default_thr * 3, 0.05), default_thr,
                       step=default_thr / 50 if default_thr else 0.001,
                       format="%.4f")
    st.caption("Calibrated automatically on good parts only "
               f"(default {default_thr:.4f}). Lower = stricter QC.")
    st.divider()
    st.markdown(f"**Device:** `{DEVICE}`  \n**Classifier:** `{arch}`  \n"
                "**Anomaly model:** conv autoencoder (SSIM+L2)")

tab_live, tab_compare, tab_how = st.tabs(
    ["🔍 Live Inspection", "📊 Supervised vs Unsupervised", "🧠 How It Works"])

with tab_live:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Choose a part to inspect")
        source = st.radio("Image source", ["Held-out test sample", "Upload"],
                          horizontal=True)
        image, truth = None, None
        if source == "Upload":
            up = st.file_uploader("Part photo", type=["png", "jpg", "jpeg", "bmp"])
            if up:
                image = Image.open(up).convert("RGB")
        else:
            groups = eval_samples(category)
            if groups:
                dtype = st.selectbox("Defect type (ground truth)",
                                     sorted(groups))
                idx = st.slider("Sample", 0, len(groups[dtype]) - 1, 0)
                image = Image.open(groups[dtype][idx]).convert("RGB")
                truth = dtype
            else:
                st.info("Eval split not found — upload an image instead.")
        if image:
            st.image(image, caption="Input part", use_container_width=True)
            if truth:
                badge = "🟢 good" if truth == "good" else f"🔴 {truth}"
                st.markdown(f"**Ground truth:** {badge}")

    with right:
        if image:
            p_defect, heat, amap, score, recon = inspect(
                image, sup_model, arch, sup_img_size, ae_model, ae_thr)
            c1, c2 = st.columns(2)
            verdict_card(c1, "Supervised classifier (ResNet transfer learning)",
                         p_defect >= 0.5, f"P(defect) = {p_defect:.1%}")
            verdict_card(c2, "Unsupervised autoencoder (trained on good only)",
                         score >= ae_thr,
                         f"anomaly score = {score:.4f} (threshold {ae_thr:.4f})")

            v1, v2, v3 = st.columns(3)
            v1.image(heatmap_overlay(image, heat),
                     caption="Grad-CAM — where the classifier looks",
                     use_container_width=True)
            v2.image(heatmap_overlay(image, normalize_map(amap)),
                     caption="Anomaly heatmap — reconstruction error",
                     use_container_width=True)
            v3.image(np.clip(recon, 0, 1),
                     caption="Autoencoder reconstruction ('what a good part "
                             "should look like')",
                     use_container_width=True)
        else:
            st.info("⬅️ Pick a held-out sample or upload a part photo.")

with tab_compare:
    metrics_path = RESULTS_DIR / category / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        st.subheader(f"Head-to-head on {m['eval_images']} held-out images "
                     f"({m['eval_good']} good / {m['eval_defective']} defective)")
        cols = st.columns(4)
        cols[0].metric("Supervised ROC-AUC", f"{m['supervised']['roc_auc']:.3f}")
        cols[1].metric("Autoencoder ROC-AUC", f"{m['autoencoder']['roc_auc']:.3f}")
        cols[2].metric("Supervised F1", f"{m['supervised']['f1']:.3f}")
        cols[3].metric("Autoencoder F1", f"{m['autoencoder']['f1']:.3f}")

        rows = []
        for key, label in [("roc_auc", "ROC-AUC"), ("avg_precision", "PR-AUC"),
                           ("f1", "F1"), ("precision", "Precision"),
                           ("recall", "Recall (defect catch rate)"),
                           ("accuracy", "Accuracy"),
                           ("ms_per_image", "Latency (ms/img)")]:
            rows.append({"Metric": label,
                         "Supervised": round(m["supervised"][key], 4),
                         "Autoencoder": round(m["autoencoder"][key], 4)})
        st.dataframe(rows, use_container_width=True, hide_index=True)

        fig_dir = RESULTS_DIR / category / "figures"
        for name, caption in [
            ("roc_comparison.png", "ROC curves on the shared eval set"),
            ("score_distributions.png", "Score separation: good vs defective"),
            ("qualitative_grid.png", "Explainability: Grad-CAM vs anomaly maps"),
            ("data_efficiency.png", "How many labelled defects until supervised "
                                    "beats the zero-label autoencoder?"),
        ]:
            f = fig_dir / name
            if f.exists():
                st.image(str(f), caption=caption)
    else:
        st.info("Run `python -m src.evaluate --category "
                f"{category}` to generate the comparison report.")

with tab_how:
    st.markdown("""
### The industrial problem
Manual visual inspection misses **20–30% of defects** and does not scale.
Automated optical inspection is a multi-billion-dollar industry problem —
and the hard part is that **real production lines have almost no defect
examples** to train on.

### Two paradigms, honestly compared
| | Supervised (transfer learning) | Unsupervised (autoencoder) |
|---|---|---|
| Training data | good **and** defective examples | **good parts only** |
| Backbone | ImageNet-pretrained ResNet, fine-tuned | conv autoencoder trained from scratch |
| Detects | defect types seen in training | **any** deviation from normal, incl. novel defects |
| Explainability | Grad-CAM | per-pixel reconstruction-error heatmap |
| Best when | defect catalogue is known & labelled | labels are scarce (most real factories) |

### Leakage-free evaluation protocol
MVTec AD only has defect images in its test set, so we split it **50/50,
stratified by defect type**: one half becomes the supervised model's training
pool, the other half is the **shared eval set no model ever saw**. The
autoencoder trains purely on good parts, and its decision threshold is
calibrated on held-out good images only — exactly what a real factory could do
**before its first defect ever occurs**.
""")
