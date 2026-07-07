# 🔍 VisionQC — Industrial Defect Detection: Supervised vs Unsupervised

**Do you need labelled defects to automate visual quality control — or can you train on good parts alone?**

VisionQC answers that question with a rigorous, leakage-free head-to-head on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), the industry-standard anomaly detection benchmark: real photos of manufactured parts (bottles, screws, textile grids) with authentic production defects — cracks, contamination, scratches, bent wires.

Manual visual inspection misses 20–30% of defects and doesn't scale. Automated optical inspection is a multi-billion-dollar market — but the factories that need it most have a paradox: **a new production line has zero labelled defect images to train on.** This project quantifies exactly what that constraint costs, and what to do about it.

| | 🎓 Supervised | 🕵️ Unsupervised |
|---|---|---|
| Model | ImageNet-pretrained ResNet-18 / EfficientNet-B0, fine-tuned | Convolutional autoencoder (SSIM + L2), trained from scratch |
| Needs defect examples? | **Yes** | **No — good parts only** |
| Detects novel defect types? | Only what it saw in training | Any deviation from normal |
| Explainability | Grad-CAM | Per-pixel reconstruction-error heatmap |
| Factory fit | Mature line with a defect catalogue | Day-one deployment on a new line |

---

## 📊 Results

All numbers are measured on a **shared, held-out evaluation set that no model ever saw during training, validation, or tuning** (see [Evaluation protocol](#-leakage-free-evaluation-protocol)).

| Category | Eval set | Model | ROC-AUC | F1 | Recall | Precision | ms/img¹ |
|---|---|---|---|---|---|---|---|
| bottle | 42 imgs (10 good / 32 defective) | Supervised (ResNet-18) | **0.978** | 0.951 | 0.906 | 1.000 | 31 |
| | | Supervised (EfficientNet-B0) | **1.000** | 0.951 | 0.906 | 1.000 | 34 |
| | | Autoencoder (zero labels) | **0.878** | 0.769 | 0.625 | 1.000 | 33 |
| grid | 41 imgs (11 good / 30 defective) | Supervised (ResNet-18) | **0.879** | 0.500 | 0.333 | 1.000 | 36 |
| | | Autoencoder (zero labels) | **0.752** | 0.741 | 0.667 | 0.833 | 40 |
| screw | 82 imgs (21 good / 61 defective) | Supervised (ResNet-18) | **0.992** | 0.966 | 0.934 | 1.000 | 42 |
| | | Autoencoder (zero labels) | **0.780** | 0.206 | 0.115 | 1.000 | 41 |

¹ single-image inference latency on a 4 GB laptop GPU (GTX 1650 Max-Q).

### What the numbers mean

- **Bottle (easy object category):** supervised is near-perfect; the zero-label autoencoder still catches **62.5% of defects with zero false alarms** — a deployable day-one inspector.
- **Grid (subtle texture, only 22 defect labels available):** the autoencoder catches **2× more defects than supervised at their deployed thresholds** (67% vs 33% recall), even though supervised ranks better by AUC. With very few labels, unsupervised is genuinely competitive.
- **Screw (hardest: tiny scratches on a rotating part):** supervised reaches 0.992 AUC, while the plain autoencoder's factory-calibrated threshold catches only 11% of defects. **This is where labels earn their cost.**

### 📈 Data-efficiency study — how many labels do you actually need?

The bottle classifier retrained with a fraction of the available defect labels, scored each time on the same eval set:

| Defect labels used | 3 | 6 | 12 | 25 |
|---|---|---|---|---|
| Eval ROC-AUC | 0.991 | **1.000** | 0.997 | 1.000 |

![Data efficiency](results/bottle/figures/data_efficiency.png)

**Six labelled defect photos were enough for perfect detection.** Combined with the autoencoder's 0.878 zero-label floor, this defines a concrete deployment roadmap: ship the label-free autoencoder on day one, harvest the defects it flags, fine-tune a supervised model within the first handful of caught defects.

### 🔬 Explainability — where each model looks

Top row: input parts. Middle: Grad-CAM from the supervised classifier. Bottom: autoencoder reconstruction-error heatmap. Both localise real defects without any pixel-level supervision:

![Qualitative comparison](results/bottle/figures/qualitative_grid.png)

ROC curves and score-distribution plots for every category are in [`results/<category>/figures/`](results/), with raw metrics in `metrics.json` and full training histories alongside.

---

## 🧪 Leakage-free evaluation protocol

MVTec AD ships defect images **only in its test set**, so naïve supervised-vs-unsupervised comparisons silently leak test data. The protocol here:

1. The official test set is split **50/50, stratified by defect type** → a *supervised-training pool* and a **shared eval set**.
2. The supervised model trains on official-train good images + the pool, with a stratified validation carve-out used for model selection.
3. The autoencoder trains on **good images only**; its decision threshold is calibrated as the 95th percentile of reconstruction scores on **held-out good images** — exactly what a real factory can do *before its first defect ever occurs*.
4. Both models are scored once on the identical shared eval set.
5. Per-category input profiles (e.g. 384 px for screw's fine scratches, 224 px for grid) were selected **on validation data only** — the eval set was never used for tuning.

Splits are deterministic (seeded) and saved to `results/<category>/splits.json` for full reproducibility.

---

## 🏗️ Technical design

### Supervised classifier (`src/models/supervised.py`, `src/train_supervised.py`)
- ImageNet-pretrained **ResNet-18** or **EfficientNet-B0**, full fine-tune
- Class-weighted cross-entropy (good images outnumber defects ~10:1)
- AdamW + cosine annealing, mixed-precision (AMP) on GPU
- Per-category augmentation profiles (flips, rotation, colour jitter — jitter disabled for grayscale textures)
- Checkpoint selection by validation ROC-AUC

### Unsupervised autoencoder (`src/models/autoencoder.py`, `src/train_autoencoder.py`)
- 5-stage strided conv encoder → **8×8×128 bottleneck** → mirrored transposed-conv decoder, 256×256 input
- Loss: **0.5 · MSE + 0.5 · (1 − SSIM)** — SSIM forces structural fidelity, so defects can't hide in blurry reconstructions
- Anomaly map: per-pixel L2 + DSSIM, Gaussian-smoothed
- Image score: **mean of the hottest 1% of pixels** (robust to defect size)
- Threshold: 95th percentile of good-only validation scores

### Explainability (`src/gradcam.py`, `src/visualize.py`)
- Grad-CAM on the final conv block of either backbone
- JET-colormap overlays shared between the evaluation reports and the demo app

### Evaluation (`src/evaluate.py`, `src/data_efficiency.py`)
- ROC-AUC, PR-AUC, F1/precision/recall/accuracy, confusion matrices, per-image latency
- Auto-generated figures: ROC overlays, score distributions, qualitative grids
- Data-efficiency sweep with stratified defect subsampling

---

## 🖥️ Live demo

```bash
streamlit run app.py
```

Three tabs:
- **Live Inspection** — pick any held-out sample (grouped by defect type) or upload your own photo; both models render a verdict side by side with Grad-CAM, the anomaly heatmap, and the autoencoder's *"what a good part should look like"* reconstruction
- **Supervised vs Unsupervised** — the full metrics dashboard and figures
- **How It Works** — the protocol explained

---

## 🚀 Reproduce everything

```powershell
# 1. environment (Python 3.12)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # or CPU wheels
pip install -r requirements.txt

# 2. data — MVTec AD via Hugging Face mirror (official mydrive links are dead)
python scripts/download_hf.py bottle grid screw
python scripts/convert_parquet.py bottle grid screw

# 3. full pipeline: train both models, evaluate, build all figures + this README's results table
.\run_pipeline.ps1

# ...or run any single stage
python -m src.train_supervised  --category bottle --arch resnet18
python -m src.train_autoencoder --category bottle --epochs 100
python -m src.evaluate          --category bottle --arch resnet18
python -m src.data_efficiency   --category bottle
```

Trains in minutes per category on a 4 GB laptop GPU (mixed precision); CPU works too, just slower. Model weights are not committed — the pipeline regenerates them deterministically (seeded splits and training).

`scripts/smoke_test.py` verifies the full inference path (both models + Grad-CAM + heatmaps) for every trained category.

## 🗂️ Project layout

```
visionqc/
├── app.py                        # Streamlit demo
├── run_pipeline.ps1              # end-to-end: train + evaluate + report, all categories
├── requirements.txt
├── scripts/
│   ├── download_hf.py            # fetch MVTec AD categories (HF mirror)
│   ├── convert_parquet.py        # parquet → standard MVTec folder layout
│   ├── recalibrate_threshold.py  # re-derive AE threshold from stored good-val scores
│   └── smoke_test.py             # end-to-end inference sanity check
├── src/
│   ├── config.py                 # paths, seeds, per-category training profiles
│   ├── data.py                   # leakage-free split protocol, datasets, transforms
│   ├── models/
│   │   ├── supervised.py         # ResNet / EfficientNet builders + Grad-CAM targets
│   │   └── autoencoder.py        # conv AE, SSIM, anomaly maps & scores
│   ├── gradcam.py                # Grad-CAM implementation
│   ├── train_supervised.py       # fine-tuning (class weights, AMP, cosine LR)
│   ├── train_autoencoder.py      # good-only training + threshold calibration
│   ├── evaluate.py               # head-to-head metrics + all figures
│   ├── data_efficiency.py        # labels-vs-AUC study
│   ├── report.py                 # injects results table into this README
│   └── visualize.py              # heatmap overlays
└── results/<category>/           # metrics.json, splits.json, histories, figures/
```

## ⚠️ Known limitations & future work

- The plain autoencoder is a deliberate baseline for the *paradigm* comparison; modern memory-bank methods (PatchCore, PaDiM) would raise the unsupervised numbers and drop into the same protocol unchanged.
- Grid's supervised classifier ranks well (0.879 AUC) but its default 0.5 operating threshold is conservative — threshold tuning on validation data would trade precision for recall.
- Eval sets are small (41–82 images) because MVTec AD's test sets are small and half is reserved for supervised training; confidence intervals are accordingly wide.
- Natural extensions: ONNX/TensorRT export for edge deployment, all 15 MVTec categories, pixel-level localisation scoring (PRO metric) against the ground-truth masks the dataset provides.

## 📜 Dataset license & citation

MVTec AD is released under **CC BY-NC-SA 4.0** (non-commercial research use).

> Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
