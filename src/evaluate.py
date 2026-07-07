"""Evaluate supervised classifier vs autoencoder on the shared eval split.

Produces results/<category>/metrics.json, comparison figures, and a
qualitative grid of Grad-CAM vs anomaly heatmaps.

Usage:
    python -m src.evaluate --category bottle --arch resnet18
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from .config import CHECKPOINT_DIR, IMAGENET_MEAN, IMAGENET_STD, RESULTS_DIR
from .data import (ImageListDataset, autoencoder_transforms,
                   classifier_transforms, load_splits)
from .gradcam import GradCAM
from .models.autoencoder import anomaly_map, anomaly_score, load_autoencoder
from .models.supervised import gradcam_target_layer, load_classifier
from .visualize import heatmap_overlay, normalize_map


def binary_metrics(labels, scores, threshold) -> dict:
    preds = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "avg_precision": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "threshold": float(threshold),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


@torch.no_grad()
def score_supervised(model, records, device, batch_size=32, img_size=224):
    ds = ImageListDataset(records, classifier_transforms(False, img_size))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size)
    probs, labels = [], []
    t0 = time.perf_counter()
    for x, y in loader:
        logits = model(x.to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        labels.append(np.asarray(y))
    dt = (time.perf_counter() - t0) / len(ds) * 1000
    return np.concatenate(probs), np.concatenate(labels), dt


@torch.no_grad()
def score_autoencoder(model, records, device, batch_size=16):
    ds = ImageListDataset(records, autoencoder_transforms(False))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size)
    scores, labels = [], []
    t0 = time.perf_counter()
    for x, y in loader:
        x = x.to(device)
        scores.append(anomaly_score(anomaly_map(x, model(x))).cpu().numpy())
        labels.append(np.asarray(y))
    dt = (time.perf_counter() - t0) / len(ds) * 1000
    return np.concatenate(scores), np.concatenate(labels), dt


def plot_roc(labels, sup_scores, ae_scores, sup_auc, ae_auc, out):
    plt.figure(figsize=(6, 5))
    for scores, auc, name, color in [
        (sup_scores, sup_auc, "Supervised (transfer learning)", "#2563eb"),
        (ae_scores, ae_auc, "Autoencoder (unsupervised)", "#ea580c"),
    ]:
        fpr, tpr, _ = roc_curve(labels, scores)
        plt.plot(fpr, tpr, label=f"{name}  AUC={auc:.3f}", color=color, lw=2)
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC — shared eval set")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_distributions(labels, sup_scores, ae_scores, ae_thr, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, scores, name, thr in [
        (axes[0], sup_scores, "Supervised P(defect)", 0.5),
        (axes[1], ae_scores, "Autoencoder anomaly score", ae_thr),
    ]:
        good = scores[labels == 0]
        bad = scores[labels == 1]
        ax.hist(good, bins=25, alpha=0.65, label="good", color="#16a34a")
        ax.hist(bad, bins=25, alpha=0.65, label="defective", color="#dc2626")
        ax.axvline(thr, color="k", ls="--", lw=1.2, label=f"threshold={thr:.3g}")
        ax.set_title(name)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def qualitative_grid(category, records, sup_model, sup_arch, ae_model,
                     device, out, n_defect=4, n_good=2, img_size=224):
    # one example per defect type first, then fill up to n_defect
    seen_types: list[str] = []
    defect = []
    for r in sorted((r for r in records if r[1] == 1), key=lambda r: r[2]):
        if r[2] not in seen_types:
            defect.append(r)
            seen_types.append(r[2])
    defect += [r for r in records if r[1] == 1 and r not in defect]
    defect = defect[:n_defect]
    good = [r for r in records if r[1] == 0][:n_good]
    chosen = defect + good
    cam = GradCAM(sup_model, gradcam_target_layer(sup_model, sup_arch))
    cls_tf = classifier_transforms(False, img_size)
    ae_tf = autoencoder_transforms(False)

    fig, axes = plt.subplots(3, len(chosen), figsize=(2.4 * len(chosen), 7.6))
    for col, (path, label, dtype) in enumerate(chosen):
        img = Image.open(path).convert("RGB")
        axes[0, col].imshow(img)
        axes[0, col].set_title(dtype, fontsize=9)

        x = cls_tf(img).unsqueeze(0).to(device)
        heat = cam(x)
        axes[1, col].imshow(heatmap_overlay(img, heat))

        xa = ae_tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            amap = anomaly_map(xa, ae_model(xa))[0].cpu().numpy()
        axes[2, col].imshow(heatmap_overlay(img, normalize_map(amap)))

    for ax in axes.ravel():
        ax.axis("off")
    for row, name in enumerate(["input", "Grad-CAM (supervised)",
                                "anomaly map (autoencoder)"]):
        axes[row, 0].set_ylabel(name)
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
    fig.suptitle(f"{category}: where each model looks", fontsize=12)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--category", required=True)
    p.add_argument("--arch", default="resnet18")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = load_splits(args.category)
    eval_records = splits["eval"]
    n_good = sum(1 for r in eval_records if r[1] == 0)
    print(f"eval set: {len(eval_records)} images "
          f"({n_good} good / {len(eval_records) - n_good} defective)")

    sup_model, sup_ckpt = load_classifier(
        CHECKPOINT_DIR / f"{args.category}_supervised_{args.arch}.pt", device)
    ae_model, ae_ckpt = load_autoencoder(
        CHECKPOINT_DIR / f"{args.category}_autoencoder.pt", device)

    sup_img_size = sup_ckpt.get("img_size", 224)
    sup_scores, labels, sup_ms = score_supervised(sup_model, eval_records,
                                                  device, img_size=sup_img_size)
    ae_scores, _, ae_ms = score_autoencoder(ae_model, eval_records, device)

    sup = binary_metrics(labels, sup_scores, 0.5)
    ae = binary_metrics(labels, ae_scores, ae_ckpt["threshold"])
    sup["ms_per_image"] = round(sup_ms, 2)
    ae["ms_per_image"] = round(ae_ms, 2)

    out_dir = RESULTS_DIR / args.category
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_roc(labels, sup_scores, ae_scores, sup["roc_auc"], ae["roc_auc"],
             fig_dir / "roc_comparison.png")
    plot_distributions(labels, sup_scores, ae_scores, ae["threshold"],
                       fig_dir / "score_distributions.png")
    qualitative_grid(args.category, eval_records, sup_model, args.arch,
                     ae_model, device, fig_dir / "qualitative_grid.png",
                     img_size=sup_img_size)

    metrics = {
        "category": args.category,
        "eval_images": len(eval_records),
        "eval_good": n_good,
        "eval_defective": len(eval_records) - n_good,
        "supervised": sup,
        "autoencoder": ae,
        "supervised_arch": args.arch,
    }
    # non-default archs get their own file so they don't clobber the primary
    suffix = "" if args.arch == "resnet18" else f"_{args.arch}"
    (out_dir / f"metrics{suffix}.json").write_text(json.dumps(metrics, indent=1))

    rows = ["metric | supervised | autoencoder", "---|---|---"]
    for key in ("roc_auc", "avg_precision", "f1", "precision", "recall",
                "accuracy", "ms_per_image"):
        rows.append(f"{key} | {sup[key]:.4g} | {ae[key]:.4g}")
    (out_dir / f"comparison{suffix}.md").write_text(
        f"# {args.category} — supervised vs unsupervised\n\n" + "\n".join(rows) + "\n")

    print(json.dumps(metrics, indent=1))
    print(f"figures -> {fig_dir}")


if __name__ == "__main__":
    main()
