"""Data-efficiency study: how many labelled defects does the supervised model
need to beat the zero-label autoencoder?

Retrains the classifier with a fraction of the available defect labels
(good images stay constant), scores each run on the shared eval set, and plots
ROC-AUC vs number of defect labels against the autoencoder baseline.

Usage:
    python -m src.data_efficiency --category bottle --arch resnet18
"""
import argparse
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import RESULTS_DIR, SEED, get_profile
from .data import ImageListDataset, classifier_transforms, load_splits
from .evaluate import score_supervised
from .models.supervised import build_classifier
from .train_supervised import evaluate as val_evaluate


def subsample_defects(records, fraction, rng):
    """Keep all good images, subsample defect images stratified by type."""
    good = [r for r in records if r[1] == 0]
    by_type: dict[str, list] = {}
    for r in records:
        if r[1] == 1:
            by_type.setdefault(r[2], []).append(r)
    kept = []
    for dtype, recs in sorted(by_type.items()):
        recs = recs[:]
        rng.shuffle(recs)
        kept.extend(recs[:max(1, round(len(recs) * fraction))])
    return good + kept, len(kept)


def train_once(train_records, val_records, arch, epochs, device, profile,
               batch_size=32):
    torch.manual_seed(SEED)
    train_tf = classifier_transforms(True, profile["img_size"],
                                     profile["rotation"], profile["jitter"])
    val_tf = classifier_transforms(False, profile["img_size"])
    train_loader = DataLoader(ImageListDataset(train_records, train_tf),
                              batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(ImageListDataset(val_records, val_tf),
                            batch_size=batch_size, num_workers=2,
                            pin_memory=True)
    n_good = sum(1 for r in train_records if r[1] == 0)
    n_bad = len(train_records) - n_good
    weights = torch.tensor([len(train_records) / (2 * n_good),
                            len(train_records) / (2 * n_bad)],
                           dtype=torch.float32, device=device)
    model = build_classifier(arch).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        auc, _, _ = val_evaluate(model, val_loader, device)
        if auc >= best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--category", required=True)
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--fractions", type=float, nargs="+",
                   default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = load_splits(args.category)
    profile = get_profile(args.category)
    rng = random.Random(SEED)

    points = []
    for frac in args.fractions:
        train_records, n_defects = subsample_defects(splits["sup_train"], frac, rng)
        model = train_once(train_records, splits["sup_val"], args.arch,
                           args.epochs, device, profile)
        scores, labels, _ = score_supervised(model, splits["eval"], device,
                                             img_size=profile["img_size"])
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels, scores))
        points.append({"fraction": frac, "n_defect_labels": n_defects,
                       "eval_auc": auc})
        print(f"fraction {frac:.0%}: {n_defects} defect labels -> "
              f"eval AUC {auc:.4f}")

    out_dir = RESULTS_DIR / args.category
    metrics_path = out_dir / "metrics.json"
    ae_auc = None
    if metrics_path.exists():
        ae_auc = json.loads(metrics_path.read_text())["autoencoder"]["roc_auc"]

    (out_dir / "data_efficiency.json").write_text(json.dumps(
        {"points": points, "autoencoder_auc": ae_auc, "arch": args.arch},
        indent=1))

    plt.figure(figsize=(6.5, 4.5))
    xs = [pt["n_defect_labels"] for pt in points]
    ys = [pt["eval_auc"] for pt in points]
    plt.plot(xs, ys, "o-", color="#2563eb", lw=2,
             label=f"Supervised ({args.arch})")
    if ae_auc is not None:
        plt.axhline(ae_auc, color="#ea580c", ls="--", lw=2,
                    label=f"Autoencoder, zero labels (AUC={ae_auc:.3f})")
    plt.xlabel("Number of labelled defect images used for training")
    plt.ylabel("ROC-AUC on shared eval set")
    plt.title(f"{args.category}: value of each labelled defect")
    plt.ylim(0.5, 1.02)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "data_efficiency.png", dpi=150)
    print(f"saved -> {fig_dir / 'data_efficiency.png'}")


if __name__ == "__main__":
    main()
