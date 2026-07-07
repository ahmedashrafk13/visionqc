"""Fine-tune an ImageNet-pretrained classifier for defect detection.

Usage:
    python -m src.train_supervised --category bottle --arch resnet18 --epochs 15
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .config import CHECKPOINT_DIR, RESULTS_DIR, SEED, get_profile
from .data import ImageListDataset, classifier_transforms, load_splits
from .models.supervised import build_classifier


def evaluate(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(np.asarray(y))
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    return auc, probs, labels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--category", required=True)
    p.add_argument("--arch", default="resnet18",
                   choices=["resnet18", "resnet50", "efficientnet_b0"])
    p.add_argument("--epochs", type=int, default=None,
                   help="default: category profile")
    p.add_argument("--img-size", type=int, default=None,
                   help="override the category profile input size")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    profile = get_profile(args.category)
    if args.epochs is None:
        args.epochs = profile["epochs"]
    img_size = args.img_size or profile["img_size"]
    print(f"profile: img_size={img_size}, rotation={profile['rotation']}, "
          f"jitter={profile['jitter']}, epochs={args.epochs}")

    splits = load_splits(args.category)
    train_ds = ImageListDataset(
        splits["sup_train"],
        classifier_transforms(True, img_size, profile["rotation"],
                              profile["jitter"]))
    val_ds = ImageListDataset(splits["sup_val"],
                              classifier_transforms(False, img_size))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=True)

    n_good = sum(1 for r in splits["sup_train"] if r[1] == 0)
    n_bad = len(splits["sup_train"]) - n_good
    print(f"train: {n_good} good / {n_bad} defective, val: {len(val_ds)}")
    class_weights = torch.tensor(
        [len(train_ds) / (2 * n_good), len(train_ds) / (2 * n_bad)],
        dtype=torch.float32, device=device)

    model = build_classifier(args.arch).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best_auc, history = 0.0, []
    ckpt_path = CHECKPOINT_DIR / f"{args.category}_supervised_{args.arch}.pt"
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
        scheduler.step()

        val_auc, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "loss": epoch_loss / n_seen,
                        "val_auc": val_auc})
        marker = ""
        if val_auc >= best_auc:
            best_auc = val_auc
            torch.save({"state_dict": model.state_dict(), "arch": args.arch,
                        "img_size": img_size, "category": args.category,
                        "val_auc": val_auc, "epoch": epoch}, ckpt_path)
            marker = "  <- saved"
        print(f"epoch {epoch:2d}/{args.epochs}  loss {epoch_loss / n_seen:.4f}"
              f"  val AUC {val_auc:.4f}{marker}")

    out = RESULTS_DIR / args.category / f"supervised_{args.arch}_history.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "history": history, "best_val_auc": best_auc,
        "train_seconds": round(time.time() - start, 1),
        "args": vars(args),
    }, indent=1))
    print(f"best val AUC {best_auc:.4f} | checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
