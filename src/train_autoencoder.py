"""Train the convolutional autoencoder on good parts only.

Usage:
    python -m src.train_autoencoder --category bottle --epochs 100
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import CHECKPOINT_DIR, IMG_SIZE_AE, RESULTS_DIR, SEED
from .data import ImageListDataset, autoencoder_transforms, load_splits
from .models.autoencoder import (ConvAutoencoder, anomaly_map, anomaly_score,
                                 reconstruction_loss)


@torch.no_grad()
def good_scores(model, loader, device) -> np.ndarray:
    model.eval()
    scores = []
    for x, _ in loader:
        x = x.to(device)
        amap = anomaly_map(x, model(x))
        scores.append(anomaly_score(amap).cpu().numpy())
    return np.concatenate(scores)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--category", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent-channels", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    splits = load_splits(args.category)
    train_ds = ImageListDataset(splits["ae_train"], autoencoder_transforms(True))
    val_ds = ImageListDataset(splits["ae_val"], autoencoder_transforms(False))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=True)
    print(f"train on {len(train_ds)} good images, calibrate on {len(val_ds)}")

    model = ConvAutoencoder(latent_channels=args.latent_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    history, best_loss = [], float("inf")
    ckpt_path = CHECKPOINT_DIR / f"{args.category}_autoencoder.pt"
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss, n_seen = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = reconstruction_loss(x, model(x))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
        scheduler.step()
        epoch_loss /= n_seen
        history.append({"epoch": epoch, "loss": epoch_loss})
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d}/{args.epochs}  loss {epoch_loss:.5f}")
        if epoch_loss < best_loss and epoch >= args.epochs // 2:
            best_loss = epoch_loss
            torch.save({"state_dict": model.state_dict(),
                        "latent_channels": args.latent_channels,
                        "img_size": IMG_SIZE_AE, "category": args.category,
                        "epoch": epoch}, ckpt_path)

    # calibrate threshold on held-out GOOD images (never sees a defect):
    # flag anything scoring above the 99.5th percentile of good parts
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    scores = good_scores(model, val_loader, device)
    threshold = float(np.percentile(scores, 95) if len(scores) >= 10
                      else scores.mean() + 3 * scores.std())
    ckpt["threshold"] = threshold
    ckpt["good_val_scores"] = scores.tolist()
    torch.save(ckpt, ckpt_path)

    out = RESULTS_DIR / args.category / "autoencoder_history.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "history": history, "best_loss": best_loss, "threshold": threshold,
        "train_seconds": round(time.time() - start, 1), "args": vars(args),
    }, indent=1))
    print(f"best loss {best_loss:.5f} | threshold {threshold:.5f} | {ckpt_path}")


if __name__ == "__main__":
    main()
