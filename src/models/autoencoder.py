"""Convolutional autoencoder for unsupervised anomaly detection.

Trained to reconstruct good parts only. Defects reconstruct poorly, so the
per-pixel reconstruction error (L2 + SSIM) becomes an anomaly heatmap, and the
image-level anomaly score is the mean of the hottest 1% of pixels.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _enc_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2, inplace=True),
    )


def _dec_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class ConvAutoencoder(nn.Module):
    """256x256x3 -> 8x8 bottleneck -> 256x256x3."""

    def __init__(self, latent_channels: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            _enc_block(3, 32),      # 128
            _enc_block(32, 64),     # 64
            _enc_block(64, 128),    # 32
            _enc_block(128, 256),   # 16
            _enc_block(256, 512),   # 8
            nn.Conv2d(512, latent_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 512, 1),
            _dec_block(512, 256),   # 16
            _dec_block(256, 128),   # 32
            _dec_block(128, 64),    # 64
            _dec_block(64, 32),     # 128
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),  # 256
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def _gaussian_window(size: int, sigma: float, device, channels: int) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).outer(g / g.sum())
    return g.expand(channels, 1, size, size).contiguous()


def ssim_map(x: torch.Tensor, y: torch.Tensor, window_size: int = 11,
             sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel SSIM in [0(dissimilar), 1(identical)], shape (B, C, H, W)."""
    c = x.shape[1]
    w = _gaussian_window(window_size, sigma, x.device, c)
    pad = window_size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    sig_x = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x ** 2
    sig_y = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y ** 2
    sig_xy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sig_x + sig_y + c2)
    return num / den


def reconstruction_loss(x: torch.Tensor, x_hat: torch.Tensor,
                        ssim_weight: float = 0.5) -> torch.Tensor:
    l2 = F.mse_loss(x_hat, x)
    ssim = ssim_map(x, x_hat).mean()
    return (1 - ssim_weight) * l2 + ssim_weight * (1 - ssim)


@torch.no_grad()
def anomaly_map(x: torch.Tensor, x_hat: torch.Tensor,
                blur_kernel: int = 9) -> torch.Tensor:
    """Per-pixel anomaly heatmap, shape (B, H, W)."""
    l2 = ((x - x_hat) ** 2).mean(dim=1, keepdim=True)
    dssim = (1 - ssim_map(x, x_hat)).mean(dim=1, keepdim=True) / 2
    amap = 0.5 * l2 + 0.5 * dssim
    # smooth to suppress single-pixel noise
    c = 1
    w = _gaussian_window(blur_kernel, blur_kernel / 4, x.device, c)
    amap = F.conv2d(amap, w, padding=blur_kernel // 2, groups=c)
    return amap.squeeze(1)


@torch.no_grad()
def anomaly_score(amap: torch.Tensor, top_frac: float = 0.01) -> torch.Tensor:
    """Image-level score: mean of the top `top_frac` hottest pixels, (B,)."""
    b = amap.shape[0]
    flat = amap.reshape(b, -1)
    k = max(1, math.ceil(flat.shape[1] * top_frac))
    return flat.topk(k, dim=1).values.mean(dim=1)


def load_autoencoder(ckpt_path, device="cpu") -> tuple[ConvAutoencoder, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = ConvAutoencoder(latent_channels=ckpt.get("latent_channels", 128))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
