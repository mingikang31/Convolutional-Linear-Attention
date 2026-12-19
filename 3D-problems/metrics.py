"""Metrics for the 3D tasks.

Segmentation (per case, then averaged over cases):
    Dice per foreground class = 2|P∩G| / (|P| + |G|); a class absent from both prediction and label is skipped
    (NaN, left out of the mean), a class absent from the label but predicted scores 0.
    IoU per foreground class, the same way.

Video prediction (Moving MNIST conventions of SimVP / OpenSTL, frames in [0, 1]):
    MSE / MAE per frame: squared / absolute error summed over the pixels of a frame, averaged over frames and
    sequences (so a 64x64 frame's MSE is in "pixels", e.g. ~20-60 for good models).
    SSIM: 11x11 Gaussian window (sigma 1.5), per frame, averaged.
    PSNR: per frame from the mean squared error, averaged.
    Per-step MSE (one value per predicted frame) shows how error grows with the horizon.
"""

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------- segmentation
def dice_iou_per_class(pred, label, num_classes):
    """pred, label: integer tensors of the same shape (one case). Returns two lists (classes 1..num_classes-1)."""
    dice, iou = [], []
    for c in range(1, num_classes):
        p, g = pred == c, label == c
        inter = (p & g).sum().item()
        ps, gs = p.sum().item(), g.sum().item()
        if ps + gs == 0:
            dice.append(float("nan"))
            iou.append(float("nan"))
            continue
        dice.append(2 * inter / (ps + gs))
        iou.append(inter / (ps + gs - inter))
    return dice, iou


def summarize_cases(per_case, class_names):
    """per_case: list of {"dice": [...], "iou": [...]} -> means per class and overall (NaN-aware)."""
    dice = np.array([c["dice"] for c in per_case], dtype=np.float64)
    iou = np.array([c["iou"] for c in per_case], dtype=np.float64)
    with np.errstate(all="ignore"):
        dice_c, iou_c = np.nanmean(dice, axis=0), np.nanmean(iou, axis=0)
    out = {"dice": float(np.nanmean(dice_c)), "iou": float(np.nanmean(iou_c)), "num_cases": len(per_case)}
    for name, d, i in zip(class_names[1:], dice_c, iou_c):
        out[f"dice_{name}"] = float(d)
        out[f"iou_{name}"] = float(i)
    return out


# --------------------------------------------------------------------------------------------- video
def _gaussian_window(size=11, sigma=1.5, device=None):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_frames(pred, target, data_range=1.0):
    """pred, target: (N, C, H, W) in [0, data_range] -> (N,) SSIM per frame (channels averaged)."""
    c = pred.shape[1]
    w = _gaussian_window(device=pred.device).expand(c, 1, 11, 11)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def filt(x):
        return F.conv2d(x, w, groups=c)

    mu_p, mu_t = filt(pred), filt(target)
    s_pp = filt(pred * pred) - mu_p ** 2
    s_tt = filt(target * target) - mu_t ** 2
    s_pt = filt(pred * target) - mu_p * mu_t
    ssim = ((2 * mu_p * mu_t + c1) * (2 * s_pt + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (s_pp + s_tt + c2))
    return ssim.flatten(1).mean(1)


class VideoMetrics:
    """Accumulates metrics over batches of predicted frames, (B, T, C, H, W) in [0, 1]."""

    def __init__(self):
        self.n = 0                  # sequences
        self.sums = {"mse": 0.0, "mae": 0.0, "ssim": 0.0, "psnr": 0.0}
        self.step_mse = None

    @torch.no_grad()
    def update(self, pred, target):
        pred = pred.float().clamp(0, 1)
        target = target.float()
        b, t = pred.shape[:2]
        err = pred - target
        mse_frame = err.pow(2).flatten(2).sum(-1)                   # (B, T): summed over pixels
        mae_frame = err.abs().flatten(2).sum(-1)
        mean_sq = err.pow(2).flatten(2).mean(-1).clamp_min(1e-10)
        psnr = 10 * torch.log10(1.0 / mean_sq)
        ssim = ssim_frames(pred.flatten(0, 1), target.flatten(0, 1)).view(b, t)
        self.sums["mse"] += mse_frame.mean(1).sum().item()
        self.sums["mae"] += mae_frame.mean(1).sum().item()
        self.sums["psnr"] += psnr.mean(1).sum().item()
        self.sums["ssim"] += ssim.mean(1).sum().item()
        step = mse_frame.sum(0).double().cpu()
        self.step_mse = step if self.step_mse is None else self.step_mse + step
        self.n += b

    def compute(self):
        out = {k: v / max(self.n, 1) for k, v in self.sums.items()}
        out["num_sequences"] = self.n
        if self.step_mse is not None:
            out["mse_per_step"] = [round(float(v) / self.n, 4) for v in self.step_mse]
        return out

