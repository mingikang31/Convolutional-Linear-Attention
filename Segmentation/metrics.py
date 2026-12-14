"""Confusion-matrix segmentation metrics and the evaluation loop shared by train.py and evaluate.py."""

import math
import time

import torch
import torch.nn.functional as F

from datasets import IGNORE_INDEX


class ConfusionMatrix:
    def __init__(self, num_classes, ignore_index=IGNORE_INDEX):
        self.n, self.ignore_index = num_classes, ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, pred, target):
        """pred, target: integer tensors of the same shape; rows of the matrix are the ground truth."""
        keep = target != self.ignore_index
        idx = target[keep].long() * self.n + pred[keep].long()
        self.mat += torch.bincount(idx.cpu(), minlength=self.n ** 2).view(self.n, self.n)

    def compute(self, class_names=None):
        h = self.mat.double()
        tp, gt, pred = h.diag(), h.sum(1), h.sum(0)
        iou = tp / (gt + pred - tp)             # NaN for a class absent from both prediction and ground truth
        dice = 2 * tp / (gt + pred)
        names = class_names or [str(i) for i in range(self.n)]
        result = {
            "miou": _nanmean(iou),
            "pixel_acc": (tp.sum() / h.sum()).item(),
            "mean_acc": _nanmean(tp / gt),
            "mdice": _nanmean(dice),
            "iou_per_class": {name: _float(v) for name, v in zip(names, iou)},
        }
        if self.n == 2:  # foreground/background datasets: the foreground class is what matters
            result["fg_iou"], result["fg_dice"] = _float(iou[1]), _float(dice[1])
        return result


def _nanmean(x):
    x = x[~torch.isnan(x)]
    return x.mean().item() if len(x) else math.nan


def _float(v):
    return None if torch.isnan(v) else v.item()


@torch.no_grad()
def evaluate(model, loader, num_classes, device, amp_dtype=None, class_names=None):
    """Logits are resized to each mask's resolution before the argmax. Also reports ms per image."""
    model.eval()
    cm = ConfusionMatrix(num_classes)
    n_images, seconds = 0, 0.0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        _sync(device)
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(images)
        _sync(device)
        seconds += time.perf_counter() - start
        n_images += images.shape[0]
        logits = F.interpolate(logits.float(), size=masks.shape[-2:], mode="bilinear", align_corners=False)
        cm.update(logits.argmax(1).cpu(), masks)
    result = cm.compute(class_names)
    result["ms_per_image"] = 1000 * seconds / max(n_images, 1)
    return result


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
