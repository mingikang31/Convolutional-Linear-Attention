"""
Train a segmentation model with interchangeable attention, single GPU.

    python train.py --dataset cub --data-root ~/seg_data --download --model unet --attention cla
    python train.py --dataset pets --data-root ~/seg_data --model segformer-b1 --attention mha

Each run gets a numbered folder, <results-dir>/<NNN>-<dataset>-<model>-<attention>/, holding:
    log.txt        training log
    args.json      the command-line arguments
    history.json   validation metrics at every evaluation
    best.pt        weights with the best validation mIoU (val = --val-fraction of the training split);
                   not written with --no-save-best
    last.pt        final weights, written once at the end
Checkpoints store the args, so evaluate.py rebuilds the model from them. Test-split numbers come from
evaluate.py, never from this script, so the test set plays no part in choosing the checkpoint.

Optimization: AdamW, linear warmup then polynomial decay (power 0.9) per step, cross-entropy that ignores
label 255, optional Dice loss. Pretrained backbones train at --lr x --backbone-lr-mult.
"""

import argparse
import json
import logging
import math
import os
import random
import time
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import DATASETS, IGNORE_INDEX, build_datasets, class_names, num_classes
from metrics import evaluate
from models import add_model_args, backbone_parameters, build_model, describe


def create_logger(log_dir):
    logger = logging.getLogger("seg")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[\033[34m%(asctime)s\033[0m] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(os.path.join(log_dir, "log.txt"))):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def dice_loss(logits, target, eps=1.0):
    """Soft multi-class Dice over the non-ignored pixels."""
    keep = (target != IGNORE_INDEX).unsqueeze(1)
    probs = logits.float().softmax(1) * keep
    onehot = F.one_hot(target.clamp(max=logits.shape[1] - 1), logits.shape[1]).movedim(-1, 1) * keep
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return (1 - (step - warmup) / max(1, total - warmup)) ** 0.9


def resolve_device(name):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    amp_dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]

    os.makedirs(args.results_dir, exist_ok=True)
    index = len(glob(os.path.join(args.results_dir, "*")))
    exp_dir = os.path.join(args.results_dir, f"{index:03d}-{args.dataset}-{args.model}-{describe(args)}")
    os.makedirs(exp_dir)
    logger = create_logger(exp_dir)
    logger.info(f"Experiment directory: {exp_dir}")
    logger.info(f"Args: {vars(args)}")
    with open(os.path.join(exp_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_ds, val_ds, _ = build_datasets(args.dataset, args.data_root, args.image_size, args.val_fraction,
                                         args.seed, args.download)
    n_classes, names = num_classes(args.dataset), class_names(args.dataset)
    logger.info(f"{args.dataset}: {len(train_ds)} train / {len(val_ds)} val images, {n_classes} classes")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda", drop_last=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model = build_model(args, n_classes).to(device)
    if args.grad_checkpoint:
        from models.blocks import TransformerBlock2d
        blocks = [m for m in model.modules() if isinstance(m, TransformerBlock2d)]
        for m in blocks:
            m.grad_checkpoint = True
        logger.info(f"Gradient checkpointing on {len(blocks)} transformer blocks")
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {args.model}, attention: {describe(args)}, parameters: {n_params:,}")

    backbone = {id(p) for p in backbone_parameters(model)} if args.pretrained_backbone else set()
    groups = [
        {"params": [p for p in model.parameters() if id(p) in backbone], "lr": args.lr * args.backbone_lr_mult},
        {"params": [p for p in model.parameters() if id(p) not in backbone], "lr": args.lr},
    ]
    groups = [g for g in groups if g["params"]]
    for g in groups:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)
    history, best_miou, step = [], -1.0, 0
    train_seconds = 0.0   # training time without validation
    logger.info(f"Training for {args.epochs} epochs ({total_steps:,} steps)...")
    for epoch in range(args.epochs):
        model.train()
        running, n, start = 0.0, 0, time.time()
        for images, masks in train_loader:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_factor(step, total_steps, warmup_steps)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), masks, ignore_index=IGNORE_INDEX)
            if args.dice_weight > 0:
                loss = loss + args.dice_weight * dice_loss(logits, masks)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            running, n, step = running + loss.item(), n + 1, step + 1
            if step % args.log_every == 0:
                logger.info(f"(step={step:07d}) loss {running / n:.4f}, lr {opt.param_groups[-1]['lr']:.2e}")
        epoch_seconds = time.time() - start
        train_seconds += epoch_seconds
        peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
        mem = f", peak GPU memory {peak_mem:.1f} GiB" if peak_mem is not None else ""
        logger.info(f"Epoch {epoch + 1}/{args.epochs}: loss {running / max(n, 1):.4f}, {epoch_seconds:.0f}s{mem}")

        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            metrics = evaluate(model, val_loader, n_classes, device, amp_dtype, names)
            metrics.update(epoch=epoch + 1, train_loss=running / max(n, 1), train_seconds=train_seconds,
                           peak_mem_gib=peak_mem)
            history.append(metrics)
            fg = f", fg IoU {metrics['fg_iou']:.4f}" if "fg_iou" in metrics else ""
            logger.info(f"Val epoch {epoch + 1}: mIoU {metrics['miou']:.4f}{fg}, pixel acc {metrics['pixel_acc']:.4f}")
            with open(os.path.join(exp_dir, "history.json"), "w") as f:
                json.dump(history, f, indent=2)
            if metrics["miou"] > best_miou:
                best_miou = metrics["miou"]
                if args.save_best:
                    torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch + 1, "val": metrics},
                               os.path.join(exp_dir, "best.pt"))
                    logger.info(f"New best val mIoU {best_miou:.4f}: saved best.pt")

    torch.save({"model": model.state_dict(), "args": vars(args), "epoch": args.epochs, "val": history[-1]},
               os.path.join(exp_dir, "last.pt"))
    best_epoch = max(history, key=lambda h: h["miou"])["epoch"]
    logger.info(f"Done. Best val mIoU {best_miou:.4f} (epoch {best_epoch}), final val mIoU {history[-1]['miou']:.4f}. "
                f"Checkpoints in {exp_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = parser.add_argument_group("data")
    g.add_argument("--dataset", choices=list(DATASETS), default="cub")
    g.add_argument("--data-root", default="./data")
    g.add_argument("--download", action="store_true", help="download the dataset if it is missing")
    g.add_argument("--image-size", type=int, default=256, help="training crop and evaluation size; divisible by 32")
    g.add_argument("--val-fraction", type=float, default=0.1)
    add_model_args(parser)
    g = parser.add_argument_group("optimization")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--backbone-lr-mult", type=float, default=0.1)
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--warmup-epochs", type=int, default=2)
    g.add_argument("--dice-weight", type=float, default=0.0, help="add this times the Dice loss to cross-entropy")
    g.add_argument("--grad-clip", type=float, default=1.0, help="max gradient norm (0 = off)")
    g.add_argument("--amp", choices=["none", "bf16", "fp16"], default="bf16" if torch.cuda.is_available() else "none")
    g.add_argument("--grad-checkpoint", action="store_true",
                   help="recompute transformer-block activations in backward: much less memory, ~30%% slower "
                        "(for runs that run out of memory otherwise, e.g. CLA stages at 512 px)")
    g = parser.add_argument_group("run")
    g.add_argument("--results-dir", default="results")
    g.add_argument("--eval-every", type=int, default=5)
    g.add_argument("--save-best", action=argparse.BooleanOptionalAction, default=True,
                   help="also keep best.pt (best validation mIoU); --no-save-best keeps only last.pt to save disk")
    g.add_argument("--log-every", type=int, default=100)
    g.add_argument("--num-workers", type=int, default=4)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default=None, help="default: cuda, then mps, then cpu")
    args = parser.parse_args()
    if args.image_size % 32:
        parser.error("--image-size must be divisible by 32")
    main(args)
