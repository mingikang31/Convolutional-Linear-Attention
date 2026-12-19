"""
3D medical segmentation (Medical Segmentation Decathlon) with interchangeable attention.

    python train_seg.py --task hippocampus --data-root ~/3d_data --download --model unet3d
    python train_seg.py --task hippocampus --model unetr --patch-size 8 --attention cla
    python train_seg.py --task spleen --data-root ~/3d_data --download --model unetr --attention mha     # UNETR
    python train_seg.py --task spleen --model unet3d --attention cla --attn-levels 2

Models (models/): unet3d (nnU-Net-style 3D U-Net; attention inserted after or replacing its convs) and unetr
(ViT encoder on --patch-size^3 patches + conv decoder; the original flattens the patch grid for softmax
attention, --attention cla keeps it a 3D grid). Smaller patches mean many more positions: a 96^3 crop gives
216 (p16), 1,728 (p8) or 13,824 (p4).

Each run gets <results-dir>/<NNN>-<task>-<tag>/ with log.txt, args.json, history.json (validation Dice),
last.pt (the only checkpoint, written at the final epoch) and, from the final weights on the held-out test
cases, metrics.json (mean Dice / IoU per class, per-case Dice, parameters, timing) and vis_test.png (one column
per test case at the slice with the most foreground: image, label, prediction). Validation uses separate cases.
Loss: cross-entropy + soft Dice. Optimizer: AdamW, linear warmup then polynomial decay. Inference: Gaussian-
weighted sliding window (overlap --sw-overlap) over each whole volume.
"""

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets_medical import TASKS, CropDataset, Volumes, build_task, class_names, num_classes, sliding_window
from metrics import dice_iou_per_class, summarize_cases
from models import add_seg_model_args, build_seg_model, count_parameters, describe
from utils import (add_common_args, amp_dtype, create_logger, lr_factor, new_run_dir, peak_memory_gib, setup,
                   synchronize, write_json)

# per task: epochs, crops per case per epoch, batch size
TASK_DEFAULTS = {
    "hippocampus": dict(epochs=200, samples_per_volume=1, batch_size=8),
    "spleen": dict(epochs=300, samples_per_volume=4, batch_size=2),
}
PALETTE = torch.tensor([[0, 0, 0], [230, 60, 60], [60, 200, 90], [70, 130, 230]], dtype=torch.float32) / 255


def dice_loss(logits, target, eps=1e-5):
    """Soft Dice over the foreground classes, pooled over the batch."""
    probs = logits.float().softmax(1)
    onehot = F.one_hot(target, logits.shape[1]).movedim(-1, 1).float()
    dims = (0,) + tuple(range(2, probs.ndim))
    inter = (probs * onehot).sum(dims)[1:]
    denom = (probs.sum(dims) + onehot.sum(dims))[1:]
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


@torch.no_grad()
def evaluate(model, volumes, args, device, dtype, n_classes, keep_preds=0):
    model.eval()
    per_case, preds, start = [], [], time.time()
    for i, case in enumerate(volumes.cases):
        image = volumes.images[i].to(device)
        probs = sliding_window(model, image, tuple(args.crop_size), n_classes, overlap=args.sw_overlap,
                               batch_size=args.sw_batch, amp_dtype=dtype)
        pred = probs.argmax(0).cpu()
        dice, iou = dice_iou_per_class(pred, volumes.labels[i], n_classes)
        per_case.append({"case": case, "dice": dice, "iou": iou})
        if i < keep_preds:
            preds.append(pred)
    synchronize(device)
    out = summarize_cases(per_case, class_names(args.task))
    out["seconds"] = time.time() - start
    return out, per_case, preds


def save_vis(volumes, preds, path, n_classes, tile=160):
    """One column per case: image, label overlay, prediction overlay at the slice (last axis) with most label."""
    from torchvision.utils import save_image

    columns = []
    for i, pred in enumerate(preds):
        img, lbl = volumes.images[i][0], volumes.labels[i]
        z = int((lbl > 0).flatten(0, 1).sum(0).argmax())
        sl = img[..., z].float()
        lo, hi = torch.quantile(sl.flatten(), 0.01), torch.quantile(sl.flatten(), 0.99)
        gray = ((sl - lo) / (hi - lo + 1e-6)).clamp(0, 1)
        gray3 = gray[None].expand(3, -1, -1)

        def overlay(mask):
            color = PALETTE[mask.clamp(max=len(PALETTE) - 1)].permute(2, 0, 1)
            fg = (mask > 0)[None].float()
            return gray3 * (1 - 0.5 * fg) + color * 0.5 * fg

        panels = [gray3, overlay(lbl[..., z]), overlay(pred[..., z])]
        panels = [F.interpolate(p[None], size=(tile, tile), mode="nearest")[0] for p in panels]
        columns.append(torch.cat(panels, dim=1))
    if columns:
        save_image(torch.stack(columns), path, nrow=len(columns), padding=4, pad_value=1.0)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ckpt["args"])
    model = build_seg_model(args, num_classes(args.task), 1, tuple(args.crop_size))
    model.load_state_dict(ckpt["model"])
    return model.to(device), args, ckpt


def test_and_report(model, args, pre_dir, split, run_dir, device, dtype, logger, extra):
    n_classes = num_classes(args.task)
    test_vols = Volumes(pre_dir, split["test"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    test, per_case, preds = evaluate(model, test_vols, args, device, dtype, n_classes, keep_preds=args.save_vis)
    test["inference_peak_mem_gib"] = peak_memory_gib(device)
    test["seconds_per_case"] = test["seconds"] / max(1, len(test_vols.cases))
    out = {"task": args.task, "tag": describe(args), "model": args.model, "test": test, "per_case": per_case,
           "params": count_parameters(model), **extra}
    write_json(os.path.join(run_dir, "metrics.json"), out)
    per_class = "  ".join(f"{c} {test[f'dice_{c}']:.4f}" for c in class_names(args.task)[1:])
    logger.info(f"Test ({len(per_case)} cases): mean Dice {test['dice']:.4f} ({per_class}), IoU {test['iou']:.4f}, "
                f"{test['seconds_per_case']:.2f} s/case")
    if args.save_vis:
        save_vis(test_vols, preds, os.path.join(run_dir, "vis_test.png"), n_classes)
    return out


def main(args):
    for k, v in TASK_DEFAULTS[args.task].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.lr is None:
        args.lr = 1e-4 if args.model == "unetr" else 3e-4
    if args.weight_decay is None:
        args.weight_decay = 1e-5
    args.crop_size = list(args.crop_size or TASKS[args.task]["crop"])
    device = setup(args.seed, args.device)
    dtype = amp_dtype(args.amp, device)
    n_classes = num_classes(args.task)

    if args.eval_only:
        model, saved, ckpt = load_checkpoint(args.ckpt, device)
        for k in ("data_root", "download", "save_vis", "sw_overlap", "sw_batch"):
            setattr(saved, k, getattr(args, k))
        _, pre_dir, split = build_task(saved.data_root, saved.task, saved.download)
        run_dir = os.path.dirname(os.path.abspath(args.ckpt))
        logger = create_logger(run_dir, "seg3d")
        test_and_report(model, saved, pre_dir, split, run_dir, device, dtype, logger, ckpt.get("train", {}))
        return

    _, pre_dir, split = build_task(args.data_root, args.task, args.download)
    run_dir = new_run_dir(args.results_dir, f"{args.task}-{args.model}-{describe(args)}")
    logger = create_logger(run_dir, "seg3d")
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Args: {vars(args)}")
    write_json(os.path.join(run_dir, "args.json"), vars(args))

    train_vols, val_vols = Volumes(pre_dir, split["train"]), Volumes(pre_dir, split["val"])
    shapes = torch.tensor([v.shape[1:] for v in train_vols.images])
    logger.info(f"{args.task}: {len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test "
                f"cases, volume size per axis {tuple(shapes.min(0).values.tolist())} .. "
                f"{tuple(shapes.max(0).values.tolist())}, crop {tuple(args.crop_size)}")
    train_ds = CropDataset(train_vols, args.crop_size, args.samples_per_volume, args.pos_fraction)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda", drop_last=True,
                              persistent_workers=args.num_workers > 0)

    model = build_seg_model(args, n_classes, 1, tuple(args.crop_size)).to(device)
    n_params = count_parameters(model)
    logger.info(f"Model: {args.model} {describe(args)}, {n_params:,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)

    steps_per_epoch = len(train_loader) if not args.max_steps else min(args.max_steps, len(train_loader))
    total, warmup = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    eval_every = args.eval_every or max(1, args.epochs // 10)
    history, step, train_seconds = [], 0, 0.0
    logger.info(f"Training {args.epochs} epochs x {steps_per_epoch} steps = {total:,} steps")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n, start = 0.0, 0, time.time()
        for i, (images, labels) in enumerate(train_loader):
            if args.max_steps and i >= args.max_steps:
                break
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_factor(step, total, warmup, "poly")
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), labels) + dice_loss(logits, labels)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            n += 1
            step += 1
        synchronize(device)
        epoch_seconds = time.time() - start
        train_seconds += epoch_seconds
        if epoch % eval_every == 0 or epoch == args.epochs:
            val, _, _ = evaluate(model, val_vols, args, device, dtype, n_classes)
            entry = dict(epoch=epoch, step=step, train_loss=running / max(n, 1), val_dice=val["dice"],
                         val_iou=val["iou"], train_seconds=train_seconds, sec_per_step=epoch_seconds / max(n, 1),
                         peak_mem_gib=peak_memory_gib(device))
            entry.update({k: v for k, v in val.items() if k.startswith("dice_")})
            history.append(entry)
            write_json(os.path.join(run_dir, "history.json"), history)
            mem = f", peak {entry['peak_mem_gib']:.1f} GiB" if entry["peak_mem_gib"] is not None else ""
            logger.info(f"epoch {epoch}/{args.epochs}  loss {entry['train_loss']:.4f}  val Dice {val['dice']:.4f}  "
                        f"({epoch_seconds:.0f} s/epoch{mem})")

    train_info = dict(epochs=args.epochs, steps=step, train_seconds=train_seconds,
                      sec_per_step=train_seconds / max(step, 1), train_peak_mem_gib=peak_memory_gib(device),
                      final_val=history[-1])
    torch.save({"model": model.state_dict(), "args": vars(args), "train": train_info},
               os.path.join(run_dir, "last.pt"))
    logger.info(f"Saved {run_dir}/last.pt after {train_seconds / 3600:.2f} h of training")
    test_and_report(model, args, pre_dir, split, run_dir, device, dtype, logger, train_info)


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--task", choices=list(TASKS), default="hippocampus")
    g.add_argument("--data-root", default="~/3d_data")
    g.add_argument("--download", action="store_true")
    g.add_argument("--crop-size", type=int, nargs=3, default=None,
                   help="training crop = sliding window (default: hippocampus 48 64 48, spleen 96 96 96)")
    g.add_argument("--samples-per-volume", type=int, default=None, help="crops per case per epoch")
    g.add_argument("--pos-fraction", type=float, default=0.5, help="share of crops centred on foreground")
    g.add_argument("--sw-overlap", type=float, default=0.5)
    g.add_argument("--sw-batch", type=int, default=4)
    add_seg_model_args(p)
    add_common_args(p)
    return p


if __name__ == "__main__":
    main(get_parser().parse_args())
