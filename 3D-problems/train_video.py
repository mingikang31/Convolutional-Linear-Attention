"""
Moving MNIST video prediction (10 frames in, 10 out) with a space-time transformer and interchangeable attention.

    python train_video.py --data-root ~/3d_data --download --attention mha                      # ViViT-style joint
    python train_video.py --data-root ~/3d_data --attention mha --attn-pattern divided          # TimeSformer-style
    python train_video.py --data-root ~/3d_data --attention cla                                 # CLA3d, no flattening
    python train_video.py --data-root ~/3d_data --attention cla --tubelet 1 2 2                 # 10,240 positions

The model cuts the 10 x 64 x 64 input into --tubelet patches (2x4x4 -> 5 x 16 x 16 = 1,280 positions;
1x2x2 -> 10 x 32 x 32 = 10,240), runs --depth transformer blocks and maps every position back to the patch of the
10 predicted frames. mha flattens the grid to a token sequence; cla works on the (T, H, W) grid directly.

Each run gets <results-dir>/<NNN>-mmnist-<tag>/ with log.txt, args.json, history.json (validation MSE etc.),
last.pt (the only checkpoint, written at the final epoch) and, from the final weights on the test set,
metrics.json (MSE, MAE, SSIM, PSNR, per-step MSE, parameters, timing) and vis_test.png (rows per example:
input, target, prediction). The test set never selects anything: validation is a separate generated set.
Loss: mean squared error. Optimizer: AdamW with linear warmup and cosine decay.
"""

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets_video import build_datasets, split_frames
from metrics import VideoMetrics
from models import add_video_model_args, build_video_model, count_parameters, describe
from utils import (add_common_args, amp_dtype, create_logger, lr_factor, new_run_dir, peak_memory_gib, setup,
                   synchronize, write_json)

IN_FRAMES = 10
DEFAULTS = dict(epochs=200, batch_size=16, lr=1e-3, weight_decay=0.05)


@torch.no_grad()
def evaluate(model, loader, device, dtype, max_batches=0):
    model.eval()
    metrics = VideoMetrics()
    start = time.time()
    for i, seq in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x, y = split_frames(seq.to(device, non_blocking=True), IN_FRAMES)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            pred = model(x)
        metrics.update(pred, y)
    synchronize(device)
    out = metrics.compute()
    out["seconds"] = time.time() - start
    return out


@torch.no_grad()
def save_vis(model, dataset, device, dtype, path, n):
    """One block per example: input frames (top), target, prediction (bottom); 10 frames per row."""
    from torchvision.utils import save_image

    model.eval()
    seq = torch.stack([dataset[i] for i in range(min(n, len(dataset)))]).to(device)
    x, y = split_frames(seq, IN_FRAMES)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        pred = model(x).float().clamp(0, 1)
    rows = []
    for i in range(len(seq)):
        rows += [x[i], y[i], pred[i], torch.ones_like(x[i][:, :, :4])]      # thin white spacer row
    frames = torch.cat([torch.cat(list(r), dim=-1) for r in rows], dim=-2)     # (C, H_total, 10 * W)
    save_image(frames, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ckpt["args"])
    model = build_video_model(args, IN_FRAMES, (64, 64), 1)
    model.load_state_dict(ckpt["model"])
    return model.to(device), args, ckpt


def test_and_report(model, args, run_dir, device, dtype, logger, extra):
    _, _, test_ds = build_datasets(args.data_root, 1, 1, args.test_set, args.test_size, download=args.download)
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    test = evaluate(model, loader, device, dtype)
    test["inference_peak_mem_gib"] = peak_memory_gib(device)
    out = {"task": "mmnist", "tag": describe(args), "test_set": args.test_set, "test": test,
           "params": count_parameters(model), **extra}
    write_json(os.path.join(run_dir, "metrics.json"), out)
    logger.info(f"Test ({args.test_set}, {test['num_sequences']} sequences): MSE {test['mse']:.2f}  "
                f"MAE {test['mae']:.2f}  SSIM {test['ssim']:.4f}  PSNR {test['psnr']:.2f}")
    if args.save_vis:
        save_vis(model, test_ds, device, dtype, os.path.join(run_dir, "vis_test.png"), args.save_vis)
    return out


def main(args):
    for k, v in DEFAULTS.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    device = setup(args.seed, args.device)
    dtype = amp_dtype(args.amp, device)

    if args.eval_only:
        model, saved, ckpt = load_checkpoint(args.ckpt, device)
        for k in ("data_root", "download", "test_set", "num_workers", "save_vis", "batch_size"):
            setattr(saved, k, getattr(args, k))
        run_dir = os.path.dirname(os.path.abspath(args.ckpt))
        logger = create_logger(run_dir, "video")
        test_and_report(model, saved, run_dir, device, dtype, logger, ckpt.get("train", {}))
        return

    run_dir = new_run_dir(args.results_dir, f"mmnist-{describe(args)}")
    logger = create_logger(run_dir, "video")
    logger.info(f"Run directory: {run_dir}")
    logger.info(f"Args: {vars(args)}")
    write_json(os.path.join(run_dir, "args.json"), vars(args))

    train_ds, val_ds, _ = build_datasets(args.data_root, args.train_size, args.val_size, "generated", 1,
                                         download=args.download)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda", drop_last=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_video_model(args, IN_FRAMES, (64, 64), 1).to(device)
    n_params = count_parameters(model)
    grid = [n // t for n, t in zip((IN_FRAMES, 64, 64), args.tubelet)]
    logger.info(f"Model: stt {describe(args)}, {n_params:,} parameters, token grid {grid} "
                f"({math.prod(grid):,} positions)")

    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and "pos_embed" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim > 1 and "pos_embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(enabled=dtype == torch.float16)

    steps_per_epoch = len(train_loader) if not args.max_steps else min(args.max_steps, len(train_loader))
    total, warmup = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    eval_every = args.eval_every or max(1, args.epochs // 10)
    history, step, train_seconds = [], 0, 0.0
    logger.info(f"Training {args.epochs} epochs x {steps_per_epoch} steps = {total:,} steps")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n, start = 0.0, 0, time.time()
        for i, seq in enumerate(train_loader):
            if args.max_steps and i >= args.max_steps:
                break
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_factor(step, total, warmup)
            x, y = split_frames(seq.to(device, non_blocking=True), IN_FRAMES)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                pred = model(x)
            loss = F.mse_loss(pred.float(), y)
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
            val = evaluate(model, val_loader, device, dtype)
            entry = dict(epoch=epoch, step=step, train_loss=running / max(n, 1), val_mse=val["mse"],
                         val_mae=val["mae"], val_ssim=val["ssim"], val_psnr=val["psnr"],
                         train_seconds=train_seconds, sec_per_step=epoch_seconds / max(n, 1),
                         peak_mem_gib=peak_memory_gib(device))
            history.append(entry)
            write_json(os.path.join(run_dir, "history.json"), history)
            mem = f", peak {entry['peak_mem_gib']:.1f} GiB" if entry["peak_mem_gib"] is not None else ""
            logger.info(f"epoch {epoch}/{args.epochs}  loss {entry['train_loss']:.5f}  val MSE {val['mse']:.2f}  "
                        f"SSIM {val['ssim']:.4f}  ({epoch_seconds:.0f} s/epoch{mem})")

    train_info = dict(epochs=args.epochs, steps=step, train_seconds=train_seconds,
                      sec_per_step=train_seconds / max(step, 1), train_peak_mem_gib=peak_memory_gib(device),
                      final_val=history[-1])
    torch.save({"model": model.state_dict(), "args": vars(args), "train": train_info},
               os.path.join(run_dir, "last.pt"))
    logger.info(f"Saved {run_dir}/last.pt after {train_seconds / 3600:.2f} h of training")
    test_and_report(model, args, run_dir, device, dtype, logger, train_info)


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--data-root", default="~/3d_data", help="MNIST and MovingMNIST go here")
    g.add_argument("--download", action="store_true")
    g.add_argument("--train-size", type=int, default=10000, help="generated training sequences per epoch")
    g.add_argument("--val-size", type=int, default=1000)
    g.add_argument("--test-set", choices=["official", "generated"], default="official",
                   help="official: the fixed 10k mnist_test_seq.npy; generated: a fixed generated set")
    g.add_argument("--test-size", type=int, default=10000)
    add_video_model_args(p)
    add_common_args(p)
    return p


if __name__ == "__main__":
    main(get_parser().parse_args())
