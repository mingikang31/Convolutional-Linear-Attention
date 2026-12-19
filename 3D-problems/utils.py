"""Helpers shared by train_seg.py and train_video.py."""

import json
import logging
import math
import os
import random
from glob import glob

import numpy as np
import torch


def resolve_device(name):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def setup(seed, device):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    return resolve_device(device)


def amp_dtype(name, device):
    if device.type == "cpu":   # CPU autocast is slow (bf16 is emulated on many CPUs): quick checks run in fp32
        return None
    return {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def create_logger(log_dir, name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[\033[34m%(asctime)s\033[0m] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(os.path.join(log_dir, "log.txt"))):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def new_run_dir(results_dir, tag):
    os.makedirs(results_dir, exist_ok=True)
    index = len(glob(os.path.join(results_dir, "*")))
    run_dir = os.path.join(results_dir, f"{index:03d}-{tag}")
    os.makedirs(run_dir)
    return run_dir


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def lr_factor(step, total, warmup, schedule="cosine"):
    """Linear warmup, then cosine (to 0) or polynomial (power 0.9, nnU-Net) decay."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    if schedule == "poly":
        return (1 - progress) ** 0.9
    return 0.5 * (1 + math.cos(math.pi * progress))


def peak_memory_gib(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2 ** 30
    return None


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def add_common_args(parser):
    g = parser.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=None)
    g.add_argument("--batch-size", type=int, default=None)
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--weight-decay", type=float, default=None)
    g.add_argument("--warmup-epochs", type=int, default=5)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16",
                   help="autocast dtype; attention layers keep their own fp32 parts")
    g.add_argument("--eval-every", type=int, default=0, help="validate every N epochs (0: 10 times per run)")
    g.add_argument("--num-workers", type=int, default=8)
    g.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--results-dir", default="results")
    g.add_argument("--save-vis", type=int, default=6, help="test examples in vis_test.png (0: none)")
    g.add_argument("--max-steps", type=int, default=0, help="stop each epoch after N steps (quick checks)")
    g.add_argument("--eval-only", action="store_true", help="evaluate --ckpt on the test split and exit")
    g.add_argument("--ckpt", default=None, help="checkpoint for --eval-only (last.pt)")
