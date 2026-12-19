"""Moving MNIST video prediction: see 10 frames, predict the next 10 (64x64, 1 channel, values in [0, 1]).

Standard protocol (ConvLSTM, PredRNN, SimVP, OpenSTL):
    train  two MNIST training digits bouncing inside a 64x64 frame, generated on the fly (a new sample every
           time, so the training set never repeats); --train-size sequences make one epoch.
    val    --val-size sequences generated once from the MNIST test digits with a fixed seed.
    test   the fixed 10,000-sequence set of Srivastava et al. (2015), mnist_test_seq.npy (torchvision downloads
           it, ~800 MB). --test-set generated uses a fixed generated set instead (offline / quick checks).

Generation follows Srivastava et al.: a random start position and direction for each digit, a step of
0.1 x (64 - 28) pixels per frame, bouncing off the edges; digits are combined with a pixel-wise maximum.
"""

import math
import os

import torch
from torch.utils.data import Dataset

SEQ_LEN = 20
FRAME = 64
DIGIT = 28


def load_mnist_digits(root, train=True, download=False):
    """MNIST digit images as a uint8 tensor (N, 28, 28)."""
    from torchvision.datasets import MNIST

    return MNIST(root, train=train, download=download).data


def generate_sequence(digits, gen, num_digits=2, seq_len=SEQ_LEN, size=FRAME, step=0.1):
    """One sequence (seq_len, 1, size, size) in [0, 1] from random digits, drawn with torch Generator `gen`."""
    lim = size - DIGIT
    video = torch.zeros(seq_len, size, size)
    for _ in range(num_digits):
        digit = digits[torch.randint(len(digits), (1,), generator=gen).item()].float() / 255.0
        y, x = torch.rand(2, generator=gen).tolist()
        theta = torch.rand(1, generator=gen).item() * 2 * math.pi
        vy, vx = math.sin(theta), math.cos(theta)
        for t in range(seq_len):
            top, left = int(round(y * lim)), int(round(x * lim))
            patch = video[t, top:top + DIGIT, left:left + DIGIT]
            torch.maximum(patch, digit, out=patch)
            y, x = y + vy * step, x + vx * step
            if y <= 0:
                y, vy = 0.0, -vy
            if y >= 1:
                y, vy = 1.0, -vy
            if x <= 0:
                x, vx = 0.0, -vx
            if x >= 1:
                x, vx = 1.0, -vx
    return video.unsqueeze(1)


class GeneratedMovingMNIST(Dataset):
    """On-the-fly sequences (fixed=False: new each epoch; fixed=True: sequence i is always the same)."""

    def __init__(self, digits, length, num_digits=2, fixed=False, seed=0):
        self.digits, self.length, self.num_digits = digits, length, num_digits
        self.fixed, self.seed = fixed, seed

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        gen = torch.Generator()
        if self.fixed:
            gen.manual_seed(self.seed * 1_000_003 + idx)
        else:
            gen.manual_seed(torch.randint(2 ** 62, (1,)).item())   # torch's per-worker RNG: differs per worker
        return generate_sequence(self.digits, gen, self.num_digits)


class FixedMovingMNIST(Dataset):
    """The standard 10,000-sequence test set, (20, 1, 64, 64) float in [0, 1] per item."""

    def __init__(self, root, download=False, limit=0):
        from torchvision.datasets import MovingMNIST

        data = MovingMNIST(root, split=None, download=download).data      # (10000, 20, 1, 64, 64) uint8
        self.data = data[:limit] if limit else data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx].float() / 255.0


def build_datasets(root, train_size=10000, val_size=1000, test_set="official", test_size=10000, download=False,
                   num_digits=2):
    root = os.path.expanduser(root)
    train_digits = load_mnist_digits(root, train=True, download=download)
    test_digits = load_mnist_digits(root, train=False, download=download)
    train = GeneratedMovingMNIST(train_digits, train_size, num_digits)
    val = GeneratedMovingMNIST(test_digits, val_size, num_digits, fixed=True, seed=1)
    if test_set == "official":
        test = FixedMovingMNIST(root, download=download, limit=test_size if test_size < 10000 else 0)
    else:
        test = GeneratedMovingMNIST(test_digits, test_size, num_digits, fixed=True, seed=2)
    return train, val, test


def split_frames(seq, in_frames=10):
    """(B, 20, C, H, W) -> inputs (B, 10, ...), targets (B, 10, ...)."""
    return seq[:, :in_frames], seq[:, in_frames:]


__all__ = ["FRAME", "SEQ_LEN", "build_datasets", "generate_sequence", "split_frames"]


if __name__ == "__main__":  # quick look: python datasets_video.py ~/data
    import sys

    tr, va, te = build_datasets(sys.argv[1] if len(sys.argv) > 1 else "~/data", test_set="generated", test_size=8)
    x = tr[0]
    print("train item", tuple(x.shape), f"min {x.min():.2f} max {x.max():.2f} mean {x.mean():.3f}")
    assert torch.equal(va[3], va[3]) and not torch.equal(tr[0], tr[0])
    print("val is fixed, train is resampled")
