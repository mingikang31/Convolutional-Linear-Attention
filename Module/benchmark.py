"""Forward+backward time (and CUDA peak memory) of each attention layer vs. resolution.

    python -m Module.benchmark --dim 256 --heads 8 --batch 8 --sizes 16 32 64 128

Every layer receives a channel-first map (B, C, H, W), as it would inside a CNN / U-Net;
token-based layers pay for the flatten/transpose to (B, N, C) and back.
"""

import argparse
import time

import torch
import torch.nn as nn

from Module import CLA2d, ConvMultiHeadAttention, MultiHeadAttention, MultiHeadLinearAttention
from Module.factory import build_token_attention


class OnTokens(nn.Module):
    """Wrap a (B, N, C) layer so it consumes and returns (B, C, H, W)."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        B, C, H, W = x.shape
        y = self.layer(x.flatten(2).transpose(1, 2))
        return y.transpose(1, 2).reshape(B, C, H, W)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bench(layer, x, iters, warmup=3):
    for _ in range(warmup):
        layer(x).sum().backward()
    sync(x.device)
    if x.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        layer(x).sum().backward()
    sync(x.device)
    ms = (time.perf_counter() - t0) / iters * 1e3
    mem = torch.cuda.max_memory_allocated() / 2**20 if x.device.type == "cuda" else float("nan")
    return ms, mem


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    )
    C, h = args.dim, args.heads
    layers = {
        "MHA (tokens, SDPA)": OnTokens(MultiHeadAttention(C, h)),
        "ConvMHA (SDPA)": ConvMultiHeadAttention(C, h),
        "MHLA (tokens)": OnTokens(MultiHeadLinearAttention(C, h)),
        "CLA2d einsum": CLA2d(C, h, backend="einsum"),
        "CLA2d conv": CLA2d(C, h, backend="conv"),
        "CLA2d blocks 4x4": CLA2d(C, h, num_blocks=4),
        "KVT top-100 (tokens)": OnTokens(build_token_attention("kvt", C, h, topk=100)),
        "ConvNN k=9 (tokens)": OnTokens(build_token_attention("convnn", C, h, convnn_k=9)),
        "ConvNN sampled 32": OnTokens(build_token_attention("convnn-sampled", C, h, convnn_k=9, num_samples=32)),
    }
    if device.type == "cuda":
        try:
            layers["ConvNN fast k=9"] = OnTokens(build_token_attention("convnn-fast", C, h, convnn_k=9))
        except ImportError:
            print("(convnn-fast skipped: triton is not installed)")
    print(f"device={device}  dim={C}  heads={h}  batch={args.batch}  (forward+backward, ms | peak MiB on CUDA)")
    print(f"{'layer':<22}" + "".join(f"{f'{s}x{s} (N={s*s})':>22}" for s in args.sizes))
    for name, layer in layers.items():
        layer = layer.to(device)
        row = f"{name:<22}"
        for s in args.sizes:
            x = torch.randn(args.batch, C, s, s, device=device, requires_grad=True)
            try:
                ms, mem = bench(layer, x, args.iters)
                row += f"{ms:>13.2f}" + (f" |{mem:>6.0f}" if mem == mem else "       ")
            except RuntimeError as e:  # out of memory at large N
                oom = any(k in str(e).lower() for k in ("out of memory", "buffer size"))
                row += f"{'OOM' if oom else 'error':>20}  "
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        print(row, flush=True)


if __name__ == "__main__":
    main()
