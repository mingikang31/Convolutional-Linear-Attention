"""Forward+backward time (and CUDA peak memory) of each attention layer vs. resolution.

    python -m Module.benchmark --dim 256 --heads 8 --batch 4 --sizes 16 32 64 96 --iters 10 --repeats 3
    python -m Module.benchmark --device cuda --amp bf16 --out results/a100_bf16.json      # mixed precision
    python -m Module.benchmark --device cpu --threads 32 --sizes 16 32 64                 # CPU
    bash Module/run_benchmarks.sh                                                         # the full GPU + CPU set

Every layer receives a channel-first map (B, C, H, W), as it would inside a CNN / U-Net;
token-based layers pay for the flatten/transpose to (B, N, C) and back.

Each cell is the median of --repeats timings of --iters steps (after --warmup steps), with the min-max range.
On CUDA:
  * --tf32 / --no-tf32 (default off) sets TF32 for matmuls AND cuDNN convolutions together. PyTorch's own
    defaults differ (cuDNN on, matmul off), which would let CLA's conv backend use TF32 while its bmm backend
    runs in full fp32.
  * cudnn.benchmark is on, so convolutions use the fastest algorithm (picked during warmup).
  * Peak memory is torch.cuda.max_memory_allocated over the timed steps of one cell.
A cell that runs out of memory, errors, or takes longer than --max-ms per step stops that layer: its larger
sizes are marked "skip" instead of being run.
"""

import argparse
import json
import os
import platform
import statistics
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


def make_step(layer, x, amp_dtype, forward_only):
    autocast = lambda: torch.autocast(x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None)

    def step():
        if forward_only:
            with torch.inference_mode(), autocast():
                layer(x)
        else:
            with autocast():
                out = layer(x)
            out.float().sum().backward()
    return step


def bench(step, device, iters, warmup, repeats):
    """Per-step milliseconds of each repeat, and peak CUDA memory (MiB) over the timed steps."""
    for _ in range(warmup):
        step()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        sync(device)
        times.append((time.perf_counter() - t0) / iters * 1e3)
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return times, mem


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment(device, args):
    env = {
        "host": platform.node(), "device": str(device), "torch": torch.__version__, "cpu": cpu_model(),
        "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "amp": args.amp, "tf32": args.tf32 if device.type == "cuda" else None, "forward_only": args.forward_only,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update(gpu=props.name, gpu_memory_gib=round(props.total_memory / 2**30, 1), cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version())
    return env


def build_layers(C, h, device):
    layers = {
        "MHA (tokens, SDPA)": lambda: OnTokens(MultiHeadAttention(C, h)),
        "ConvMHA (SDPA)": lambda: ConvMultiHeadAttention(C, h),
        "MHLA (tokens)": lambda: OnTokens(MultiHeadLinearAttention(C, h)),
        "CLA2d einsum": lambda: CLA2d(C, h, backend="einsum"),
        "CLA2d conv": lambda: CLA2d(C, h, backend="conv"),
        "CLA2d blocks 4x4": lambda: CLA2d(C, h, num_blocks=4),
        "KVT top-100 (tokens)": lambda: OnTokens(build_token_attention("kvt", C, h, topk=100)),
        "ConvNN k=9 (tokens)": lambda: OnTokens(build_token_attention("convnn", C, h, convnn_k=9)),
        "ConvNN sampled 32": lambda: OnTokens(build_token_attention("convnn-sampled", C, h, convnn_k=9, num_samples=32)),
    }
    if device.type == "cuda":
        try:
            build_token_attention("convnn-fast", C, h, convnn_k=9)
            layers["ConvNN fast k=9"] = lambda: OnTokens(build_token_attention("convnn-fast", C, h, convnn_k=9))
        except ImportError:
            print("(convnn-fast skipped: triton is not installed)")
    return layers


def cell_text(cell):
    if cell["status"] != "ok":
        return cell["status"]
    med, lo, hi = cell["median_ms"], min(cell["ms"]), max(cell["ms"])
    fmt = (lambda v: f"{v:.1f}") if med < 100 else (lambda v: f"{v:.0f}")
    return fmt(med) if len(cell["ms"]) == 1 else f"{fmt(med)} ({fmt(lo)}–{fmt(hi)})"


def markdown(results, sizes, env, args, device):
    what = "forward" if args.forward_only else "forward + backward"
    where = f"{env.get('gpu', '')} ({env['device']})" if device.type == "cuda" else \
        f"{env['cpu']}, {env['torch_threads']} threads"
    precision = args.amp if args.amp != "none" else ("fp32, TF32 on" if args.tf32 and device.type == "cuda" else "fp32")
    lines = [f"**{where}**, PyTorch {env['torch']}, {precision}. {what} time in ms, C = {args.dim}, {args.heads} heads, "
             f"batch {args.batch}; median of {args.repeats} runs of {args.iters} steps (min–max).", "",
             "| Layer | " + " | ".join(f"{s}² (N={s * s:,})" for s in sizes) + " |",
             "|---|" + "---|" * len(sizes)]
    lines += [f"| {name} | " + " | ".join(cell_text(row[str(s)]) for s in sizes) + " |" for name, row in results.items()]
    if device.type == "cuda":
        lines += ["", "Peak GPU memory (MiB):", "",
                  "| Layer | " + " | ".join(f"{s}²" for s in sizes) + " |", "|---|" + "---|" * len(sizes)]
        lines += [f"| {name} | " + " | ".join(f"{row[str(s)]['peak_mib']:.0f}" if row[str(s)].get("peak_mib")
                                               else row[str(s)]["status"] for s in sizes) + " |"
                  for name, row in results.items()]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    p.add_argument("--iters", type=int, default=10, help="timed steps per repeat")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1, help="timings per cell; the table shows the median (min-max)")
    p.add_argument("--device", default=None, help="default: cuda, then mps, then cpu")
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none", help="autocast dtype")
    p.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=False,
                   help="CUDA: TF32 for matmuls and cuDNN convolutions (both, so CLA's backends compare fairly)")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (torch.set_num_threads)")
    p.add_argument("--forward-only", action="store_true", help="time inference (no autograd) instead of fwd+bwd")
    p.add_argument("--layers", nargs="+", default=None, help="only layers whose name contains one of these strings")
    p.add_argument("--max-ms", type=float, default=60_000, help="stop a layer's larger sizes past this ms per step")
    p.add_argument("--out", default=None, help="write the results as JSON here, and a Markdown table next to it")
    args = p.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    )
    if args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32
        torch.backends.cudnn.benchmark = True
    amp_dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]

    env = environment(device, args)
    C, h = args.dim, args.heads
    layers = build_layers(C, h, device)
    if args.layers:
        layers = {k: v for k, v in layers.items() if any(s.lower() in k.lower() for s in args.layers)}

    print(" ".join(f"{k}={v}" for k, v in env.items()))
    print(f"dim={C}  heads={h}  batch={args.batch}  iters={args.iters}x{args.repeats}  "
          f"({'forward' if args.forward_only else 'forward+backward'}, median ms | peak MiB on CUDA)")
    print(f"{'layer':<22}" + "".join(f"{f'{s}x{s} (N={s*s})':>22}" for s in args.sizes))
    results = {}
    for name, make in layers.items():
        torch.manual_seed(0)
        layer = make().to(device)
        row, text, stop = {}, f"{name:<22}", None
        for s in args.sizes:
            if stop:
                row[str(s)] = {"status": "skip", "reason": stop}
                text += f"{'skip':>22}"
                continue
            try:
                x = torch.randn(args.batch, C, s, s, device=device, requires_grad=not args.forward_only)
                times, mem = bench(make_step(layer, x, amp_dtype, args.forward_only), device, args.iters,
                                   args.warmup, args.repeats)
                med = statistics.median(times)
                row[str(s)] = {"status": "ok", "ms": times, "median_ms": med, "peak_mib": mem}
                text += f"{med:>13.2f}" + (f" |{mem:>6.0f}" if mem is not None else "       ")
                if med > args.max_ms:
                    stop = f"{s}x{s} took {med:.0f} ms per step"
            except RuntimeError as e:  # out of memory at large N (torch.OutOfMemoryError is a RuntimeError)
                oom = any(k in str(e).lower() for k in ("out of memory", "buffer size", "can't allocate"))
                status = "OOM" if oom else "error"
                row[str(s)] = {"status": status, "reason": str(e).splitlines()[0][:200]}
                text += f"{status:>20}  "
                stop = f"{status} at {s}x{s}"
            finally:
                x = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        results[name] = row
        print(text, flush=True)
        del layer

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"env": env, "args": vars(args), "results": results}, f, indent=2)
        md_path = os.path.splitext(args.out)[0] + ".md"
        with open(md_path, "w") as f:
            f.write(markdown(results, args.sizes, env, args, device))
        print(f"Saved {args.out} and {md_path}")


if __name__ == "__main__":
    main()
