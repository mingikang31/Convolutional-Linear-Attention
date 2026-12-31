"""Forward+backward time (and CUDA peak memory) of each attention layer vs. resolution, in 1D, 2D and 3D.

    python -m Module.benchmark --dim 256 --heads 8 --batch 4 --sizes 16 32 64 96 --iters 10 --repeats 3
    python -m Module.benchmark --dims 1 2 3 --tokens 256 1024 4096 16384 --suite all --amp bf16
    python -m Module.benchmark --device cpu --threads 32 --dims 2 --tokens 256 1024 4096
    bash Module/run_benchmarks.sh                                       # the full GPU + CPU set

Inputs are channel-first maps (B, C, *S), as inside a CNN / U-Net / video model:
  * --sizes S ...      2D maps S x S (the original interface)
  * --tokens N ...     N positions in each of --dims: 1D (N,), 2D and 3D split N = 2^k as evenly as possible,
                       e.g. N = 1024 -> (1024,), (32, 32), (16, 8, 8). Rows compare at equal N across dims.

Suites (--suite):
  attention  every attention type. Token layers (MHA, MHLA, KVT, ConvNN) are timed *including* their flatten to
             a (B, N, C) sequence and back; ConvMHA and CLA work on (B, C, *S) directly, no flattening.
             Softmax attention appears twice: "(SDPA)" = F.scaled_dot_product_attention (FlashAttention /
             memory-efficient kernels where available) and "(explicit)" = softmax(Q K^T / sqrt(d)) V with the
             full N x N matrix in memory, the standard baseline (it runs out of memory first).
             FLICK (Module/FLICK_3D.py, channel-first) in the four trained configurations: one global summary,
             k=2 regions per axis, the input-dependent k=3 conv readout with K/V pooled to 8 per axis, and the
             learned static k=3 conv control. CLA's 3x3 dynamic kernel (the best CLA in DiT) is listed with them.
  cla        CLA options: feature maps, conv backend, QKV kernel 3, K/V stride 2, local branch, block mixing,
             dynamic kernel 2,
             causal (1D), and "flattened to 1D" (a channel-first flatten is a free view: this row isolates the
             cost of the token layers' (B, N, C) transpose).
  all        both.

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
import math
import os
import platform
import statistics
import time

import torch
import torch.nn as nn

from Module import ConvLinearAttention, ConvMultiHeadAttention, MultiHeadAttention, MultiHeadLinearAttention
from Module.factory import build_token_attention
from Module.FLICK_3D import FLICKAttentionNd


class OnTokens(nn.Module):
    """Wrap a (B, N, C) layer so it consumes and returns (B, C, *S): flatten to a sequence and back."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        y = self.layer(x.flatten(2).transpose(1, 2))
        return y.transpose(1, 2).reshape(x.shape)


class Flattened1d(nn.Module):
    """Run a 1D channel-first layer on (B, C, *S) flattened to (B, C, N): a free view for contiguous input."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x.flatten(2)).reshape(x.shape)


# ---------------------------------------------------------------- layers
# (name, suite, build(C, heads, dims, device) -> module or None when it does not apply to these dims)

def _cla(**kw):
    return lambda C, h, d, dev: ConvLinearAttention(C, h, dims=d, **kw)


def _tokens(kind, **kw):
    return lambda C, h, d, dev: OnTokens(build_token_attention(kind, C, h, **kw))


def _flick(readout, k=1, reduction=0):
    return lambda C, h, d, dev: FLICKAttentionNd(C, h, d, readout=readout, k=k, reduction=reduction)


def _fast_convnn(C, h, d, dev):
    if dev.type != "cuda":
        return None
    try:
        return OnTokens(build_token_attention("convnn-fast", C, h, convnn_k=9))
    except ImportError:
        return None


LAYERS = [
    ("MHA, flattened tokens (SDPA)", "attention", lambda C, h, d, dev: OnTokens(MultiHeadAttention(C, h))),
    ("MHA, flattened tokens (explicit)", "attention",
     lambda C, h, d, dev: OnTokens(MultiHeadAttention(C, h, fused=False))),
    ("ConvMHA, channel-first (SDPA)", "attention", lambda C, h, d, dev: ConvMultiHeadAttention(C, h, dims=d)),
    ("ConvMHA, channel-first (explicit)", "attention",
     lambda C, h, d, dev: ConvMultiHeadAttention(C, h, dims=d, fused=False)),
    ("MHLA, flattened tokens", "attention", lambda C, h, d, dev: OnTokens(MultiHeadLinearAttention(C, h))),
    ("CLA (elu, bmm)", "attention", _cla(backend="einsum")),
    ("CLA conv backend", "attention", _cla(backend="conv")),
    ("CLA dynamic kernel 3", "attention", _cla(dynamic_kernel_size=3)),
    ("FLICK linear (1 summary)", "attention", _flick("sector")),
    ("FLICK regional k=2", "attention", _flick("sector", k=2)),
    ("FLICK conv readout k=3, K/V pooled to 8", "attention", _flick("conv", k=3, reduction=8)),
    ("FLICK static conv k=3 (control)", "attention", _flick("static", k=3)),
    ("KVT top-100, flattened", "attention", _tokens("kvt", topk=100)),
    ("ConvNN k=9, flattened", "attention", _tokens("convnn", convnn_k=9)),
    ("ConvNN sampled 32, flattened", "attention", _tokens("convnn-sampled", convnn_k=9, num_samples=32)),
    ("ConvNN fast k=9, flattened", "attention", _fast_convnn),
    ("CLA relu", "cla", _cla(feature_map="relu")),
    ("CLA softmax feature map", "cla", _cla(feature_map="softmax")),
    ("CLA focused", "cla", _cla(feature_map="focused")),
    ("CLA qkv kernel 3", "cla", _cla(qkv_kernel_size=3)),
    ("CLA kv_stride 2", "cla", _cla(kv_stride=2)),
    ("CLA local 3", "cla", _cla(local_kernel_size=3)),
    ("CLA blocks 4", "cla", _cla(num_blocks=4)),
    ("CLA blocks 4 + local 3", "cla", _cla(num_blocks=4, local_kernel_size=3)),
    ("CLA dynamic kernel 2", "cla", _cla(dynamic_kernel_size=2)),
    ("CLA causal (1D, chunked)", "cla",
     lambda C, h, d, dev: ConvLinearAttention(C, h, dims=1, causal=True) if d == 1 else None),
    ("CLA flattened to 1D", "cla",
     lambda C, h, d, dev: Flattened1d(ConvLinearAttention(C, h, dims=1)) if d > 1 else None),
]
# Names used before --dims existed, for --layers filters written against the old table.
ALIASES = {"MHA (tokens, SDPA)": "MHA, flattened tokens (SDPA)", "ConvMHA (SDPA)": "ConvMHA, channel-first (SDPA)",
           "MHLA (tokens)": "MHLA, flattened tokens", "CLA2d einsum": "CLA (elu, bmm)", "CLA2d conv": "CLA conv backend",
           "CLA2d blocks 4x4": "CLA blocks 4"}


def shape_for(n, dims):
    """Split n = 2^k positions over dims as evenly as possible (larger factors first)."""
    k = round(math.log2(n))
    if 2 ** k != n:
        raise ValueError(f"--tokens values must be powers of 2, got {n}")
    base, extra = divmod(k, dims)
    return tuple(2 ** (base + (1 if i < extra else 0)) for i in range(dims))


# ---------------------------------------------------------------- timing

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


# ---------------------------------------------------------------- reporting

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


def cell_text(cell):
    if cell["status"] != "ok":
        return cell["status"]
    med, lo, hi = cell["median_ms"], min(cell["ms"]), max(cell["ms"])
    fmt = (lambda v: f"{v:.1f}") if med < 100 else (lambda v: f"{v:.0f}")
    return fmt(med) if len(cell["ms"]) == 1 else f"{fmt(med)} ({fmt(lo)}–{fmt(hi)})"


def markdown(results, columns, env, args, device):
    what = "forward" if args.forward_only else "forward + backward"
    where = f"{env.get('gpu', '')} ({env['device']})" if device.type == "cuda" else \
        f"{env['cpu']}, {env['torch_threads']} threads"
    precision = args.amp if args.amp != "none" else ("fp32, TF32 on" if args.tf32 and device.type == "cuda" else "fp32")
    lines = [f"**{where}**, PyTorch {env['torch']}, {precision}. {what} time in ms, C = {args.dim}, {args.heads} heads, "
             f"batch {args.batch}; median of {args.repeats} runs of {args.iters} steps (min–max).", ""]
    for dkey, rows in results.items():
        cols = columns[dkey]
        head = [f"N={n:,} ({'×'.join(map(str, shape))})" for n, shape in cols]
        lines += [f"#### {dkey.upper()}", "", "| Layer | " + " | ".join(head) + " |", "|---|" + "---|" * len(cols)]
        lines += [f"| {name} | " + " | ".join(cell_text(row[str(n)]) for n, _ in cols) + " |" for name, row in rows.items()]
        if device.type == "cuda":
            lines += ["", f"Peak GPU memory, {dkey.upper()} (MiB):", "",
                      "| Layer | " + " | ".join(f"N={n:,}" for n, _ in cols) + " |", "|---|" + "---|" * len(cols)]
            lines += [f"| {name} | " + " | ".join(f"{row[str(n)]['peak_mib']:.0f}" if row[str(n)].get("peak_mib")
                                                   else row[str(n)]["status"] for n, _ in cols) + " |"
                      for name, row in rows.items()]
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--sizes", type=int, nargs="+", default=None, help="2D side lengths S (S x S maps)")
    p.add_argument("--tokens", type=int, nargs="+", default=None, help="positions N (powers of 2), in each of --dims")
    p.add_argument("--dims", type=int, nargs="+", choices=[1, 2, 3], default=[2], help="with --tokens")
    p.add_argument("--suite", choices=["attention", "cla", "all"], default="attention")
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
    if args.sizes and args.tokens:
        p.error("give --sizes (2D side lengths) or --tokens (positions per dims), not both")

    # columns per dims: [(N, shape), ...]
    if args.tokens:
        columns = {f"{d}d": [(n, shape_for(n, d)) for n in args.tokens] for d in args.dims}
    else:
        columns = {"2d": [(s * s, (s, s)) for s in (args.sizes or [16, 32, 64, 128])]}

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
    wanted = [ALIASES.get(s, s).lower() for s in args.layers] if args.layers else None
    layers = [(name, build) for name, suite, build in LAYERS
              if (args.suite == "all" or suite == args.suite) and (not wanted or any(w in name.lower() for w in wanted))]

    print(" ".join(f"{k}={v}" for k, v in env.items()))
    print(f"dim={C}  heads={h}  batch={args.batch}  iters={args.iters}x{args.repeats}  suite={args.suite}  "
          f"({'forward' if args.forward_only else 'forward+backward'}, median ms | peak MiB on CUDA)")
    if device.type == "cuda" and any(name.startswith("ConvNN fast") for name, _ in layers):
        try:
            import triton  # noqa: F401
        except ImportError:
            print("(ConvNN fast skipped: triton is not installed)")
    results = {}
    for dkey, cols in columns.items():
        d = int(dkey[0])
        print(f"\n{dkey.upper()}")
        print(f"{'layer':<32}" + "".join(f"{f'N={n} ' + 'x'.join(map(str, shape)):>24}" for n, shape in cols))
        results[dkey] = {}
        for name, build in layers:
            torch.manual_seed(0)
            layer = build(C, h, d, device)
            if layer is None:   # does not apply to these dims, or not available on this device
                continue
            layer = layer.to(device)
            row, text, stop = {}, f"{name:<32}", None
            for n, shape in cols:
                if stop:
                    row[str(n)] = {"status": "skip", "reason": stop}
                    text += f"{'skip':>24}"
                    continue
                x = None
                try:
                    x = torch.randn(args.batch, C, *shape, device=device, requires_grad=not args.forward_only)
                    times, mem = bench(make_step(layer, x, amp_dtype, args.forward_only), device, args.iters,
                                       args.warmup, args.repeats)
                    med = statistics.median(times)
                    row[str(n)] = {"status": "ok", "shape": list(shape), "ms": times, "median_ms": med, "peak_mib": mem}
                    text += f"{med:>15.2f}" + (f" |{mem:>6.0f}" if mem is not None else "       ")
                    if med > args.max_ms:
                        stop = f"N={n} took {med:.0f} ms per step"
                except RuntimeError as e:  # out of memory at large N (torch.OutOfMemoryError is a RuntimeError)
                    oom = any(k in str(e).lower() for k in ("out of memory", "buffer size", "can't allocate"))
                    status = "OOM" if oom else "error"
                    row[str(n)] = {"status": status, "shape": list(shape), "reason": str(e).splitlines()[0][:200]}
                    text += f"{status:>22}  "
                    stop = f"{status} at N={n}"
                finally:
                    del x
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            results[dkey][name] = row
            print(text, flush=True)
            del layer

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"env": env, "args": vars(args), "results": results}, f, indent=2)
        md_path = os.path.splitext(args.out)[0] + ".md"
        with open(md_path, "w") as f:
            f.write(markdown(results, columns, env, args, device))
        print(f"Saved {args.out} and {md_path}")


if __name__ == "__main__":
    main()
