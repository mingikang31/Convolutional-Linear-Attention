# Convolutional Linear Attention (CLA)

Code for *Fully Convolutional Transformers with Convolutional Linear Attention*
([draft PDF](Fully_Convolutional_Transformers_with_Convolutional_Linear_Attention.pdf)).
The attention layers live in [`Module/`](Module/). Each one is tested against an explicit N×N attention reference.

- [TODO: redo timings after the `ConvMultiHeadAttention` fix](#todo-redo-timings-after-the-convmultiheadattention-fix-2026-12-19)
- [What CLA is](#what-cla-is)
- [The two implementations: bmm and 1×1 conv](#the-two-implementations-bmm-and-11-conv)
- [What's in `Module/`](#whats-in-module)
- [Benchmark](#benchmark)
- [Tests](#tests)
- [Things to know](#things-to-know)
- [Where to use it](#where-to-use-it)
- [Next steps](#next-steps)

---

## TODO: redo timings after the `ConvMultiHeadAttention` fix (2026-12-19)

`ConvMultiHeadAttention` passed PyTorch's SDPA a transposed view. For a plain channel-first (NCHW) input, its last dimension is not contiguous, so SDPA fell back to the unfused math kernel and built the full N×N matrix: 16× slower and 60× more memory than fused SDPA at 64² on the A100 ([Benchmark](#benchmark)). `_tokens` in [`Module/MHA.py`](Module/MHA.py) now returns a contiguous tensor. The outputs are the same.

**Correction (2026-12-22): only the layer benchmark was affected.** This section used to say that the Segmentation `mha` and FCDiT-B/2 MHA runs overstated softmax's cost. They did not. Their blocks apply a channel LayerNorm just before the attention, which leaves the tensor in channels-last memory order, so the last dimension was already contiguous and SDPA already used a fused kernel. The retrained Segmentation runs confirm it: U-Net level 3 at 512 px takes 71.3 ms per image, against 71.0 before. In these models the fix only adds a copy: the retrained runs are typically 2–3% slower (at most 9% per image and 16% in training time) and use up to 3% more memory.

- [x] **Segmentation `mha` runs:** retrained and merged into `Segmentation/eval` and `Segmentation/results` ([results](#results-80-configurations-on-cub-pets-and-voc-2026-12-29)).
- [x] **FCDiT-B/2 MHA (`05`):** nothing to redo. Its speed and memory are valid too.
- [x] **Rerun the benchmark** (2026-12-21, `a100-torch-2-of-4`): ConvMHA now matches token SDPA (2.9 vs. 3.4 ms and 147 vs. 139 MiB at 64² in bf16), and every other layer gave the same GPU times as before. The [Benchmark](#benchmark) tables use this run.
- [ ] **Optional:** copy in `_tokens` only when the last dimension is not contiguous, which avoids the extra cost in the models.
- [ ] **Paper (`cla_sections.tex`)**: fill the segmentation table from [`all_results.csv`](Segmentation/eval_sameinit/report/all_results.csv) (not from the older `eval/experiments/`) and delete the `% NOTE` above the segmentation results (it repeats the wrong claim).

---

## What CLA is

CLA is kernelized linear attention written as a **fully convolutional operator**. The input stays channel-first, `(B, C, *S)`, which covers sequences `(B, C, N)`, images `(B, C, H, W)` and video or volumes `(B, C, T, H, W)`.

```
Q = φ(Conv_Q(X)),  K = φ(Conv_K(X)),  V = Conv_V(X)        projections are convolutions (1×1 by default)
A = φ(K)ᵀ [V, 1]          ∈ R^{C_k × (C_v+1)}               sum over all positions: the linear-attention context
[Y, z] = PWConv(φ(Q); weight = Aᵀ)                           A is the weight of a per-sample 1×1 conv
out = Conv_out(Y / z)                                        z is the normalizer from Eq. 9
```

The paper makes three contributions:

1. **No linear layers.** Every projection is an `nn.ConvNd`. A `CLA2d` contains no `nn.Linear` (checked with `named_modules()`), and the tensor never leaves `(B, C, *S)` layout. That means no flatten-and-transpose to tokens and no fixed sequence length. CLA mixes freely with ordinary convs, BatchNorm, strided convs and skip connections, and one module runs at any resolution.
2. **The dynamic-conv interpretation.** The linear-attention matrix A = φ(K)ᵀV *is* a 1×1 convolution kernel. The kernel is computed from the input, so it differs per sample and per head, and it is applied to φ(Q). Two related ideas, for comparison:
   - Squeeze-and-Excitation also builds a per-sample operator from a global statistic, but that operator is only a per-channel scale. A is a full C_k×C_v channel-mixing matrix.
   - CondConv and Dynamic Convolution build per-sample kernels by mixing a learned bank of kernels. In CLA the kernel is the attention context itself, with no kernel bank.
3. **One formulation for 1D, 2D and 3D.** `CLA1d`, `CLA2d` and `CLA3d` are the same code with `dims=1/2/3`.

**Ones-channel trick.** A channel of ones is appended to V. That last column of A becomes Σⱼ φ(kⱼ), so the same 1×1 conv also outputs the normalizer, with no second pass.

**It is exactly linear attention.** CLA matches attention on flattened tokens to 1e-9 in float64, in 1D, 2D and 3D. When `nn.Linear` weights are copied into the 1×1 convs, CLA equals the token-layout `MultiHeadLinearAttention`. Cost is O(N·C_k·C_v/h) time and O(C_k·C_v/h) extra memory, against O(N²) for softmax attention.

**The one operation that is not a conv** is the reduction that builds A. It is a sum over positions, run as a single `bmm`, the same kind of global reduction as global average pooling.

---

## The two implementations: bmm and 1×1 conv

Applying A to φ(Q) has two interchangeable implementations, chosen with `backend=`. Both build A the same way, with one `bmm` over positions. The tests check that both give identical results.

| `backend=` | How A is applied | Kernels per forward (profiled) | Notes |
|---|---|---|---|
| `"einsum"` (default) | `einsum("bhkv,bhkn->bhvn", A, φ(Q))` runs as `torch.bmm` | 3 conv + 2 bmm | Plain batched matmul |
| `"conv"` | A is reshaped into the weight of a **grouped 1×1 conv** with `groups = B·heads`, then `F.conv{1,2,3}d` | 4 conv + 1 bmm | The literal dynamic-conv form from paper §4.4 |

The 3 convs are the Q, KV and output projections. The `conv` backend adds a fourth, the dynamic conv built from A.

```python
# A: (B, h, d_k, d_v+1) per-head context;  q: (B, h, d_k, H, W) = φ(Q)

# backend="einsum": one batched matmul
out = torch.einsum("bhkv,bhkn->bhvn", A, q.flatten(3))                       # -> aten::bmm

# backend="conv": A becomes the weight of a grouped 1×1 conv, one group per (sample, head)
w = A.reshape(B * h, d_k, d_v + 1).transpose(1, 2).reshape(B * h * (d_v + 1), d_k, 1, 1)
out = F.conv2d(q.reshape(1, B * h * d_k, H, W), w, groups=B * h)
```

Note the `transpose`: the conv weight is **Aᵀ**, shaped (out = C_v+1, in = C_k). Using A instead of Aᵀ was a bug in the old `fcvt.py`, and one of the deliberately injected bugs that the tests catch ([Tests](#tests)). The code is in [`Module/functional.py`](Module/functional.py): `apply_context` and `dynamic_pointwise_conv`.

**Speed:** on the A100 the grouped conv is 17–30% faster than bmm at large inputs in bf16 and fp32 (9.4 vs. 11.9 ms at 128², bf16), and they tie with TF32, in bf16 inference and on small inputs ([Benchmark](#benchmark)). On the M4 laptop and on the CPU, neither is consistently faster. Fusing context-building and application into one kernel (§4.4, "custom CUDA kernel") is future work.

---

## What's in `Module/`

| File | Contents |
|---|---|
| [`CLA.py`](Module/CLA.py) | `ConvLinearAttention` (`dims=1/2/3`), with `CLA1d`, `CLA2d`, `CLA3d` |
| [`MHLA.py`](Module/MHLA.py) | `MultiHeadLinearAttention`: multi-head linear attention on tokens `(B, N, C)` with `nn.Linear` projections. Same constructor as timm's `Attention`, so it drops into DiT. `causal=True` for GPT-2, plus `key_padding_mask` |
| [`MHA.py`](Module/MHA.py) | Softmax baselines: `MultiHeadAttention` (tokens) and `ConvMultiHeadAttention` (channel-first with conv projections, for a like-for-like comparison with CLA) |
| [`feature_maps.py`](Module/feature_maps.py) | φ choices: `elu` (elu+1, Katharopoulos et al.), `relu` (EfficientViT/SANA), `softmax` (Shen et al.), `focused` (FLatten), `performer` (FAVOR+ random features, approximates softmax attention) |
| [`functional.py`](Module/functional.py) | Shared math: context, both backends, chunked causal attention, block mixing |
| [`test_attention.py`](Module/test_attention.py) | `python -m Module.test_attention` (also runs under pytest) |
| [`benchmark.py`](Module/benchmark.py) | `python -m Module.benchmark --dim 256 --heads 8 --batch 4 --sizes 16 32 64 96` |

Run all commands from the repo root. Scripts in `Segmentation/` or `Diffusion/` need the repo root on `sys.path` (for example `PYTHONPATH=.`) to `import Module`.

```python
import torch
from Module import CLA2d, MultiHeadLinearAttention

attn = CLA2d(256, num_heads=8)          # 1×1 conv projections, φ = elu+1
x = torch.randn(4, 256, 64, 64)         # (B, C, H, W), any resolution
y = attn(x)                             # (4, 256, 64, 64)
y = attn(x, context=skip)               # cross-attention: K, V come from another (B, 256, H', W') map
```

### Options (all off by default)

| Argument | What it does |
|---|---|
| `feature_map` | `"elu"`, `"relu"`, `"softmax"`, `"focused"`, `"performer"`, or a `FeatureMap` instance |
| `backend` | `"einsum"` (bmm) or `"conv"` (grouped 1×1 conv), described [above](#the-two-implementations-bmm-and-11-conv) |
| `qk_dim`, `v_dim` | C_k and C_v, the size of the dynamic kernel. This is my reading of §4.3 "kernel reduction", which is cut off mid-sentence in the draft. Cost scales with `qk_dim·v_dim/num_heads` |
| `qkv_kernel_size` | Q/K/V projections may be any odd-size conv (Eq. 15). k > 1 adds locality and implicit position information |
| `kv_stride` | Strided K/V projection. A sums over positions, so K and V need not match Q's resolution. Cuts the cost of building A by `kv_stride^dims` |
| `kv_stride_type` | `"full"` (one strided conv, `kv_stride^dims` times the K/V parameters) or `"depthwise"` (strided depthwise conv that starts as average pooling, then the pointwise projection; almost no extra parameters) |
| `dynamic_kernel_size` | K > 1 makes the dynamic kernel K×K: `A_δ = Σ_j φ(k_{j+δ}) v_jᵀ`, applied as a K×K conv on φ(Q). This is exact linear attention that compares positions by their K×K neighborhoods. The rank limit per head rises from C_k/h to K^dims·C_k/h, with no extra parameters. Needs `kv_stride=1` and no `num_blocks` |
| `local_kernel_size` | Adds a depthwise conv of V to the output, a FLatten-style local branch |
| `num_blocks` | Block-mixed context (Zhang et al. 2026, arXiv:2601.07832). Each block of the grid has its own context A_b, and each query block uses a learned, locality-initialized mixture of them, so the dynamic kernel varies over space. `num_blocks=1` is exactly global CLA |
| `causal` | `dims=1` only. Chunked causal linear attention for autoregressive models |
| `attn_fp32` | Default `True`. Runs the attention math in float32 under autocast |

---

## Benchmark

**Setup:** one attention layer, forward + backward time in ms, C = 256, 8 heads, batch 4 unless stated. Every layer receives `(B, C, *S)`, and token layers are timed including their flatten to `(B, N, C)` and back; ConvMHA and CLA never flatten. Each cell is the median of 3 runs of 10 steps (CPU: 5 steps) after 3 warm-up steps, with cuDNN autotuning on. Peak memory is `torch.cuda.max_memory_allocated` over the timed steps. On the GPU, most min–max ranges are within 2% of the median; the ranges are in the result files.

**Hardware (run of 2026-12-21, after the `ConvMultiHeadAttention` fix):** NVIDIA A100-SXM4-40GB on `a100-torch-2-of-4`; AMD EPYC (Milan) CPU, 32 threads; PyTorch 2.15.0+cu132, CUDA 13.2, cuDNN 9.26. Every pass has a JSON, a Markdown table and a log in [`Module/benchmark_results/a100-torch-2-of-4_20261221_0631/`](Module/benchmark_results/a100-torch-2-of-4_20261221_0631/), combined in [`all.md`](Module/benchmark_results/a100-torch-2-of-4_20261221_0631/all.md). The first run ([`a100-torch-2-of-4_20261219_2133/`](Module/benchmark_results/a100-torch-2-of-4_20261219_2133/)) is superseded. On the GPU it gave the same times for every layer except `ConvMultiHeadAttention`, which had no fused kernel then. FLICK and CLA's dynamic kernel are in a separate run ([below](#flick-and-clas-dynamic-kernel-run-of-2026-12-31)).

In the tables, *softmax (SDPA)* is PyTorch's fused `scaled_dot_product_attention` (FlashAttention in bf16, the memory-efficient kernel in fp32), and *softmax (explicit)* is `softmax(QKᵀ/√d)·V` with the full N×N matrix in memory. OOM means more than 40 GB; "–" means not run because a smaller size already ran out of memory.

### 2D, A100, bf16 training (ms · peak MiB)

| Layer | 16² (N=256) | 32² (N=1,024) | 64² (N=4,096) | 96² (N=9,216) | 128² (N=16,384) |
|---|---|---|---|---|---|
| Softmax, tokens (SDPA) | **1.6** · 17 | **1.6** · 37 | 3.4 · 139 | 11.1 · 312 | 31.4 · 550 |
| Softmax, tokens (explicit) | 2.3 · 39 | 2.4 · 534 | 28.4 · 8,274 | OOM | – |
| Softmax, conv projections, `ConvMultiHeadAttention` (SDPA) | 1.7 · 11 | 1.7 · 39 | **2.9** · 147 | 11.2 · 330 | 31.8 · 582 |
| Softmax, conv projections (explicit) | 2.3 · 39 | 2.3 · 532 | 28.3 · 8,266 | OOM | – |
| Linear attention, tokens (`MultiHeadLinearAttention`) | 2.6 · 24 | 2.6 · 63 | 3.5 · 228 | 7.6 · 512 | 13.1 · 905 |
| **CLA2d, bmm** (`backend="einsum"`, default) | 2.7 · 22 | 2.6 · 59 | 3.2 · 228 | 6.8 · 512 | 11.9 · 905 |
| **CLA2d, grouped 1×1 conv** (`backend="conv"`) | 2.6 · 21 | 2.6 · 59 | 3.4 · 228 | **5.5** · 512 | **9.4** · 905 |

KVT (top-100), ConvNN (k = 9) and its Triton version build N×N scores: 20–53 ms and 2.1–8.8 GB at 64², out of memory at 128² (KVT already at 96²). ConvNN over 32 sampled keys takes 293 ms at 128².

### 128² (N = 16,384) in every GPU mode (ms)

| Layer | fp32 | TF32 | bf16 | bf16, batch 16 | bf16 inference |
|---|---|---|---|---|---|
| Softmax, tokens (SDPA) | 320 | 316 | 31.4 | 124 | 8.9 |
| Softmax, conv projections (SDPA) | 322 | 316 | 31.8 | 125 | 9.6 |
| Softmax, tokens (explicit) | OOM | OOM | OOM | OOM | OOM |
| Linear attention, tokens | 17.3 | 7.3 | 13.1 | 39.1 | 5.2 |
| CLA2d, bmm | 17.4 | **6.2** | 11.9 | 33.4 | **4.8** |
| CLA2d, grouped conv | **14.9** | 6.5 | **9.4** | **28.6** | **4.8** |
| *SDPA ÷ best CLA* | *21×* | *51×* | *3.3×* | *4.3×* | *1.9×* |

Peak memory at 128²: SDPA 966 MiB, ConvMHA 838 and CLA 968 in fp32; 550, 582 and 905 in bf16; 226, 225 and 485 in bf16 inference (token linear attention: 395).

### 1D / 2D / 3D at equal token count, A100, bf16 training

N = 65,536 positions as 65,536, 256×256 and 64×32×32. Time in ms; peak memory of the 2D case. The option rows use the default bmm backend, so compare them with "CLA, bmm".

| Layer | 1D | 2D | 3D | 2D peak MiB |
|---|---|---|---|---|
| Softmax, tokens (SDPA) | 469 | 469 | 469 | **2,194** |
| Softmax, conv projections (SDPA) | 471 | 472 | 470 | 2,322 |
| Linear attention, tokens | 56.9 | 56.9 | 56.9 | 3,611 |
| CLA, bmm | 46.9 | 47.7 | 46.4 | 3,611 |
| CLA, grouped conv | **35.8** | 36.6 | 37.9 | 3,611 |
| CLA, φ = relu | 46.1 | 46.9 | 45.6 | 3,099 |
| CLA, φ = softmax | 54.5 | 55.4 | 54.0 | 3,611 |
| CLA, φ = focused | 67.7 | 68.6 | 67.2 | 5,195 |
| CLA, `qkv_kernel_size=3` | 52.0 | 57.7 | 78.2 | 3,626 |
| CLA, `kv_stride=2` | 38.5 | **34.3** | **30.4** | 3,032 |
| CLA, `local_kernel_size=3` | 51.5 | 53.0 | 57.5 | 3,739 |
| CLA, `num_blocks=4` (4 / 4×4 / 4×4×4 blocks) | 37.8 | 36.4 | 34.8 | 4,659 |
| CLA, `num_blocks=4` + local 3 | 42.4 | 41.7 | 45.8 | 4,659 |
| CLA, causal (1D, chunked) | 62.3 | – | – | 5,954 (1D) |
| CLA2d/3d flattened to 1D (free view) | – | 47.8 | 47.8 | 3,739 |

Explicit softmax (token and conv projections), KVT and ConvNN k=9 (regular and Triton) run out of memory from N = 16,384 in all three layouts; ConvNN over 32 sampled keys takes 1,545 ms at 65,536. In fp32 at 256², SDPA takes 4,982 ms and CLA 56.6 ms (88×).

### CPU (AMD EPYC Milan, 32 threads, fp32, 2D)

| Layer | 16² train | 64² train | 64² inference |
|---|---|---|---|
| Softmax, tokens (SDPA) | 8.5 | 255 | 82.2 |
| Softmax, tokens (explicit) | 10.7 | 1,941 | 919 |
| Softmax, conv projections (SDPA) | 10.0 | 290 | 90.8 |
| Linear attention, tokens | **8.3** | 111 | **61.6** |
| CLA2d, bmm | 10.9 | 111 | 65.2 |
| CLA2d, grouped conv | 11.5 | **102** | 68.8 |

In the CPU 1D/2D/3D pass at 64² (N = 4,096, 2D): SDPA 261 ms, token linear attention 116, CLA 103 (bmm) and 109 (conv), `kv_stride=2` 74.3. `qkv_kernel_size=3` is slow on the CPU in 3D (1,165 vs. 101 ms). CPU times vary between machines and runs far more than GPU times: on `a100-torch-7-of-7` (2026-12-31) CLA took 186 ms and SDPA 296 at 64².

### What the numbers show

- **Where CLA beats fused softmax attention (bf16 training, batch 4):** SDPA is faster up to 32², where both take under 3 ms. At 64² they tie: CLA 3.2–3.4 ms, token SDPA 3.4, ConvMHA 2.9. From 96² on CLA wins: 2.0× at 96² (5.5 vs. 11.1 ms), 3.3× at 128², 12.8× at 256² (36.6 vs. 469 ms). At batch 16, CLA wins from 64² (8.6 vs. 10.5 ms).
- **Without FlashAttention the gap is much larger:** fp32 21× at 128² and 88× at 256²; TF32 51× at 128². FlashAttention needs fp16/bf16, so fp32 SDPA uses the slower memory-efficient kernel.
- **Inference (bf16):** CLA wins from 96² (2.8 vs. 3.9 ms for token SDPA and 3.4 for ConvMHA) and is 1.9× faster at 128².
- **At DiT's token count (16², N = 256) softmax is faster:** 1.6 vs. 2.6 ms. FCDiT with CLA is a quality experiment, not a speed one.
- **Memory:** fused SDPA never builds the N×N matrix, so its memory is also linear in N. In bf16 it is *lower* than CLA (550 vs. 905 MiB at 128²); in fp32 they are equal (966 vs. 968). CLA keeps its context and normalization in float32 under autocast, which likely accounts for the bf16 difference. CLA's advantage over fused softmax is time, not memory. Against explicit softmax (the textbook implementation), CLA is 9× faster at 64² and uses 36× less memory; explicit softmax runs out of 40 GB at 96².
- **1D, 2D and 3D cost the same at equal N.** Softmax and token linear attention take the same time in all three; CLA is within 3% with bmm (46.4–47.7 ms) and 6% with the conv backend. Only options with spatial kernels (`qkv_kernel_size=3`, the local branch, and the dynamic kernel, [below](#flick-and-clas-dynamic-kernel-run-of-2026-12-31)) cost more in 3D. Flattening CLA2d/3d to 1D (a free view) gives the same time as CLA itself, 47.8 ms.
- **CLA vs. token-layout linear attention:** same math, same training memory, but CLA is faster at large N: 9.4 vs. 13.1 ms at 128² and 36.6 vs. 56.9 ms at 256² with the conv backend, 47.7 vs. 56.9 with bmm. The difference is the token layer's transposes to `(B, N, C)` and back. In inference CLA uses more memory than the token layer (485 vs. 395 MiB at 128²).
- **The two backends:** the grouped 1×1 conv is 17–30% faster at large N in bf16 and fp32 (9.4 vs. 11.9 ms at 128² and 36.6 vs. 47.7 at 256² in bf16). With TF32 and in bf16 inference they tie. On the CPU neither is consistently faster.
- **Options (N = 65,536, bf16, vs. CLA bmm 47.7 ms in 2D):** relu costs the same as elu and uses 14% less memory; the softmax feature map costs +16% and focused +44% (and 44% more memory). `kv_stride=2` is the fastest variant (34.3 ms) and saves 16% memory. Block mixing is *not* slower at large N (36.4 ms) but uses 29% more memory, and adds about 1 ms at small N. `qkv_kernel_size=3` costs +21% in 2D and +69% in 3D (3×3×3 convs); in fp32 3D it is 8× slower (632 vs. 75.5 ms). Causal 1D costs +33% over non-causal.
- **CPU:** at 64², CLA trains 2.3–2.5× faster than SDPA (102–111 vs. 255 ms) and as fast as token linear attention (111 ms). For inference, token linear attention is fastest (61.6 vs. 65.2 ms for CLA and 82.2 for SDPA).
- **`ConvMultiHeadAttention` now gets the fused SDPA kernel.** In the run of 2026-12-19 it fell back to PyTorch's unfused math kernel, because `_tokens` ([`Module/MHA.py`](Module/MHA.py)) passed SDPA a transposed view: 56.4 ms and 8,290 MiB at 64², like explicit softmax. After the fix it matches token SDPA: 2.9 vs. 3.4 ms and 147 vs. 139 MiB at 64², 31.8 vs. 31.4 ms at 128², with up to 6% more memory in bf16 training from the copy (582 vs. 550 MiB at 128²). The Segmentation and FCDiT runs were never affected ([why](#todo-redo-timings-after-the-convmultiheadattention-fix-2026-12-19)).

### FLICK and CLA's dynamic kernel (run of 2026-12-31)

Same setup, on `a100-torch-7-of-7` with PyTorch 2.16.0 (`LAYERS="FLICK|CLA dynamic|tokens (SDPA)|CLA conv backend|CLA (elu, bmm)"`, all ten passes). Files: [`Module/benchmark_results/a100-torch-7-of-7_20261231_2241/`](Module/benchmark_results/a100-torch-7-of-7_20261231_2241/) ([`all.md`](Module/benchmark_results/a100-torch-7-of-7_20261231_2241/all.md)). The rows these runs share with the 2026-12-21 run match on the GPU: SDPA 31.1 vs. 31.4 ms and CLA (conv) 9.2 vs. 9.4 ms at 128².

The FLICK rows are the four configurations of the DiT, segmentation and 3D runs (`FLICKAttentionNd`): one global summary, 2×2 regional summaries, the 3×3 conv readout with K/V pooled to 8×8 (DiT run 22, FID 36.5), and the learned static 3×3 conv (the control, no attention).

2D, A100, bf16 training, batch 4 (ms · peak MiB), and time in ms in the other modes at 128²:

| Layer | 16² (N=256) | 64² (N=4,096) | 128² (N=16,384) | 128², batch 16 | 128², inference | 128², fp32 | 256² (N=65,536) |
|---|---|---|---|---|---|---|---|
| Softmax, tokens (SDPA) | 1.5 · 17 | 3.3 · 139 | 31.1 · 550 | 123 | 8.9 | 321 | 467 |
| CLA2d, bmm | 2.3 · 22 | 3.2 · 228 | 11.7 · 905 | 33.3 | **4.8** | 17.0 | 46.1 |
| CLA2d, grouped conv | 2.7 · 21 | 3.3 · 228 | **9.2** · 905 | 28.7 | **4.8** | **14.4** | **34.6** |
| CLA2d, 3×3 dynamic kernel | 3.4 · 48 | 5.9 · 559 | 21.3 · 2,194 | 83.5 | 8.3 | 26.6 | 84.2 |
| FLICK, one summary | 3.2 · 22 | 6.9 · 195 | 29.9 · 771 | 51.1 | 14.6 | 34.9 | 118 |
| FLICK, 2×2 regions | 3.9 · 26 | 6.9 · 243 | 29.7 · 964 | 63.5 | 14.5 | 35.0 | 119 |
| FLICK, 3×3 conv readout, K/V at 8×8 | 3.9 · 24 | 6.4 · 199 | 25.7 · 775 | 44.9 | 12.0 | 30.7 | 99.6 |
| Static 3×3 conv (control) | **1.4** · 10 | 5.0 · 130 | 20.8 · 514 | **27.7** | 10.3 | 25.4 | 81.9 |

Equal token counts, bf16 training (ms; the 2×2 dynamic kernel only ran in this pass):

| Layer | 1D, N=16,384 | 2D, N=16,384 | 3D, N=4,096 | 3D, N=16,384 | 3D, N=65,536 | 3D peak MiB, N=16,384 |
|---|---|---|---|---|---|---|
| Softmax, tokens (SDPA) | 31.1 | 31.1 | **2.7** | 31.1 | 467 | **553** |
| CLA, bmm | 11.7 | 11.7 | 3.2 | 11.7 | 46.1 | 907 |
| CLA, grouped conv | **9.2** | **9.2** | 3.2 | **10.8** | **37.4** | 907 |
| CLA, 2×2 dynamic kernel | 13.7 | 16.1 | 6.0 | 22.4 | 88.1 | 2,005 |
| CLA, 3×3 dynamic kernel | 14.3 | 21.3 | 14.3 | 55.0 | 217 | 5,656 |
| FLICK, one summary | 29.8 | 29.9 | 7.2 | 29.4 | 117 | 774 |
| FLICK, 3×3 conv readout | 25.6 | 25.5 | 11.3 | 44.4 | 168 | 788 |

CPU (32 threads, fp32, 2D 64²), training / inference in ms: SDPA 296 / 95.7, CLA 186 / 79.0 (either backend), CLA 3×3 dynamic kernel 307 / 137, FLICK one summary 148 / 83.6, FLICK 3×3 conv readout 169 / 85.1, static conv 94.0 / 39.8. CLA was 111 ms in the 2026-12-21 run on another node, so CPU times vary between machines more than GPU times do.

What the numbers show:

- **FLICK costs 2–3× CLA's time at large N, about what fused softmax costs at batch 4.** At 128² FLICK takes 25.7–29.9 ms, CLA 9.2–11.7 and SDPA 31.1. FLICK only pulls clearly ahead of SDPA at batch 16 (44.9 vs. 123 ms) and at 256² (99.6–119 vs. 467 ms), where it is still 2.9–3.4× slower than CLA's conv backend. In bf16 inference FLICK is slower than SDPA even at 128² (12.0–14.6 vs. 8.9 ms). FLICK's single-summary configuration is plain linear attention, yet it takes 2.6× CLA's time. Both run the attention in float32; FLICK adds a squeeze-excite bias and a LayerNorm over the whole output (all channels and positions), which are the likely difference (not profiled). FLICK uses less memory than CLA (775 vs. 905 MiB at 128²).
- **CLA's 3×3 dynamic kernel in 2D costs 1.8× plain CLA (21.3 vs. 11.7 ms at 128²) and 2.4× its memory (2,194 vs. 905 MiB).** It is still faster than SDPA in training from 128² (1.5× at batch 4 and at batch 16), ties it in inference (8.3 vs. 8.9 ms), and is 5.5× faster at 256². Against FLICK's conv readout, it is faster at batch 4 (21.3 vs. 25.7 ms) and slower at batch 16 (83.5 vs. 44.9 ms), with 2.8× the memory.
- **The dynamic kernel's cost grows with its number of offsets:** 3 in 1D, 9 in 2D, 27 in 3D. At 16,384 positions the 3×3 kernel costs 1.2×, 1.8× and 4.7× plain CLA. In 3D it is slower than SDPA up to 16,384 positions (55.0 vs. 31.1 ms) and needs 5.7 GB for one layer (22.6 GB at 65,536). That rules it out for the 10,240-position Moving MNIST model (about 14 GB per block), so `3D-problems/experiments/16_dynkernel_local.sh` leaves those runs out. The 2×2×2 kernel (8 offsets) costs 1.9× plain CLA in 3D.
- **At DiT's 256 tokens the ranking matches the measured training speed:** per layer SDPA 1.5 ms, CLA 2.3, CLA 3×3 dynamic kernel 3.4, FLICK conv readout 3.9. DiT-B/2 trained at 2.04 (softmax), 1.94 (CLA), 1.68 (dynamic kernel) and 1.40 steps/s (FLICK).
- **The static 3×3 conv control** is the cheapest layer at small N, but at 128² it takes 20.8 ms, more than CLA. It is a 1×1 conv, a grouped 3×3 conv with one group per head (32 channels each, so 9× the work of a 1×1 conv) and FLICK's LayerNorm over the whole output.

### Running it

Locally (one device, all layers):

```
python -m Module.benchmark --dim 256 --heads 8 --batch 4 --sizes 16 32 64 96 --iters 10
```

**On a GPU node (A100 and its CPUs):** run `bash Module/run_benchmarks.sh`. It runs ten passes:

- 2D on the GPU: fp32 (TF32 off), TF32, bf16, bf16 inference, bf16 at batch 16.
- 2D on all CPU cores: fp32 training and inference.
- 1D / 2D / 3D at equal token counts, with every attention and every CLA option: GPU bf16, GPU fp32, CPU.

`PASSES="..."` picks a subset, and `LAYERS="FLICK|CLA dynamic|tokens (SDPA)"` times only layers whose name contains one of the `|`-separated strings. The output is a JSON and a Markdown table per pass, combined in `Module/benchmark_results/<host>_<time>/all.md`. Use an idle GPU: the script stops if another process is using it. `benchmark.py` also takes:

- `--repeats`: number of timing runs; the table shows the median (min–max).
- `--amp bf16|fp16`: autocast precision.
- `--tf32`: sets TF32 for both matmuls and cuDNN convolutions. PyTorch's defaults differ (conv on, matmul off), which would give CLA's conv backend an unfair edge over bmm.
- `--threads`: CPU threads.
- `--forward-only`: time inference only.
- `--layers`: run only the named layers.
- `--out`: save JSON and Markdown.
- `--dims 1 2 3 --tokens 256 1024 ...`: splits each N = 2^k over the dims, e.g. 4096 → (4096,), (64, 64), (16, 16, 16).
- `--suite attention|cla|all`:
  - `attention`: every attention type. Softmax attention appears twice: `(SDPA)` and `(explicit)`. The explicit path is `MultiHeadAttention(..., fused=False)` or `ConvMultiHeadAttention(..., fused=False)`; it computes the same layer (checked in `test_explicit_softmax_matches_fused`). FLICK (`Module/FLICK_3D.py`) appears in its four trained configurations (linear, regional k=2, conv readout k=3 with K/V pooled to 8, static k=3 control), next to CLA's 3×3 dynamic kernel.
  - `cla`: the CLA options (feature maps, QKV kernel 3, K/V stride 2, local branch, block mixing, dynamic kernel 2, causal 1D) plus "CLA flattened to 1D". That flatten is a free view on a channel-first map, so the row isolates the token layers' transpose cost.

<details>
<summary>Earlier run: Apple M4 laptop (MPS)</summary>

Apple M4 (16 GB unified memory), MPS backend, PyTorch 2.14.1, fp32, forward + backward ms, median of 3 runs at `--iters 10` (min–max). No memory column: peak memory is recorded only on CUDA. MPS has no fused attention kernel, so softmax attention runs out of memory at 96² (`Invalid buffer size: 10.12 GiB`, the 4·8·9216²·4-byte score matrix).

| Layer | 16² (N=256) | 32² (N=1,024) | 64² (N=4,096) | 96² (N=9,216) |
|---|---|---|---|---|
| Softmax MHA, tokens (`MultiHeadAttention`) | 3.5 (3.5–4.5) | 32.0 (31.2–40.2) | 478 (467–489) | OOM |
| Softmax MHA, conv projections (`ConvMultiHeadAttention`) | 4.0 (3.9–4.3) | 32.6 (31.7–32.8) | 471 (465–514) | OOM |
| Linear attention, tokens (`MultiHeadLinearAttention`) | 2.4 (2.4–2.5) | 7.5 (7.5–7.6) | 28.0 (27.4–28.2) | 111 (72–114) |
| CLA2d, `backend="einsum"` (bmm) | 2.7 (2.7–2.8) | 7.7 (7.5–7.8) | 28.5 (27.2–30.7) | 58.4 (58.1–59.5) |
| CLA2d, `backend="conv"` (grouped 1×1 conv) | 2.7 (2.6–2.9) | 8.0 (7.7–8.0) | 27.1 (27.1–28.1) | 59.2 (58.4–61.0) |
| CLA2d, `num_blocks=4` (4×4 block mixing) | 4.8 (4.6–4.8) | 11.7 (11.1–11.8) | 33.8 (33.2–35.1) | 72.6 (70.8–74.0) |

At 96² the token-layout linear attention varied between 72 and 211 ms over 5 runs while CLA stayed at 58–61 ms, most likely from layout copies under memory pressure on a 16 GB laptop. The A100 run confirms that CLA is faster than the token layer at large N, by a smaller and stable margin.

</details>

---

## Tests

`python -m Module.test_attention` passes all 11 tests. The reference comparisons run in float64 with `attn_fp32=False`, at atol 1e-9.

| Test | What it checks |
|---|---|
| `test_cla_matches_quadratic_reference` | CLA equals an explicit N×N kernel-attention matrix. Covers every `dims` (1/2/3) × φ (elu/relu/softmax/focused) × backend (einsum/conv) |
| `test_cla_equals_token_linear_attention` | With `nn.Linear` weights copied into the 1×1 convs, CLA equals `MultiHeadLinearAttention` on flattened tokens |
| `test_kernel_reduction_stride_kernel_and_local_branch` | `qk_dim`/`v_dim`, `qkv_kernel_size`, `kv_stride` and the local branch, each against the reference |
| `test_cross_attention_context` | `context=` with a differently sized key/value map |
| `test_block_mixing` | Block-mixed context equals kernel attention weighted by `mixing[block(i), block(j)]`, in 1D/2D/3D, with and without `kv_stride`. 1 block equals global CLA |
| `test_causal` | Sequence length not a multiple of the chunk size. No future leakage. `CLA1d(causal=True)` equals causal MHLA |
| `test_key_padding_mask` | Padded tokens have no effect on real tokens |
| `test_conv_mha_equals_token_mha` | Conv-projection softmax MHA equals token MHA. Causal SDPA equals a manual masked softmax |
| `test_resolution_agnostic` | One module runs at several input sizes |
| `test_mixed_precision_and_backward` | bf16 autocast on CPU: relative error < 2e-2 against fp32, and finite gradients for every parameter |
| `test_mps_if_available` | On Apple MPS, both backends match the CPU output |

**The tests catch real bugs.** I injected three bugs, and each made the tests fail:
- Transposed block-mixing matrix: error 7.8e-2.
- Inclusive instead of exclusive causal prefix sum: error 6.2e-1.
- A instead of Aᵀ as the conv weight: error 2.0e1.

**DiT smoke test.** I replaced timm's `Attention` with `MultiHeadLinearAttention` in memory, without editing any file. `DiT_S_2(input_size=32, num_classes=10)` then gave output `(2, 8, 32, 32)` with 32.6M parameters, and backward ran.

---

## Things to know

### Novelty and the closest prior work
Linear attention on conv feature maps has been done before. The paper's novelty is:
- **A fully convolutional transformer with no linear layers.**
- **The dynamic-conv interpretation**, in which the linear-attention matrix becomes the weight of a dynamic 1×1 conv.

Related Work should cite and position against:
- **Shen et al., Efficient Attention** (arXiv:1812.01243): linear attention on 2D feature maps with 1×1 convs and a softmax feature map.
- **EfficientViT** (arXiv:2205.14756): ReLU linear attention with conv projections in a dense-prediction backbone.
- **SANA** (arXiv:2410.10629): ReLU linear attention in a DiT.
- **FLatten** (arXiv:2308.00442): focused feature map plus a depthwise-conv branch.
- **Katharopoulos et al.** (arXiv:2006.16236): elu+1 linear attention and its causal/RNN form.
- **Zhang et al. 2026** (arXiv:2601.07832): block-mixed multi-head linear attention for DiT. That paper is also called "MHLA"; in this repo, MHLA means plain multi-head linear attention.

For the dynamic-conv framing, also cite Squeeze-and-Excitation, CondConv and Dynamic Convolution ([What CLA is](#what-cla-is)).

### Plain linear attention loses quality in DiT
In Zhang et al., DiT-S/2 FID is 68.4 with softmax, 89.7 with plain linear attention, and 59.8 with block mixing. Expect plain CLA to trail softmax in diffusion. The options that target that gap are `num_blocks`, `feature_map="focused"`, `local_kernel_size` and `qkv_kernel_size > 1`. Ablate them. **Confirmed in our DiT-B/2 runs on Imagenette:** softmax reaches FID 36, plain MHLA 92 and plain CLA 97, a larger gap than Zhang et al.'s ([first results](#first-results-dit-b2-and-fcdit-b2-on-imagenette-2026-12-19)).

### Paper sections the implementation had to interpret
- **§4.3, Kernel reduction,** is cut off mid-sentence ("the output channel dimension C_{k,q,v}"). I implemented it as `qk_dim`/`v_dim`, which sets the dynamic kernel size, plus `kv_stride`. Check that this matches what you meant.
- **§4.4, Per-sample kernels,** is `backend="conv"`, a grouped conv with `groups = B·heads`. It runs at the same speed as bmm. The custom CUDA kernel is not written.
- **Causal mode is not a single conv.** Under a causal mask, A changes at every position, so `causal=True` uses a chunked algorithm: a masked product within each chunk, plus an exclusive prefix sum of the chunk contexts. The GPT-2 experiments should say so. Causal mode needs 1×1 projections, because wider kernels would leak future tokens, and a pointwise φ (not `softmax`).

### Numerics
- A sums φ(k)vᵀ over **all** N positions, and the normalizer divides by a sum. Both are the usual source of NaNs in fp16/bf16, so `attn_fp32=True` (the default) runs this part in float32 under autocast.
- φ must be non-negative, so that the normalizer is positive.

### Bugs in the old reference code (`Segmentation/old/`)
- `Models/fcvt.py` `ConvolutionalAttention2D`:
  - It is not linear attention: it applies φ to V and has no normalizer.
  - The grouped-conv weight uses A where it needs Aᵀ.
  - It ignores the number of heads.
- `Issac-Code/fct.py` `FC_Attention`:
  - φ normalizes with a `torch.norm` over the **whole batch**, so a sample's output depends on what else is in the batch.
  - Its "sum pool" is actually a bilinear interpolation, which samples a few pixels instead of summing.
  - `LayerNorm((C, H, W))` locks the model to one resolution.
- `Segmentation/models/attention.py`: `LinearAttention` has an invalid einsum string, and `MultiHeadAttention` uses `np` without importing it.

---

## Where to use it

| Task | Layer | How |
|---|---|---|
| **Segmentation (U-Net)** | `CLA2d` | At the bottleneck and decoder stages, where softmax attention is too expensive at full resolution. `attn(x, context=skip)` cross-attends to the encoder skip connections. `kv_stride=2` makes the high-resolution stages cheaper |
| **DiT (diffusion)** | `MultiHeadLinearAttention` or `CLA2d` | **Drop-in:** in `Diffusion/DiT/models.py`, use `from Module import MultiHeadLinearAttention as Attention`, which has the same constructor as timm's. This is the linear-attention baseline and already runs forward and backward in DiT-S/2. **Fully convolutional DiT:** `PatchEmbed(..., flatten=False)` returns `(B, C, H/p, W/p)` and never flattens, then use `CLA2d` with `num_blocks=4` and a local branch |
| **Classification** | `CLA2d` | In a hierarchical backbone with `kv_stride` at the early stages. End with global pooling and a 1×1-conv classifier instead of a class token, so there are still no linear layers |
| **Language (GPT-2)** | `CLA1d(causal=True)` or `MultiHeadLinearAttention(causal=True)` | Chunked causal linear attention. `chunk_size` trades parallelism against memory |
| **Video / 3D** | `CLA3d` | Token counts multiply here (T·H·W), so linear cost matters most. See [`3D-problems/`](3D-problems/): ViViT/TimeSformer-style video prediction and UNETR / 3D U-Net segmentation |

---

## Next steps

1. **Wire CLA into the existing code.** `Segmentation/` and `Diffusion/` don't import `Module` yet.
   - U-Net: `CLA2d` at the bottleneck and decoder, compared against `ConvMultiHeadAttention` at the same resolutions.
   - DiT: first the drop-in `MultiHeadLinearAttention` swap, to get the linear-attention baseline FID.
2. **Build a fully convolutional DiT.**
   - Use `PatchEmbed(flatten=False)`, `CLA2d`, an MLP of 1×1 convs and a conv final layer.
   - adaLN modulation acts on the conditioning vector, so it can be a 1×1 conv on a 1×1 map if the "no linear layers" claim must hold literally.
   - Compare FID for softmax, MHLA, CLA, CLA with blocks and CLA with a local branch.
3. **Classification backbone.** Build a hierarchical CLA2d network and compare it with a ViT or ConvNeXt of matched size.
4. **GPT-2** with `CLA1d(causal=True)`.
5. **Ablations:**
   - feature map (`elu`/`relu`/`softmax`/`focused`)
   - kernel reduction (`qk_dim`/`v_dim`)
   - `kv_stride`
   - `num_blocks`
   - local branch
   - `qkv_kernel_size`
   - backend, to show they are equivalent
6. **Benchmark on the training GPU.** Done on the A100 (2026-12-21 after the ConvMHA fix; FLICK and the dynamic kernel 2026-12-31; [Benchmark](#benchmark)): 1D/2D/3D up to N = 65,536, against fused and explicit softmax, with peak memory. CLA beats FlashAttention from 96² in bf16, and the CLA-vs-token gap reproduces at a smaller, stable margin. Left to do:
   - `ConvMultiHeadAttention` now gets the fused SDPA kernel (it fell back to the math kernel before); the rerun confirms it matches token SDPA.
7. **Fused kernel (§4.4).** Write a Triton or CUDA kernel that builds A and applies it in one pass, only if profiling on GPU shows the two-step version is a bottleneck.
8. **Finish the paper.** Complete the §4.3 text, then the Introduction, Related Work (list [above](#novelty-and-the-closest-prior-work)), Experiments and Discussion.
9. **Close CLA's gap to softmax in DiT (ideas of 2026-12-31).** Linear attention already reaches every position; what it lacks is sharp, local focus. Every change that brought CLA closer to softmax added locality: 3×3 dynamic kernel (FID 92.8 → 44.4), blocks + local branch (97.2 → 44.9), and FLICK's 3×3 conv readout (36.5, level with softmax). K/V stride, which removes local detail, made it worse. In order of priority:
   1. **MixFFN** (queued): a 3×3 depthwise conv in the FFN, as in SegFormer (where CLA does best) and SANA. DiT 24 / 26 / 27, Segmentation 11, 3D 15.
   2. **3×3 dynamic kernel + local branch** (queued): DiT 25 / 27, Segmentation 12, 3D 16.
   3. **Why FLICK's conv readout (36.5) beats CLA's 3×3 dynamic kernel (44.4).** Score DiT run 23 (FLICK's learned static 3×3 conv) first. FLICK normalizes differently (mean over positions and a LayerNorm on the output, no per-query denominator) and has a squeeze-excite bias; try them in CLA.
   4. **Sharper attention:** rerun 14 (focused feature map, cancelled), or a learnable temperature on φ.
   5. **Softmax / CLA hybrid:** softmax attention in a few blocks (or at 8×8) and CLA elsewhere.
   6. **Split DiT run 06:** local branch only and block mixing only, with the matched init.
   7. **Global response normalization (GRN, ConvNeXt V2):** low priority. It adds a per-channel global statistic, but linear attention is already global, so it targets the wrong weakness.
   - Also: the speed claim needs more tokens (DiT at 512 px, 1,024 tokens), and every comparison the paper uses needs more seeds.

---

## Notes

```python
# Flattening for DiT happens in timm's PatchEmbed internally
from timm.models.vision_transformer import PatchEmbed
```

`PatchEmbed(img_size, patch_size, in_chans, embed_dim, flatten=False)` skips that flatten and returns `(B, embed_dim, H/p, W/p)`, which `CLA2d` consumes directly.

### DiT experiments with interchangeable attention (`Diffusion/DiT/`)

`train.py`, `sample.py` and `sample_ddp.py` take `--attention` and the options below. Everything is defined in one place, [`model_config.py`](Diffusion/DiT/model_config.py).

| `--attention` | Layer | Models |
|---|---|---|
| `mha` | Softmax attention: timm's `Attention` in DiT, `ConvMultiHeadAttention` in FCDiT | DiT, FCDiT |
| `mhla` | `MultiHeadLinearAttention` | DiT |
| `cla` | `CLA2d` (in DiT it runs on the token grid viewed as a map) | DiT, FCDiT |
| `kvt` | `MultiHeadKvtAttention` (top-k softmax) | DiT |
| `convnn` | `MultiHeadConvNNAttention` | DiT |
| `convnn-sampled` | `MultiHeadConvNNAttention_Sampled` | DiT |
| `convnn-fast` | `FastMultiHeadConvNNAttention` (Triton kernels; needs triton and a CUDA GPU) | DiT |

| Option | Applies to | Default |
|---|---|---|
| `--attn-feature-map` | mhla, cla | `elu` |
| `--attn-backend` | cla | `einsum` (bmm); or `conv` (grouped 1×1 conv) |
| `--attn-num-blocks` | cla | `0` (global context) |
| `--attn-local-kernel` | cla | `0` (no local branch) |
| `--attn-qkv-kernel` | cla | `1` |
| `--attn-kv-stride` | cla | `1` |
| `--attn-kv-stride-type` | cla | `depthwise` (keeps the model size) or `full` |
| `--attn-dynamic-kernel` | cla | `1` |
| `--ffn` | every attention | `mlp` (original DiT MLP); `mix` = MixFFN, a 3×3 depthwise conv on the hidden layer (+0.37M parameters in DiT-B/2) |
| `--attn-topk` | kvt | `100` |
| `--attn-convnn-k` | convnn* | `9` |
| `--attn-convnn-type` | convnn* | `depthwise` (also `standard`, `depthwise-separable`) |
| `--attn-num-samples`, `--attn-sampling`, `--attn-sample-padding` | convnn-sampled | `32`, `random`, `0` |

- **Default attention:** `mha` for `DiT-*` models, `cla` for `FCDiT-*` models.
- **Checkpoints carry their attention.** `train.py` saves the settings in the checkpoint's `args`, and `sample.py` / `sample_ddp.py` read them back, so sampling needs no attention flags. Checkpoints made before these options existed load as `mha`, the original DiT.
- **Invalid combinations are errors.** An option given with an attention it doesn't apply to is rejected, and so are token-based attentions in FCDiT.
- **[`models_fcdit.py`](Diffusion/DiT/models_fcdit.py) (FCDiT) is the fully convolutional DiT.** It never flattens to tokens and contains no `nn.Linear`:
  - `PatchEmbed(flatten=False)`, then a channel LayerNorm, CLA2d, a 1×1-conv MLP, 1×1-conv adaLN, and a 1×1 conv + `pixel_shuffle` output.
  - Same initialization as DiT, and its sin-cos positional embedding matches DiT's exactly.
  - Configs `FCDiT-S/2` to `FCDiT-XL/4`.
- **`sample_ddp.py` fixes:**
  - Added the `--weights {ema,model}` flag.
  - The null class for guidance is now `--num-classes` (it was hard-coded to 1000, ImageNet's).
- **[`experiments/`](Diffusion/DiT/experiments/)**: one script per attention, run one at a time, each in the format of `dit_script_3.sh`. Each script trains DiT-B/2 or FCDiT-B/2 for 3000 epochs at batch 64 on Imagenette2, then saves sample grids, then scores 10K samples (FID, sFID, IS, Precision, Recall, cfg 1.5), then prints a summary table of every evaluated run:

  | Script | Model | Attention |
  |---|---|---|
  | `01_dit_b2_mha.sh` | DiT-B/2 | softmax (the baseline; `dit_script_3.sh` at batch 64) |
  | `02_dit_b2_mhla.sh` | DiT-B/2 | multi-head linear attention |
  | `03_dit_b2_cla.sh` | DiT-B/2 | CLA on the token grid |
  | `04_fcdit_b2_cla.sh` | FCDiT-B/2 | CLA, fully convolutional (no flattening, no `nn.Linear`) |
  | `05_fcdit_b2_mha.sh` | FCDiT-B/2 | softmax with 1×1-conv projections |
  | `06_fcdit_b2_cla_blk_loc.sh` | FCDiT-B/2 | CLA + 2×2 block mixing + 3×3 local branch |
  | `07_dit_b2_kvt.sh` | DiT-B/2 | KVT, top-64 of 256 tokens |
  | `08_dit_b2_convnn.sh` | DiT-B/2 | ConvNN, k = 9 |
  | `09_dit_b2_convnn_sampled.sh` | DiT-B/2 | ConvNN over 64 sampled keys |
  | `10_dit_b2_convnn_fast.sh` | DiT-B/2 | ConvNN, Triton kernels (needs `triton`) |
  | `08_dit_b2_convnn_init.sh`, `09_dit_b2_convnn_sampled_init.sh`, `10_dit_b2_convnn_fast_init.sh` | DiT-B/2 | 08-10 with the matched Q/K/V init (`--attn-init fused`); 08-10 themselves pin `legacy` |
  | `11_dit_b2_cla_sameinit.sh` | DiT-B/2 | 03 with the matched Q/K/V init; the baseline of 12-19 |
  | `12_dit_b2_cla_relu.sh`, `13_dit_b2_cla_softmax.sh`, `14_dit_b2_cla_focused.sh`, `15_dit_b2_cla_performer.sh` | DiT-B/2 | 11 with another feature map (11 uses elu+1) |
  | `16_dit_b2_cla_kvstride2.sh`, `17_dit_b2_cla_kvstride4.sh` | DiT-B/2 | 11 with a depthwise strided K/V projection (64 / 16 K/V positions instead of 256) |
  | `18_dit_b2_cla_dynkernel2.sh`, `19_dit_b2_cla_dynkernel3.sh` | DiT-B/2 | 11 with a 2×2 / 3×3 dynamic kernel |
  | `20_dit_b2_flick_linear.sh` … `23_dit_b2_flick_static3.sh` | DiT-B/2 | FLICK: one global summary, 2×2 regions, 3×3 conv readout, learned 3×3 conv (control) |
  | `24_dit_b2_cla_mixffn.sh` | DiT-B/2 | 11 with MixFFN (`--ffn mix`) |
  | `25_dit_b2_cla_dynkernel3_local3.sh` | DiT-B/2 | 19 (3×3 dynamic kernel) plus a 3×3 local branch |
  | `26_dit_b2_mha_mixffn.sh` | DiT-B/2 | 01 (softmax) with MixFFN: the control for 24 and 27 |
  | `27_dit_b2_cla_dynkernel3_local3_mixffn.sh` | DiT-B/2 | 25 with MixFFN: everything together |

  - **CLA ablations (11-27):** ideas, status, results and which node runs what are tracked in [`CLA_ABLATIONS.md`](Diffusion/CLA_ABLATIONS.md).
  - **Run:** `bash ~/Convolutional-Linear-Attention/Diffusion/DiT/experiments/03_dit_b2_cla.sh > ~/dit_03.log 2>&1 &` inside tmux.
  - **Settings:** paths and settings are in `experiments/common.sh`. Any of them can be overridden from the environment, e.g. `EPOCHS=1000 BATCH=64`.
  - **Disk:** only `final_save.pt` is kept (`CKPT_EVERY=0`), and the 10K-sample `.npz` is deleted after scoring (`KEEP_NPZ=1` keeps it).
  - **Shared table:** metrics go to `Diffusion/DiT/eval/dit_eval_1/` inside the repo (git-ignored), next to the `dit_script_3.sh` and `dit_eval_script1.sh` results, so `experiments/summarize.py` puts them all in one table. The table adds parameters, final loss, steps/s and training hours from each run's log.
  - **Restarts:** rerunning a script skips finished training and existing metrics.
  - **Batch 64:** MHLA at batch 128 ran out of memory on an A100 40GB (softmax already peaks at ~35.6 GB), so every script trains at batch 64. `01_dit_b2_mha.sh` is therefore the baseline to compare against, not `dit_script_3.sh`, which used batch 128.
  - **Not used by the scripts:** `train.py --micro-batch-size N` is available but off by default. It splits each batch into micro-batches of N (VAE encoding included) and accumulates their gradients. The updates stay the same as the full batch (gradients agreed to ~1e-7 in a CPU check) and use less memory, but steps are slower.
- **[`dit_attention_script.sh`](Diffusion/DiT/test_scripts/dit_attention_script.sh)** (earlier, DiT-B/4, all configurations in one run) runs each configuration through:
  - training;
  - a 5×2 sample grid;
  - 10K samples scored with FID, sFID, IS, Precision and Recall, the same way as `dit_eval_script1.sh`;
  - a summary table at the end.

  It skips runs that are already trained or evaluated. Default configurations:
  - DiT-B/4 with `mha`, `mhla`, `kvt` (top-16), `convnn` and `convnn-sampled`;
  - FCDiT-B/4 with `cla`, with `cla` plus 2×2 blocks and a local branch, and with `mha`.

  DiT-B/4 has 8×8 = 64 tokens, so top-k values must stay below 64. KVT with `topk` ≥ 64 is plain softmax attention.
- **Budget:** about 20 h per configuration at 1400 epochs on an A100, plus 1–2 h of evaluation.
- **Paths:** the script expects the repo at `~/Convolutional-Linear-Attention`. If the DiT folder lives elsewhere, set `CLA_REPO` to the repo path so `Module/` can be imported.
- **Tested on a Mac, not on a GPU:**
  - Every model/attention pair ran forward, with guidance, and backward, at 64 and 256 tokens.
  - `sample.py` ran end to end on a fake checkpoint.
  - `train.py` and `sample_ddp.py` need CUDA and NCCL, so they were only checked for argument parsing.

#### First results: DiT-B/2 and FCDiT-B/2 on Imagenette (2026-12-19)

Scripts 01–05 finished. Each model was trained once (seed 0) for 3,000 epochs (441K steps, batch 64) on one A100 40GB, then 10K samples from the EMA weights (250 DDPM steps, cfg 1.5) were scored against the 9,469 Imagenette training images. Source: `Diffusion/DiT/eval/dit_eval_1/summary.md`; checkpoints and 5×2 sample grids (cfg 4.0, seed 0, one image per class) are in `Diffusion/DiT/results_experiments/<script>/000-*/` (both git-ignored). All five models have 129.75M parameters.

| Script | Model | Attention | `nn.Linear` | FID ↓ | sFID ↓ | IS ↑ | Precision ↑ | Recall ↑ | Final loss | Steps/s | Train h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 01 | DiT-B/2 | softmax | 64 | 36.27 | **50.32** | 13.30 | 0.402 | 0.289 | 0.1247 | 2.04 | 59.9 |
| 02 | DiT-B/2 | MHLA (elu) | 64 | 91.85 | 67.31 | 13.62 | 0.169 | 0.217 | 0.1254 | 2.00 | 61.0 |
| 03 | DiT-B/2 | CLA (elu) | 40 | 97.50 | 69.14 | 13.49 | 0.157 | 0.234 | 0.1251 | 1.95 | 62.6 |
| 04 | FCDiT-B/2 | CLA (elu) | 0 | 97.21 | 70.18 | 13.46 | 0.157 | 0.216 | 0.1241 | 1.94 | 62.9 |
| 05 | FCDiT-B/2 | softmax (`ConvMultiHeadAttention`) | 0 | **36.04** | 50.71 | 13.57 | **0.408** | **0.298** | 0.1250 | 1.98 | 61.5 |

Not run yet: 06 (CLA + 2×2 blocks + 3×3 local branch) and 07–10 (KVT, ConvNN).

What the results show:

- **The fully convolutional design costs nothing.** With the same attention, FCDiT-B/2 and DiT-B/2 reach the same FID: 36.04 vs. 36.27 with softmax, 97.21 vs. 97.50 with CLA. Same parameters, same training speed, and no linear layers instead of 64. One seed per model can't resolve differences this small, so the claim is "matches DiT", not "beats it".
- **Global linear attention costs most of the sample quality.** Replacing softmax with linear attention raises FID from about 36 to 92–97 (2.5–2.7×), cuts precision by more than half (0.16–0.17 vs. 0.40–0.41) and lowers recall (0.22–0.23 vs. 0.29–0.30). This holds for both the token form (MHLA) and the convolutional form (CLA). The gap is larger than Zhang et al.'s DiT-S/2 on ImageNet (68.4 → 89.7, see [Things to know](#plain-linear-attention-loses-quality-in-dit)).
- **CLA vs. MHLA in DiT-B/2: 97.50 vs. 91.85**, although both compute elu+1 linear attention with the same heads. With one run each, this may be seed variance. One real difference is the initialization: MHLA has one fused `qkv` layer (C → 3C), CLA has separate `q` (C → C) and `kv` (C → 2C) layers, so under DiT's Xavier init CLA's Q weights start √2 larger and its K/V weights √(4/3) larger. A second seed of 02 and 03 would settle it.
- **The training loss doesn't see the difference.** All five end at 0.124–0.125, and the loss curves track each other step for step (same seed and data order). Compare attentions by FID, not loss.
- **IS is flat** (13.3–13.6) and does not separate the models on this 10-class dataset. FID, sFID and precision do.
- **What the samples show:** for a given seed and class, every model produces the same layout, colors and object class. With softmax, objects are coherent: the French horn's tubing, the garbage truck and the golf ball's dimples. With linear attention (02, 03, 04), the same objects break into patchy, faceted fragments: a melted horn, a truck that looks like a collage, a faceted golf ball. This is the known weakness of a single global context: every query gets the same low-rank summary, so it can't focus on the nearby tokens that define local structure. Block mixing and the local branch (script 06) target exactly this.
- **Speed:** every model trains at 1.94–2.08 steps/s (60–63 h). At 256 tokens CLA is slower than fused softmax attention ([Benchmark](#benchmark)), and attention is a small part of the step anyway, so DiT-B/2 is a quality comparison only. FCDiT-MHA already used a fused SDPA kernel, so its speed is a fair comparison.
- **Next:** script 06 is the main open question: how much of the 61-point FID gap block mixing and the local branch recover. Then a second seed for 02 and 03, and the focused feature map.

### Segmentation (`Segmentation/`)

| File | Contents |
|---|---|
| [`models/`](Segmentation/models/) | U-Net, FCN-8s, SegNet, PSPNet, DeepLabV3+, SegFormer-B0/B1/B2 |
| [`datasets.py`](Segmentation/datasets.py) | CUB-200-2011, Oxford-IIIT Pet, Pascal VOC 2012 (`--download`) |
| [`train.py`](Segmentation/train.py) | Training; keeps the best checkpoint by validation mIoU and the final one (`--no-save-best`: final only) |
| [`evaluate.py`](Segmentation/evaluate.py) | Test-split metrics and visualizations (`vis_test.png`: one column per image, holding the image, prediction and ground truth) |
| [`metrics.py`](Segmentation/metrics.py) | Confusion-matrix metrics and the shared evaluation loop |
| [`seg_script_1.sh`](Segmentation/seg_script_1.sh) | Trains and evaluates every configuration on CUB and Pets, then prints a summary table |
| [`aggregate_results.py`](Segmentation/aggregate_results.py) | Collects every `metrics.json` (with each run's args and history) into `eval/report/`: `report.md` (rankings, attention × level tables, SegFormer, CLA variants, image size, VOC per-class IoU, failed runs, all visualizations), `all_results.csv` and `all_results.json` |
| [`experiments/`](Segmentation/experiments/) | The full experiment suite on CUB, Pets and VOC: [`run_all.sh`](Segmentation/experiments/run_all.sh) runs scripts 01–06 in order, then writes `summary.md` / `summary.csv` |

**Models**
- **Backbones:** FCN-8s, PSPNet and DeepLabV3+ use ResNet-50/101; SegNet uses VGG16-BN. All start from ImageNet weights unless `--no-pretrained-backbone`. U-Net and SegFormer train from scratch.
- **Where attention goes (`--attn-mode insert`, the default):** `--attention none|mha|cla|mhla|kvt|convnn|convnn-sampled|convnn-fast` adds a pre-norm transformer block to each CNN at its lowest-resolution features:

  | Model | Insertion point |
  |---|---|
  | U-Net | bottleneck, plus `--attn-levels` decoder stages |
  | FCN-8s | head |
  | SegNet | bottleneck |
  | PSPNet | after the pyramid pooling module |
  | DeepLabV3+ | after ASPP |

  The block is attention followed by a 1×1 → 3×3 depthwise → 1×1 feed-forward.
- **Convolutions replaced by attention (`--attn-mode replace`):** an attention stage takes the place of the convolutions, so there the attention is the only spatial mixing. The stage is a 1×1 projection, then `--attn-depth` (default 2) transformer blocks with a pointwise (1×1-only) feed-forward, then a LayerNorm. Two blocks have about 16C² parameters; the two 3×3 convs they replace have 18C².

  | Model | Replaced |
  |---|---|
  | U-Net | the DoubleConvs at the lowest `--attn-levels` resolutions, in the encoder, bottleneck and decoder (`--attn-levels 5`: every one, so no 3×3 conv is left) |
  | PSPNet | the pyramid pooling module and its 3×3 conv |
  | DeepLabV3+ | ASPP |

  With `--attention none`, the stage keeps only its pointwise layers. That control shows what the spatial mixing contributes. Run names start with `rep-`, e.g. `rep-cla-lv2`.
- **SegFormer** is written channel-first, so with `cla` it is a fully convolutional transformer. Its `mha` is SegFormer's own reduced attention: K/V are shrunk by each stage's ratio, which also adds parameters (13.7M vs 11.8M for B1; 15.1M before the 2026-12-23 fix). Compare attention types within one architecture.
- **Attention options:** the same as DiT, plus `--attn-mode`, `--attn-head-dim`, `--attn-depth`, `--attn-levels` and `--attn-kv-stride`.

**Datasets**
- **CUB:** bird vs. background. A pixel is "bird" when at least 3 of the 5 annotators marked it.
- **Pets:** pet vs. background. The trimap's border band is ignored (label 255).
- **VOC:** 21 classes, with object borders ignored.

**Training and evaluation**
- **Checkpoint selection:** the best checkpoint is chosen on a held-out 10% of the training split. The test split (VOC: val) is used only by `evaluate.py`.
- **Augmentation:** random resized crop, flip and color jitter.
- **Evaluation:** the image is resized to `--image-size`. The logits are resized back to each mask's original resolution before scoring.
- **Optimization:** AdamW, warmup then polynomial decay, cross-entropy with optional Dice loss, bf16 autocast on CUDA. Pretrained backbones train at 0.1× the learning rate.
- **Reported:** mIoU, foreground IoU and Dice (2-class datasets), pixel accuracy, per-class IoU, parameter count, ms per image. `history.json` also records training time and peak GPU memory. The `mha` attention is `ConvMultiHeadAttention`, which runs on PyTorch's fused SDPA kernel in these models.

**Tested on a Mac:**
- All model/attention pairs ran forward and backward.
- `train.py`, `evaluate.py` and the script ran end to end on tiny fake copies of all three datasets.
- Image/mask alignment under augmentation was checked.

**Fixed from the old code:** the old CUB loader never applied augmentation during training (`should_augment=False`).

**Experiment suite (`Segmentation/experiments/`)**

One command runs everything, in order, on all three datasets:

```bash
tmux new -s seg
bash ~/Convolutional-Linear-Attention/Segmentation/experiments/run_all.sh 2>&1 | tee ~/seg_experiments.log
```

| Script | What it compares |
|---|---|
| `01_baselines.sh` | U-Net, FCN-8s, SegNet, PSPNet, DeepLabV3+ without attention; SegFormer-B1 with mha and cla |
| `02_conv_replace.sh` | Convolutions replaced by attention. U-Net at levels 1, 2, 3 and 5 with none / mha / mhla / cla / kvt / convnn (kvt and convnn up to level 2). DeepLabV3+ and PSPNet context modules |
| `03_attention_insert.sh` | Attention added after the convolutions. U-Net with every attention at the bottleneck, and mha / mhla / cla down to 1/4 resolution. DeepLabV3+ and PSPNet with mha and cla |
| `04_segformer.sh` | SegFormer B0 / B1 / B2 with mha / mhla / cla; B0 with kvt and convnn last (heaviest) |
| `05_cla_ablations.sh` | CLA feature map, block mixing, local branch, K/V stride, head dim, depth and conv backend, in SegFormer-B1 and U-Net with CLA stages |
| `06_resolution.sh` | 512 px training: U-Net (plain, mha and cla stages) and SegFormer-B1 (mha, mhla, cla) |
| `07_flick.sh`* | FLICK in the four configurations of the diffusion and 3D runs (one global summary, 2×2 regions, 3×3 input-dependent conv, learned 3×3 conv as control), in SegFormer-B1 / B2, U-Net, PSPNet and DeepLabV3+ |
| `08_flick_seeds.sh`* | Seeds 1 and 2 of FLICK in SegFormer-B2 and PSPNet |
| `09_flick_512.sh`* | FLICK at 512 px in SegFormer-B1 |
| `10_seeds.sh`* | Seeds 1 and 2 of SegFormer-B2 and PSPNet with softmax and CLA, and of the original PSPNet |
| `11_mixffn.sh`** | MixFFN (`--attn-ffn mix`, a 3×3 depthwise conv in the FFN) in the replaced stages: U-Net levels 2 and 3, PSPNet; none / mha / mhla / cla; seeds 0–2 |
| `12_dynkernel_local.sh`** | CLA with a 3×3 dynamic kernel + 3×3 local branch (`--attn-dynamic-kernel 3 --attn-local-kernel 3`), and each alone: U-Net levels 2 and 3, PSPNet, SegFormer-B2; seeds 0–2 |
| `13_replace_seeds.sh`** | Seeds 1 and 2 of the replace-mode baselines of 11 and 12 (U-Net levels 2 and 3; PSPNet mhla and none) |

\* Not part of `run_all.sh`'s default list. [`run_flick_and_seeds.sh`](Segmentation/test_scripts_flick/run_flick_and_seeds.sh) runs these four and writes into `results_sameinit/` and `eval_sameinit/`.
\*\* Queued 2026-12-31, also not in the default list: [`run_new_ablations.sh`](Segmentation/test_scripts_sameinit/run_new_ablations.sh) runs 11–13 into the same folders (about 110 h on one A100, estimated; `SCRIPTS=...` splits them over nodes).

- **Run budget:** CUB 50 epochs, Pets 80 and VOC 100. Those are about the same number of steps for CUB and Pets. Every setting can be overridden from the environment (`common.sh`), e.g. `DATASETS="cub pets" EPOCHS=30 SCRIPTS="01_baselines 02_conv_replace" bash run_all.sh`.
- **One checkpoint per run, to save disk:** only `last.pt`, written at the final epoch. The test metrics and `vis_test.png` come from it. The tables also show the best validation mIoU during training and its epoch.
- **Shared runs:** results are keyed by dataset and configuration name. A configuration that appears in several scripts (e.g. the plain U-Net reference) is trained once and listed in each script's table.
- **Restarts and failures:** rerunning skips finished runs and evaluations. A failed run (e.g. out of memory) is logged to `eval/experiments/failed.txt`, and the suite moves on.
- **Outputs:**
  - `results/experiments/<dataset>/<name>/`: training runs.
  - `eval/experiments/<dataset>/<name>/`: `metrics.json` and `vis_test.png`.
  - `eval/experiments/summary.md` and `summary.csv`: the tables.
  - `eval/experiments/logs/`: one log per script.
  - `eval/experiments/report/`: the final report from `aggregate_results.py`, written at the end of `run_all.sh`. Rerun it any time, also mid-suite: `python Segmentation/aggregate_results.py` (scans `eval/` and `results/`, writes `eval/report/`).

#### Results: 80 configurations on CUB, Pets and VOC (2026-12-29)

Test mIoU in %, one run per configuration (seed 0), final-epoch model, 256 px unless stated. Cost columns are from the CUB run on one A100: inference ms per image for the **whole model** (batch 1), training hours, and peak training memory. All 240 runs: [`summary.md`](Segmentation/eval_sameinit/summary.md), [`all_results.csv`](Segmentation/eval_sameinit/report/all_results.csv), and the full [`report.md`](Segmentation/eval_sameinit/report/report.md).

**These replace the results of 2026-12-22** (`eval/experiments/`). The whole suite was retrained after two setup problems were found in SegFormer:
- **Different init.** SegFormer's init covered only conv layers, so CLA's and softmax's 1×1-conv projections started 1.7–2.4× larger than MHLA's `nn.Linear` ones. Now every attention type starts from the same init in every model (`--attn-same-init`, on by default).
- **Missing LayerNorm.** Softmax's K/V reduction lacked the LayerNorm of the original SegFormer.

The fixes changed the SegFormer conclusions (softmax B1 on CUB: 74.8 → 90.5) and little else. Old vs. new for every run: [`comparison.md`](Segmentation/eval_sameinit/comparison.md). Details: [`SAMEINIT_NOTES.md`](Segmentation/SAMEINIT_NOTES.md).

**In short**
- **CLA works as a replacement for softmax attention in segmentation.** With DeepLabV3+, PSPNet and SegFormer it matches softmax or is slightly ahead. Added to U-Net's bottleneck it is 0.5–0.7 points ahead on CUB and Pets. Where it replaces U-Net's convolutions at three levels, it is 0.5–2.5 points behind on those two.
- **CLA and MHLA score about the same,** as they should: they compute the same function.
- **The speed advantage needs large feature maps.** With attention on 128² maps (U-Net, 512 px), the CLA model is 2.5× faster at inference and 1.6× faster to train than softmax, but scores 0.6 (CUB) and 2.5 (Pets) points lower. At 256 px, softmax is slightly faster and uses less memory.
- **The best models use pretrained convolutional backbones,** and there the choice of attention hardly matters.

**Noise.** Configurations without attention are not affected by the fixes, so their change between the two suites shows run-to-run noise: at most 0.2 points on CUB, 0.9 on Pets and 0.8 on VOC. CLA's two backends compute the same function and differ by 0.2 / 0.1 / 0.8 points in SegFormer-B1. U-Net on VOC is noisier still: CLA and MHLA differ by up to 4.6 points there. SegFormer-B2 and PSPNet have three seeds: see "Seeds and FLICK" below.

**Convolutions replaced by attention, U-Net** (trained from scratch). Level 1 is the 16² bottleneck, level 2 adds 32², level 3 adds 64², level 5 is every level up to 256² (no 3×3 conv left). `none` is the control without spatial mixing.

| U-Net | CUB | Pets | VOC | Params (M) | ms/img | Train h | Peak GiB |
|---|---|---|---|---|---|---|---|
| Plain U-Net (convolutions) | 92.6 | 94.3 | 15.5 | 31.0 | 3.9 | 0.35 | 4.4 |
| Level 1, none | 91.4 | 93.1 | 16.1 | 25.8 | 3.9 | 0.35 | 4.5 |
| Level 1, softmax | 91.6 | 93.3 | 11.7 | 34.2 | 5.0 | 0.38 | 4.7 |
| Level 1, MHLA | 92.6 | 94.6 | 14.6 | 34.2 | 5.6 | 0.38 | 4.8 |
| Level 1, **CLA** | 92.6 | 94.6 | 17.5 | 34.2 | 5.7 | 0.38 | 4.8 |
| Level 2, none | 86.7 | 89.4 | 13.4 | 20.0 | 4.3 | 0.36 | 4.9 |
| Level 2, softmax | 90.9 | 93.2 | 10.4 | 32.7 | 7.2 | 0.44 | 5.7 |
| Level 2, MHLA | 90.9 | 92.9 | 12.4 | 32.7 | 8.6 | 0.46 | 6.2 |
| Level 2, **CLA** | 90.7 | 93.2 | 17.0 | 32.7 | 9.0 | 0.47 | 6.3 |
| Level 2, **CLA + local 3×3** | 92.8 | 94.7 | 16.6 | 32.7 | 9.5 | 0.49 | 6.5 |
| Level 3, none | 79.2 | 83.1 | 7.6 | 18.6 | 4.8 | 0.39 | 5.7 |
| Level 3, softmax | 88.9 | 92.2 | 15.4 | 32.3 | 10.5 | 0.67 | 7.7 |
| Level 3, MHLA | 88.3 | 91.5 | 17.4 | 32.3 | 12.0 | 0.63 | 9.1 |
| Level 3, **CLA** | 88.4 | 91.7 | 17.7 | 32.3 | 12.8 | 0.66 | 9.3 |
| Level 5, none | 63.8 | 67.3 | 3.9 | 18.2 | 6.1 | 0.58 | 10.4 |
| Level 5, MHLA | 77.4 | 83.4 | 9.6 | 32.2 | 29.1 | 1.66 | 26.0 |
| Level 5, **CLA** | 78.1 | 82.1 | 9.3 | 32.2 | 26.6 | 1.79 | 27.0 |

- **Attention does real work here:** at level 3, CLA is 9 points above the control on CUB and Pets. At level 1 the control is already close to attention.
- **More replacement costs accuracy.** One level matches the plain U-Net on CUB and Pets; three levels lose 2.5–4 points, and replacing every convolution loses 12–15.
- **The local branch recovers the loss at level 2:** it adds 2.1 (CUB) and 1.5 (Pets) points and ends slightly above the plain U-Net. Block mixing alone does not help consistently.

**Attention added after the convolutions, U-Net**

| U-Net | CUB | Pets | VOC | Params (M) | ms/img | Train h | Peak GiB |
|---|---|---|---|---|---|---|---|
| Plain U-Net | 92.6 | 94.3 | 15.5 | 31.0 | 3.9 | 0.35 | 4.4 |
| Bottleneck, softmax | 92.8 | 94.4 | 12.5 | 43.7 | 4.4 | 0.38 | 4.7 |
| Bottleneck, MHLA | 93.3 | 95.2 | 19.3 | 43.7 | 4.7 | 0.38 | 4.8 |
| Bottleneck, **CLA** | 93.4 | 95.2 | 14.9 | 43.7 | 4.8 | 0.38 | 4.8 |
| Down to 64², softmax | 93.0 | 95.1 | 17.6 | 47.6 | 6.9 | 0.49 | 5.9 |
| Down to 64², MHLA | 93.3 | 95.4 | 19.7 | 47.6 | 7.2 | 0.48 | 6.3 |
| Down to 64², **CLA** | 93.3 | 95.4 | 19.4 | 47.6 | 7.4 | 0.48 | 6.4 |

Adding CLA helps by 0.7–1.1 points on CUB and Pets. These variants also have 41–53% more parameters, so part of the gain may be model size; softmax with the same number of parameters gains 0.2–0.8.

**Context module replaced, pretrained ResNet-50 backbone**

| Model | CUB | Pets | VOC | Params (M) | ms/img | Train h | Peak GiB |
|---|---|---|---|---|---|---|---|
| DeepLabV3+ (ASPP) | 95.2 | 97.9 | 75.9 | 40.3 | 7.7 | 0.21 | 2.1 |
| DeepLabV3+, none | 95.2 | 97.8 | 69.2 | 25.9 | 6.9 | 0.18 | 1.8 |
| DeepLabV3+, softmax | 95.2 | 97.9 | 75.3 | 26.4 | 7.7 | 0.20 | 1.9 |
| DeepLabV3+, **CLA** | 95.2 | 97.8 | 75.7 | 26.4 | 8.4 | 0.21 | 1.9 |
| PSPNet (pyramid pooling) | 94.8 | 97.9 | 73.5 | 46.6 | 7.7 | 0.43 | 3.5 |
| PSPNet, none | 94.7 | 97.8 | 67.6 | 26.7 | 6.6 | 0.23 | 2.7 |
| PSPNet, softmax | 94.7 | 97.9 | 75.1 | 28.8 | 7.3 | 0.26 | 3.0 |
| PSPNet, **CLA** | 94.7 | 97.8 | 75.6 | 28.8 | 8.0 | 0.28 | 3.3 |

- CUB and Pets are saturated: rows of the same model are within 0.2 points. Only VOC separates them, and there global mixing is worth 6–8 points over the control.
- **PSPNet with CLA matches pyramid pooling with 38% fewer parameters** and 35% less training time. On VOC it is 2.1 points ahead with seed 0, but only 0.8 (75.1 vs. 74.3) over three seeds. Softmax does the same (75.3), so this is a result for attention in general.
- DeepLabV3+ with CLA is within 0.2 points of ASPP with 34% fewer parameters.

**SegFormer** (trained from scratch, no ImageNet pretraining)

| Model | CUB | Pets | VOC | Params (M) | ms/img | Train h | Peak GiB |
|---|---|---|---|---|---|---|---|
| B0, softmax | 89.8 | 92.5 | 21.2 | 3.7 | 7.8 | 0.20 | 1.0 |
| B0, MHLA | 89.2 | 91.8 | 22.0 | 3.2 | 8.7 | 0.22 | 1.2 |
| B0, **CLA** | 89.4 | 92.1 | 21.5 | 3.2 | 9.4 | 0.23 | 1.2 |
| B1, softmax | 90.5 | 93.4 | 24.0 | 13.7 | 7.9 | 0.21 | 1.6 |
| B1, MHLA | 91.0 | 93.8 | 23.0 | 11.8 | 8.6 | 0.22 | 1.8 |
| B1, **CLA** | 91.1 | 93.4 | 24.9 | 11.8 | 9.3 | 0.23 | 1.8 |
| B2, softmax | 90.6 | 93.7 | 24.4 | 24.7 | 14.2 | 0.34 | 2.3 |
| B2, MHLA | 91.5 | 94.1 | 25.4 | 20.4 | 16.1 | 0.37 | 2.8 |
| B2, **CLA** | 91.6 | 94.1 | 25.9 | 20.4 | 16.9 | 0.39 | 2.9 |

- **CLA matches softmax with fewer parameters** (14% fewer in B1, 17% in B2). It is behind by 0.4 on CUB and Pets in B0, about even in B1, and ahead by 0.5–1.5 in B2 (0.3–1.1 over three seeds).
- **CLA is not faster here:** SegFormer's softmax attention has reduced K/V.

**512 px** (batch 8)

| Model | CUB | Pets | VOC | Params (M) | ms/img | Train h | Peak GiB |
|---|---|---|---|---|---|---|---|
| Plain U-Net | 90.4 | 92.5 | 11.4 | 31.0 | 9.3 | 1.35 | 12.1 |
| U-Net, level 3, softmax | 87.4 | 90.8 | 8.8 | 32.3 | 71.3 | 3.91 | 18.5 |
| U-Net, level 3, **CLA** | 86.9 | 88.3 | 12.9 | 32.3 | 28.9 | 2.47 | 21.8 |
| U-Net, level 5, **CLA** (gradient checkpointing) | 74.9 | 71.5 | 8.8 | 32.2 | 101.5 | 10.87 | 14.5 |
| SegFormer-B1, softmax | 91.9 | 93.7 | 24.1 | 13.7 | 8.1 | 0.52 | 2.9 |
| SegFormer-B1, MHLA | 93.0 | 94.7 | 26.6 | 11.8 | 9.2 | 0.55 | 3.4 |
| SegFormer-B1, **CLA** | 92.8 | 94.6 | 27.0 | 11.8 | 10.0 | 0.58 | 3.5 |

- In U-Net, CLA is much faster than softmax (28.9 vs. 71.3 ms) but uses more training memory (21.8 vs. 18.5 GiB), as in the [layer benchmark](#benchmark).
- Every U-Net variant scores lower than at 256 px; SegFormer gains with CLA and MHLA. The batch size also differs (8 instead of 16).
- In SegFormer-B1, CLA is 0.9 (CUB), 0.9 (Pets) and 2.9 (VOC) points above softmax. Softmax stays faster (8.1 vs. 10.0 ms) because of its reduced K/V.

**CLA options** (SegFormer-B1 and U-Net level 2): the feature maps are within 0.7 points of each other on CUB and Pets, and `focused` is the slowest. The local branch is the only option with a clear gain: +2.1 (CUB) and +1.5 (Pets) in U-Net, but at most +1.0 in SegFormer-B1. The +4.3 on VOC reported before came mostly from the old init. K/V stride 2 costs nothing on CUB and Pets but adds 4.6M parameters; its strided K/V conv is not covered by the shared init.

**Seeds and FLICK** (2026-12-31). Mean ± sample standard deviation over seeds 0, 1 and 2:

| Model (3 seeds) | CUB | Pets | VOC |
|---|---|---|---|
| SegFormer-B2, softmax | 90.9 ± 0.3 | 93.9 ± 0.2 | 25.0 ± 0.6 |
| SegFormer-B2, **CLA** | 91.6 ± 0.1 | 94.2 ± 0.0 | 26.1 ± 0.6 |
| SegFormer-B2, `flick_linear` | 91.0 ± 0.1 | 93.1 ± 0.2 | 21.7 ± 0.9 |
| SegFormer-B2, `flick_regional2` | 90.5 ± 0.3 | 92.4 ± 0.3 | 20.9 ± 2.5 |
| SegFormer-B2, `flick_conv3` | 90.9 ± 0.3 | 93.1 ± 0.2 | 20.8 ± 0.6 |
| SegFormer-B2, `flick_static3` (control) | 91.0 ± 0.0 | 93.3 ± 0.2 | 27.3 ± 1.2 |
| PSPNet, pyramid pooling | 94.8 ± 0.0 | 97.9 ± 0.0 | 74.3 ± 0.7 |
| PSPNet, softmax | 94.7 ± 0.0 | 97.9 ± 0.0 | 75.3 ± 0.7 |
| PSPNet, **CLA** | 94.7 ± 0.0 | 97.9 ± 0.0 | 75.1 ± 0.4 |
| PSPNet, `flick_linear` | 94.7 ± 0.0 | 97.8 ± 0.0 | 75.1 ± 0.3 |
| PSPNet, `flick_regional2` | 94.7 ± 0.0 | 97.8 ± 0.0 | 73.9 ± 0.6 |
| PSPNet, `flick_conv3` | 94.7 ± 0.0 | 97.9 ± 0.1 | 74.4 ± 0.2 |
| PSPNet, `flick_static3` (control) | 94.8 ± 0.0 | 97.8 ± 0.0 | 70.5 ± 0.4 |

- **SegFormer-B2:** CLA is ahead of softmax on average by about 0.7 (CUB), 0.3 (Pets) and 1.1 (VOC) points, with 17% fewer parameters. With three seeds this is a small, fairly consistent lead, not a large one.
- **PSPNet:** CLA and softmax are equal within noise. CLA's lead over pyramid pooling on VOC is 0.8 points on average, not the 2.1 of seed 0, and is about the size of the noise. The 38% parameter saving stands.

FLICK (`--attention flick`, [`FLICK_3D.py`](Module/FLICK_3D.py) with 2 spatial dims, the same function as [`FLICK.py`](Module/FLICK.py)) in the four configurations of the diffusion and 3D runs. `flick_static3` is a learned 3×3 conv without K or V.

| Model (seed 0), CUB / Pets / VOC | softmax | **CLA** | `flick_linear` | `flick_regional2` | `flick_conv3` | `flick_static3` (control) |
|---|---|---|---|---|---|---|
| SegFormer-B1 | 90.5 / 93.4 / 24.0 | 91.1 / 93.4 / 24.9 | 90.4 / 92.3 / 19.4 | 89.9 / 92.2 / 19.6 | 90.1 / 92.3 / 20.5 | 90.6 / 93.1 / 25.9 |
| SegFormer-B1, 512 px | 91.9 / 93.7 / 24.1 | 92.8 / 94.6 / 27.0 | 92.4 / 93.6 / 21.1 | 91.8 / 93.6 / 20.8 | 92.3 / 94.1 / 24.2 | 92.4 / 94.3 / 27.7 |
| U-Net, added at the bottleneck | 92.8 / 94.4 / 12.5 | 93.4 / 95.2 / 14.9 | 93.3 / 95.1 / 16.2 | 93.2 / 94.9 / 15.7 | 93.2 / 95.1 / 15.3 | 93.1 / 94.8 / 15.9 |
| U-Net, two levels replaced | 90.9 / 93.2 / 10.4 | 90.7 / 93.2 / 17.0 | 90.0 / 92.8 / 13.4 | 90.4 / 92.8 / 13.7 | 91.8 / 94.1 / 18.8 | 92.4 / 94.4 / 13.3 |
| DeepLabV3+, ASPP replaced | 95.2 / 97.9 / 75.3 | 95.2 / 97.8 / 75.7 | 95.2 / 97.9 / 75.5 | 95.2 / 97.8 / 74.6 | 95.2 / 97.9 / 74.8 | 95.2 / 97.9 / 73.1 |

- **SegFormer:** the three FLICK attention configurations score below CLA on every dataset, and the 3×3 conv control does as well as or better than them in most cases. FLICK's attention shows no benefit there.
- **PSPNet and DeepLabV3+, VOC:** `flick_linear` is level with CLA and softmax. The control is 2–5 points lower, so global context matters in these models.
- **U-Net with two levels replaced:** `flick_conv3` and the control beat CLA by 0.9–1.7 points on CUB and Pets; CLA with its local 3×3 branch (92.8 / 94.7) is higher still.
- `flick_regional2` does not improve on `flick_linear` consistently.
- The first three FLICK configurations have more parameters than CLA (SegFormer-B1: 12.6M vs. 11.8M).

**Limits**
- One seed per configuration, except SegFormer-B2 (softmax, CLA, FLICK) and PSPNet (pyramid pooling, softmax, CLA, FLICK) at 256 px, which have three.
- VOC without a pretrained backbone does not train properly: U-Net and SegFormer reach only 4–27%, against 63–76% with pretraining. Use only the pretrained rows for VOC.

### 3D problems (`3D-problems/`)

These are experiments for `CLA3d`, in established 3D models that flatten a (T, H, W) or (D, H, W) grid into a token sequence for softmax attention:

| Model | Data | How it uses attention |
|---|---|---|
| **ViViT** (Arnab et al. 2021), model 1 | video | 3D tubelets → one joint space-time attention over all T·H·W tokens |
| **TimeSformer** (Bertasius et al. 2021) | video | "divided" attention: over time at each position, then over space in each frame |
| VideoMAE, VideoGPT, Latte / Open-Sora (video DiTs) | video | the same flattened tokens (joint or divided) |
| **UNETR** (Hatamizadeh et al. 2022) | CT / MRI volumes | ViT-B on 16³ patches of a 96³ crop (216 tokens) + conv decoder |
| TransBTS, nnFormer, Swin-UNETR | CT / MRI volumes | attention at a 3D U-Net bottleneck, or windowed 3D attention |

Here the attention in a ViViT/TimeSformer-style video predictor, a 3D U-Net and UNETR is interchangeable. `mha` flattens, as the originals do. `cla` is `CLA3d` on the grid itself. `--attn-pattern divided` is TimeSformer's factorization: for `cla`, that's `CLA1d` over time, then `CLA2d` over space.

| File | Contents |
|---|---|
| [`models/`](3D-problems/models/) | `stt` space-time transformer (tubelet embedding, joint or divided blocks, transposed-conv head), `unet3d` (nnU-Net-style, `--attn-mode insert\|replace`), `unetr` (patch 16 / 8 / 4; ViT-tiny / small / base) |
| [`datasets_video.py`](3D-problems/datasets_video.py) | Moving MNIST: training sequences generated on the fly from MNIST digits, a fixed generated val set, and the standard 10k test set (`mnist_test_seq.npy`) |
| [`datasets_medical.py`](3D-problems/datasets_medical.py) | Medical Segmentation Decathlon Task04 Hippocampus / Task09 Spleen: download, a built-in NIfTI-1 reader (nibabel optional), resampling and intensity normalization cached as `.npy`, foreground-weighted random crops, Gaussian sliding-window inference |
| [`train_video.py`](3D-problems/train_video.py) / [`train_seg.py`](3D-problems/train_seg.py) | Train, save `last.pt` once at the final epoch, then score the test split (`metrics.json`, `vis_test.png`). `--eval-only --ckpt` rescores a checkpoint |
| [`metrics.py`](3D-problems/metrics.py) | Dice / IoU per class; per-frame MSE / MAE (summed over pixels, the SimVP convention), SSIM, PSNR, MSE per predicted step |
| [`experiments/`](3D-problems/experiments/) | Scripts 01–05 and `run_all.sh`; `summarize.py` writes `summary.md` and `all_results.csv` |

**Tasks**
- **Moving MNIST:** see 10 frames, predict 10 (64×64). Tubelet 2×4×4 gives a 5×16×16 grid (1,280 positions); 1×2×2 gives 10×32×32 (10,240). MSE loss; AdamW with cosine decay.
- **Hippocampus (MRI):** 260 labelled volumes (about 36×50×35), split 182 / 26 / 52 train / val / test with a fixed seed. Anterior and posterior hippocampus. One 48×64×48 window covers a whole case.
- **Spleen (CT):** 41 labelled scans, split 29 / 4 / 8. Resampled to 1.5×1.5×2 mm, HU clipped to [-57, 164] (the UNETR / MONAI recipe). 96³ crops, half centered on spleen; sliding-window inference over the whole scan.
- Segmentation loss is cross-entropy + soft Dice, with AdamW and polynomial decay. Learning rate: 1e-4 for UNETR (the paper's), 3e-4 for the U-Net. Validation uses separate cases, so the test cases never choose anything.

**Experiment suite**

```bash
tmux new -s 3d
bash ~/Convolutional-Linear-Attention/3D-problems/experiments/run_all.sh 2>&1 | tee ~/3d_experiments.log
```

| Script | What it compares |
|---|---|
| `01_video_attention.sh` | Moving MNIST at 1,280 positions: none (control) / mha (ViViT) / mha divided (TimeSformer) / mhla / cla / cla divided / cla with 1×2×2 blocks + local 3 / kvt / convnn / convnn-sampled (/ convnn-fast with Triton) |
| `02_video_fine_tokens.sh` | Moving MNIST at 10,240 positions: mha / mhla / cla, joint and divided, plus cla with blocks + local branch. kvt and convnn would need full N×N scores, so they are left out |
| `03_hippocampus.sh` | 3D U-Net: plain; mha / mhla / cla inserted down to 12×16×12; the convs of those levels replaced (none / mha / mhla / cla). UNETR p16 / p8 / p4 (36 / 288 / 2,304 positions) with mha / mhla / cla; kvt and convnn at p8 |
| `04_spleen.sh` | The UNETR paper's setting (p16, 216 tokens), then p8 (1,728) and p4 (13,824) with mha / mhla / cla. 3D U-Net insert (to 12³) and replace (to 24³) |
| `05_cla_ablations.sh` | CLA3d feature map, block grid, local branch, 3×3×3 Q/K/V, K/V stride, head dim, divided, conv backend (Moving MNIST); the same on Hippocampus UNETR p8 |
| `06`–`14` | Later rounds (`run_round2.sh` to `run_round4.sh`): local branch, seeds, feature maps, FLICK, the local branch at 10,240 positions |
| `15_mixffn.sh` | MixFFN (`--attn-ffn mix`, 3×3×3 depthwise conv in every block's FFN) for none / mha / mhla / cla: Moving MNIST at 1,280 positions (3 seeds) and 10,240 (1 seed), Hippocampus and Spleen with UNETR p8 (Spleen 3 seeds) and the 3D U-Net replace |
| `16_dynkernel_local.sh` | CLA with a 3×3×3 dynamic kernel + local branch, and the kernel alone, on the same tasks except Moving MNIST at 10,240 positions (out of memory: the 27-offset kernel needs about 14 GB per block there). `run_round5.sh` runs 15 and 16 |

- **Budget** (overridable in `common.sh`): video 200 epochs of 10k sequences (625 steps each at batch 16), or 100 epochs at fine tokens. Hippocampus 500 epochs at batch 8. Spleen 300 epochs × 4 crops per case at batch 2. UNETR is ViT-B (`UNETR_SIZE=base`).
- **Data** goes to `~/3d_data` (`DATA_ROOT`) and is downloaded on first use: MNIST, Moving MNIST test (about 800 MB), Hippocampus (27 MB), Spleen (1.5 GB). Preprocessed volumes are cached next to the raw data.
- **Disk:** one checkpoint per run (`last.pt`). Results go to `3D-problems/results/experiments/<task>/<name>/<NNN>-.../` (git-ignored).
- **Restarts:** finished runs (`metrics.json` present) are skipped. A run with `last.pt` but no `metrics.json` is only evaluated. Failures go to `failed.txt`, and the suite moves on.
- **Block grids with an odd axis:** `--attn-num-blocks` takes one number (n³ blocks) or three (`nT nH nW`). The 2×4×4 tubelets leave T = 5, so the video scripts use `1 2 2`.

**Tested on a Mac (CPU)**
- Every configuration of scripts 01–05 ran forward and backward.
- `run_all.sh` ran end to end for 01 and 03 with tiny settings, on generated Moving MNIST and the real Hippocampus data. The restart and evaluate-only paths were also checked.
- The NIfTI reader was checked on real Hippocampus files, where the labels overlay the anatomy correctly, and by a round trip on synthetic CT volumes (which also covered the Spleen resampling and sliding-window path).
- CPU autocast is turned off: emulated bf16 was about 30× slower on the M4. The GPU runs use bf16.

### KVT and ConvNN attentions (`Module/`)

- **[`Module/factory.py`](Module/factory.py)** builds every token-layout attention (`mhla`, `kvt`, `convnn`, `convnn-sampled`, `convnn-fast`) with its options. DiT and segmentation both use it.
- **`FastMultiHeadConvNNAttention`** is imported only on first use, so `import Module` works without Triton.
- **Changes made to `KvtAttention.py`, `ConvNN.py` and `FastConvNN.py`** so they work at the token counts DiT and the segmentation models produce. Wherever the old code worked, results are unchanged.
  - KVT caps `topk` at the number of tokens. Before, it crashed when there were fewer tokens than `topk`.
  - The ConvNN layers use the input's sequence length instead of the `seq_length` given at construction. `seq_length` is still accepted.
  - Sampled ConvNN works when a feature map has fewer tokens than `num_samples`.
- **Known issues, not changed:**
  - **Crash:** sampled ConvNN with `depthwise-separable` crashes (`self.conv.weight` on a `Sequential`).
  - **Init difference:** sampled ConvNN sets the *standard* conv's weights to ones as well; the regular ConvNN does this only for depthwise.
  - **Non-deterministic evaluation:** random key sampling stays on at evaluation, so `convnn-sampled` samples and metrics vary between runs.
  - **Init difference:** the Triton version initializes its standard conv with `torch.rand`; the regular version uses Conv1d's default.
- **Tests** (`python -m Module.test_attention`: 14 pass, 1 skipped without a GPU):
  - KVT and depthwise ConvNN equal softmax attention when every key is kept.
  - Depthwise ConvNN with its initial ones kernel equals KVT with `topk = K`.
  - Sampled ConvNN runs at any length.
  - Triton ConvNN matches regular ConvNN in outputs and gradients. This test is skipped without Triton and a GPU: **run it on the GPU before using `convnn-fast`.**
- **Benchmark** (A100, bf16 training, ms · peak MiB, same setup as [Benchmark](#benchmark)). KVT and ConvNN k=9 build the full N×N score matrix, so they scale like explicit softmax attention and run out of memory at 96² or 128²:

  | Layer | 16² | 32² | 64² | 96² | 128² |
  |---|---|---|---|---|---|
  | KVT top-100 | 2.2 · 46 | 4.5 · 564 | 53.2 · 8,778 | OOM | – |
  | ConvNN k=9 | 2.7 · 49 | 4.3 · 200 | 26.1 · 2,146 | 101 · 10,586 | OOM |
  | ConvNN k=9, Triton (`convnn-fast`) | 2.8 · 37 | 3.0 · 155 | 20.2 · 2,146 | 87.8 · 10,586 | OOM |
  | ConvNN sampled (32 keys) | 3.3 · 58 | 5.1 · 223 | 36.8 · 883 | 135 · 1,985 | 293 · 3,527 |
  | CLA2d, grouped conv (same run) | 2.5 · 21 | 2.5 · 59 | 3.1 · 228 | 5.6 · 512 | 9.4 · 905 |

  Sampled ConvNN is 7× slower in bf16 than in fp32 at 128² (293 vs. 43.1 ms); its memory grows linearly.



### Additional info
# 1. Copy both changed files from your laptop first: Module/MHA.py and Segmentation/experiments/common.sh
cd ~/Convolutional-Linear-Attention
~/dit-venv/bin/python -m Module.test_attention          # expect: all 15 tests passed, 1 skipped

# 2. Make sure nothing old is left that would be skipped (both should print nothing)
cd Segmentation
ls -d results/experiments/*/*_mha* eval/experiments/*/*_mha* 2>/dev/null

# 3. Train and evaluate only the softmax (mha) configs, on CUB, Pets and VOC
ONLY=_mha SCRIPTS="01_baselines 02_conv_replace 03_attention_insert 04_segformer 06_resolution" \
  bash experiments/run_all.sh 2>&1 | tee ~/seg_mha_rerun.log


The results go to Segmentation/results/experiments/ and Segmentation/eval/experiments/, with a report in eval/experiments/report/. That report covers only the mha runs. To get combined tables, copy the old non-mha eval folders back into eval/experiments/<dataset>/ and rerun:


~/dit-venv/bin/python aggregate_results.py --roots eval/experiments --out eval/experiments/report