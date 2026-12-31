# FLICK: summary for aligning with CLA

This README summarizes the FLICK code, configurations and results in the shared `linear_attention/` folder, and sets them next to our Convolutional Linear Attention (CLA). It is meant as a common reference for getting the two lines of work onto one page.

Sources: `flick-experiments/flick.py`, `flick-report/main.tex` and `flick_vs_linear_attention.tex`, `RESULTS.md`, `EXPERIMENT_PLAN.md`, and the per-run `results/<run>/metrics.json` files. The CIFAR-10 numbers are from Phase 0 (finished 2026-08-30). The CUB-200 numbers are from the v11 sweep (finished 2026-09-17), which is newer than `RESULTS.md`, so they were read directly from the `metrics.json` files.

---

## 1. What FLICK is

**FLICK** = **F**ully convolutional **L**inear attention with **I**nput-**C**onditioned **K**ernels.

- The method was originally called **FC_Attention / FCT** ("Fully Convolutional Transformer"). It was renamed FLICK on 2026-08-28 because "FCT" is already taken (Tragakis et al., WACV 2023). Older notes and commits use the old names.
- The code descends from the thesis-era implementation by Isaac Wasserman, the same lineage CLA grew out of.

| Folder | What it is |
|---|---|
| `flick-main/` | The original code, kept frozen as a reference. Its plain ViT classifier path is broken (it passes a `kernel_size` argument that `FLICKAttention` no longer accepts); the U-Net and SegFormer paths run. |
| `flick-experiments/` | The working fork. All ablations run here. |
| `flick-report/` | LaTeX write-ups: `main.tex` (the derivation, with diagrams) and `flick_vs_linear_attention.tex` (the rank-1 bug and its fix). |
| `RESULTS.md`, `EXPERIMENT_PLAN.md`, `BACKLOG.md` | Results write-up, experimental design and budget, idea backlog. |
| `PHASE0_STATUS.md`, `eta.sh` | Live status of the current sweep. |

The class names in `flick.py`:

| Class | Role |
|---|---|
| `FLICKAttention` | The attention layer. The computation is in `spatial_flick_attention`. |
| `FLICK_TransformerBlock`, `FLICKTransformer` | A pre-norm block with a convolutional feed-forward network, and a ViT-style classifier built from it. |
| `ExactLinearAttention` | Independent token-layout reference (`nn.Linear` + `einsum`), used to check that FLICK contains linear attention. |
| `SoftmaxAttention` | Softmax baseline. |

---

## 2. The core idea (shared with CLA)

On its native `(B, C, H, W)` grid, kernelized linear attention `φ(Q)(φ(K)ᵀV)` is a sequence of convolutions:

- the Q/K/V projections are 1×1 convolutions;
- the context `φ(K)ᵀV` is a global reduction of the per-pixel outer products `φ(K) ⊗ V`;
- that `d_q × d_v` matrix is then used as the **weight of a 1×1 convolution** applied to `φ(Q)`. The kernel is computed from the input, so this is a dynamic (input-conditioned) convolution.

This is the same observation that CLA's paper is built on. FLICK's stated next step is to stop fixing these kernels at 1×1: generalize the projection kernels and the spatial resolution of the summary, giving a family that runs from global linear attention to local dynamic convolution.

---

## 3. The FLICK operator, step by step

For one layer with input `X ∈ ℝ^{C×H×W}`, `h` heads, `q_dim = d_q`, `v_dim = d_v`:

1. **Projections.** `Q = q_net(X)`, `K = k_net(X)`, `V = v_net(X)`, each a `Conv2d` with its own kernel size, stride, padding and dilation.
2. **Feature map, per head.** The channels are split into heads first, then `φ` is applied to Q and K (this order was fixed on 2026-09-08; see §6).
3. **Optional K/V reduction to `R × R`** (`kv_reduction`), by one of three `kv_projection_mode`s:
   - `pool`: area-pool `φ(K)` and `V`;
   - `stride`: `k_net`/`v_net` become strided convolutions that output `R × R` directly;
   - `dilate`: as `stride`, but with the taps spread across the map.
4. **Sector summary.** The K/V grid is cut into `k × k` sectors (`k` = `kv_kernel_size`, written `d` in `RESULTS.md`), and each sector gets its own matrix:

   ```
   M(s,t) = mean over positions p in sector (s,t) of  φ(K)_p ⊗ V_p      ∈ ℝ^{(d_q/h) × (d_v/h)}
   ```

   With `k = 1` this is the linear-attention summary (averaged, not summed). It is computed with one gather and one `einsum`; the per-pixel field is never materialized.
5. **Optional clamp.** `M` is clamped to `±32/k²` (`kv_clamp`). On by default for the conv readout, off for the sector readout.
6. **Read-out**, one of two modes (`kv_readout`):
   - **Mode B, `"sector"`:** each query reads the summary of the sector it lies in, `O_p = φ(Q)_p · M(sector(p))`. This is regional linear attention, and with `k = 1` and no reduction it is exactly linear attention.
   - **Mode A, `"conv"`** (the original operator): the `k × k` grid of matrices is used as the weight of a `k × k` grouped convolution (`groups = B·h`) over `φ(Q)`. The sector index becomes a spatial offset: the summary of the top-left region multiplies the top-left neighbour of every query. This is an input-conditioned `k × k` convolution; it matches linear attention only at `k = 1`.
7. **Squeeze-excite bias** (`use_attention_bias`): `Linear(mean_{H,W}(X))` is added to the output.
8. **Head unification** (only if `num_heads > 1`): a `Conv2d(v_dim → embed_dim)`, 3×3 by default.
9. **Output normalization:** `layer_norm` over the whole `(C, H, W)` output, with no learned weights.

**Normalization.** FLICK has no per-query denominator `φ(q)ᵀ Σ φ(k)`. The summary is a mean over positions, and step 9 normalizes the output. Its `ExactLinearAttention` reference follows the same convention, so "exact linear attention" in this repo means this mean-normalized, LayerNorm-ed form, not the Katharopoulos normalization.

**Block** (`FLICK_TransformerBlock`): `x + FLICK(LN₁(x))`, then `LN₂`, then `+ FFN`. The FFN is `Conv2d → GELU → Conv2d`. Both LayerNorms are `nn.LayerNorm((embed_dim, H, W))` with learned weights, so a block is built for one fixed `internal_resolution`.

**Feature maps** (`phi_type`):

| `phi_type` | Definition | Notes |
|---|---|---|
| `relu_pow_norm` (default) | `relu(x)²`, rescaled by `‖relu(x)‖ / ‖relu(x)²‖` | FLatten-style "focused" map, but the norms are over the **whole tensor**, not per token. Its output grows like √(H·W), which caused the fp16 overflow at 128 px. |
| `relu_l2` | `relu(x)`, L2-normalized per token | Bounded; added 2026-08-31. Closer to what FLatten specifies. |
| `elu1` | `elu(x) + 1` | Katharopoulos et al. 2020 |
| `relu` | `relu(x)` | |
| `relu2` | `relu(x)²` | |
| `identity` | `x` | Control with no positivity constraint |

---

## 4. Sample code

The script below runs as-is from `flick-experiments/` and was checked against the current `flick.py`. The first configuration matches `ExactLinearAttention` with tied weights to 9.4e-16 (float64).

```python
import torch
from flick import FLICKAttention, ExactLinearAttention, FLICK_TransformerBlock

torch.manual_seed(0)
B, C, H, W = 2, 64, 16, 16
x = torch.randn(B, C, H, W)

# Every *_dilation_factor defaults to 1, which means dilation = internal_resolution[0]
# (a receptive field spanning the whole map). Set them to 0 for ordinary convolutions.
NO_DILATION = dict(
    query_projection_dilation_factor=0,
    key_projection_dilation_factor=0,
    value_projection_dilation_factor=0,
    kv_dilation_factor=0,
    head_unification_dilation_factor=0,
)
# 1x1 Q/K/V projections. The key/value paddings default to 1 (for 3x3 kernels),
# so they must be set to 0 here or the K/V maps grow by 2 pixels.
POINTWISE = dict(
    query_projection_kernel_size=1, key_projection_kernel_size=1, value_projection_kernel_size=1,
    query_projection_padding=0, key_projection_padding=0, value_projection_padding=0,
)
COMMON = dict(embed_dim=C, q_dim=C, v_dim=C, num_heads=4, internal_resolution=(H, W),
              **NO_DILATION, **POINTWISE)

# 1) The linear-attention corner: sector readout, one sector, no K/V reduction.
la = FLICKAttention(**COMMON, kv_readout="sector", kv_kernel_size=1, phi_type="relu_l2")

# 2) Regional linear attention: a 2x2 grid of summaries, each query reads its own region.
regional = FLICKAttention(**COMMON, kv_readout="sector", kv_kernel_size=2)

# 3) Conv readout (the original FLICK operator): the 3x3 grid of summaries is the
#    weight of a 3x3 grouped conv. kv_reduction=8 keeps 8x8 K/V positions, so each
#    summary is full rank; kv_reduction=3 (the default) makes each one rank-1.
conv_mode = FLICKAttention(**COMMON, kv_readout="conv", kv_kernel_size=3, kv_padding=1,
                           kv_reduction=8)

# 4) K/V reduced to 4x4 by a learned strided conv before one global summary.
strided = FLICKAttention(**COMMON, kv_readout="sector", kv_kernel_size=1,
                         kv_projection_mode="stride", kv_reduction=4)

# 5) Static control: same shape, but an ordinary learned conv instead of the
#    data-dependent kernel.
static = FLICKAttention(**COMMON, kv_kernel_size=3, kv_padding=1, use_adaptive_kv_kernel=False)

for m in [la, regional, conv_mode, strided, static]:
    m.eval()
    print(tuple(m(x).shape))  # (2, 64, 16, 16) for all five

# A full pre-norm block. kernel_size sets every projection's kernel at once.
block = FLICK_TransformerBlock(embed_dim=C, hidden_dim=2 * C, q_dim=C, v_dim=C, num_heads=4,
                               internal_resolution=(H, W), kernel_size=1,
                               kv_readout="sector", **NO_DILATION)
y = block(x)
```

`flick_examples.py` (attached alongside this README) is self-contained: it carries a copy of the FLICK layers from `flick.py`, unchanged, and needs only PyTorch. Its output:

```
linear-attention corner  out (2, 64, 16, 16)  params 53,568
regional d=2             out (2, 64, 16, 16)  params 53,568
conv readout d=3, R=8    out (2, 64, 16, 16)  params 53,568
strided K/V R=4          out (2, 64, 16, 16)  params 176,448
static 3x3 control       out (2, 64, 16, 16)  params 50,368
linear-attention corner vs ExactLinearAttention: max abs diff 9.4e-16
FLICK_TransformerBlock out (2, 64, 16, 16)
```

The experiment scripts expose the same configurations as flags, e.g. `python experiments/cub_unet_ablation.py --run-name my_run --kv-readout sector --kv-kernel-size 2 --phi-type relu_l2 --loss bce --warmup-epochs 5 --epochs 60`. Other flags: `--kv-reduction`, `--kv-projection-mode {pool,stride,dilate}`, `--static-kernel`, `--exact-linear-attention`, `--softmax-attention`, `--no-conv-bias`.

---

## 5. Configuration reference

### 5.1 Constructor arguments (`FLICKAttention`)

| Argument | Default | Meaning |
|---|---|---|
| `embed_dim` | 256 | Input/output channels |
| `q_dim`, `v_dim` | 512, 256 | Query/key width and value width (summed over heads) |
| `hidden_dim` | 512 | Stored only; used by the block's FFN |
| `num_heads` | 8 | Heads. With `num_heads = 1` there is no head-unification conv. |
| `internal_resolution` | (32, 32) | Grid size. Used to compute dilations and (in the block) LayerNorm shapes. |
| `query_/key_/value_projection_kernel_size` | 1 / 3 / 3 | Projection kernels |
| `*_projection_stride`, `*_projection_padding` | 1; 0 / 1 / 1 | Projection strides and paddings |
| `kv_kernel_size` | 3 | Sector count `k` per side (`d` in `RESULTS.md`) |
| `kv_padding`, `kv_stride` | 1, 1 | Padding and stride of the conv readout |
| `head_unification_kernel_size` / `_padding` / `_stride` | 3 / 1 / 1 | Head-merging conv |
| `*_dilation_factor` (5 of them) | 1 | Dilation = `int(internal_resolution[0] × factor)`; 0 means dilation 1 |
| `kv_readout` | `"conv"` | `"conv"` (mode A) or `"sector"` (mode B) |
| `kv_reduction` | `None` | K/V grid size `R` before the sectors. `None` means `R = k` for `"conv"` and no reduction for `"sector"`. Must be ≥ `k`. |
| `kv_projection_mode` | `"pool"` | How K/V reach `R`: `pool`, `stride` or `dilate` |
| `kv_clamp` | `None` | `±32/k²` clamp on `M`. `None` means on for `"conv"`, off for `"sector"`. |
| `phi_type` | `"relu_pow_norm"` | Feature map (§3) |
| `use_attention_bias` | True | Squeeze-excite bias |
| `use_conv_bias` | True | Bias on the projection and head-unification convs |
| `use_adaptive_kv_kernel` | True | False replaces the data-dependent kernel with a static learned `Conv2d` (control) |
| `dropout`, `block_index` | 0.0, 0 | Stored; not used in the attention forward pass |

The constructor defaults describe the original operator: conv readout, `k = 3`, `R = 3` (rank-1 summaries), clamp on, 3×3 K/V projections, `relu_pow_norm`. Run as-is they crash, because a dilation factor of 1 makes a 3×3 kernel span 33 pixels on a 16×16 grid. The CIFAR and CUB experiment scripts override them.

### 5.2 Named configurations

| Configuration | Settings | What it is |
|---|---|---|
| Linear-attention corner | `kv_readout="sector"`, `k=1`, no reduction, 1×1 projections | Exactly `ExactLinearAttention` (machine-checked) |
| Regional | `"sector"`, `k>1`, no reduction | Each region has its own summary; queries read only their own region |
| Regional, rank-1 | `"sector"`, `k>1`, `R=k` | One position per sector, so each `M(s,t)` is rank-1 |
| Conv readout, legacy | `"conv"`, `R=k` | The pre-2026-08-29 operator, bit-for-bit |
| Conv readout, full rank | `"conv"`, `R>k` | Mode A with the within-sector covariance kept |
| Strided / pooled / dilated K/V | `kv_projection_mode`, `kv_reduction=R` | Cheaper summary from an `R×R` K/V grid |
| Wider projections | `*_projection_kernel_size = 3` or 5 | Local context inside Q/K/V |
| Static control | `use_adaptive_kv_kernel=False` | Same receptive field, no data dependence |
| References | `ExactLinearAttention`, `SoftmaxAttention` | Token-layout linear and softmax attention |

---

## 6. Known issues and gotchas

1. **Dilation defaults.** Every `*_dilation_factor` defaults to 1, which sets the dilation to the grid size. Always pass 0 unless a global dilated kernel is intended; otherwise kernel size and dilation are confounded.
2. **Padding defaults.** `key_/value_projection_padding` default to 1. With 1×1 K/V projections this silently produces an `(H+2) × (W+2)` K/V map whose border is bias-only, and the sector readout still runs (checked).
3. **`relu_pow_norm` uses a global norm.** It is not FLatten's per-token norm, and its scale grows with resolution.
4. **fp16 overflow (fixed 2026-09-01).** Validation ran under fp16 autocast while training ran in fp32. Sector-readout values reached about 3–4×10⁴, close to fp16's 65,504 limit, and validation produced NaN. This voided all CUB results before v10. Validation now runs in fp32. In v11, intermediates still reach about 4×10⁴, so fp16 should be avoided for this operator.
5. **φ before the head split (fixed 2026-09-08).** For `relu_l2` with more than one head this broke the identity with linear attention (relative error 0.25).
6. **The rank-1 bug (fixed 2026-08-29).** The original code pooled `φ(K)` and `V` separately and then took their outer product. That drops `Cov(φ(K), V)` and makes the `k = 1` summary rank-1, so the layer acted like a squeeze-and-excite gate, not attention. All pre-fix runs were redone or dropped.
7. **Pooling bug (fixed 2026-08-26) and seed bug.** `sum_pool_to_resolution` used bilinear point sampling instead of an area mean, and `--seed` was ignored. 30 of 122 Phase-0 runs were dropped.
8. **CUB metric.** The `best_val_acc` column for CUB is 1 − MAE. Predicting all background scores 0.8753 on it, so it cannot rank models. Use `final5_iou` (mean foreground IoU over the last five epochs), as the v11 protocol specifies. `PHASE0_STATUS.md` still prints `best_val_acc`.

---

## 7. Initial results

### 7.1 Setup

- **CIFAR-10 classification:** FLICK ViT, `embed_dim=64`, 6 layers, 4 heads, patch 4 (8×8 grid) unless noted, batch 256, 60 epochs, lr 3e-4. Metric: best validation accuracy. Single seed (42) except §7.2. Single L40S GPU.
- **CUB-200 binary segmentation (v11):** `flick_unet`, 128 px, 60 epochs, batch 32, BCE loss, lr 5e-3 with cosine decay and 5-epoch warmup, 1 head, seed 42. Metric: `final5_iou`.

`RESULTS.md` treats about 1 point as the noise floor on CIFAR; on CUB, the gaps between identical operators are much larger (§7.4).

### 7.2 Does FLICK contain linear attention? (CIFAR-10)

| Run | Route | Accuracy |
|---|---|---|
| `linear_attn_cifar` | `ExactLinearAttention` | 0.5820 |
| `sector_d1` | FLICK, sector readout, `k=1` | 0.5826 |
| `convfull_d1` | FLICK, conv readout, `k=1`, `R=8` | 0.5842 |

| Seed | `sector_d1` | `linear_attn` | Gap |
|---|---|---|---|
| 42 | 0.5826 | 0.5820 | 0.06 pt |
| 1 | 0.5768 | 0.5870 | 1.02 pt |
| 2 | 0.5718 | 0.5739 | 0.21 pt |

The identity holds in the forward pass to 1e-16. Under training, the two agree within noise, though the seed-1 gap is unexplained.

### 7.3 CIFAR-10 ablations

**Sector count `k` (sector readout, no reduction):**

| `k` | 8×8 grid | 16×16 grid (0.734M params at every `k`) |
|---|---|---|
| 1 (= linear attention) | **0.5826** | 0.6173 |
| 2 | 0.5801 | **0.6258** |
| 3 | 0.5538 | – |
| 4 | 0.5501 | 0.5675 |
| 8 | 0.5362 | 0.5540 |
| 16 (per pixel) | – | 0.5536 |

Only one point beats linear attention: `k = 2` on the 16×16 grid, by 0.9 points at one seed, which is at the noise floor.

**Within-sector covariance (`R = None` vs rank-1 `R = k`):** `k=2`: 0.5801 vs 0.5769; `k=3`: 0.5538 vs 0.5710; `k=4`: 0.5501 vs 0.5547. Keeping the covariance did not help, and at `k = 3` it was 1.7 points worse.

**K/V reduction at `k = 2`, to 4×4:** none 0.5801 (0.427M), area pool 0.5858 (0.427M), learned strided conv **0.6000** (0.574M), learned dilated conv 0.5458 (0.574M).

**Readout at matched rank (`R = 8`):**

| `k` | Conv readout (A) | Sector readout (B) |
|---|---|---|
| 1 | 0.5842 | 0.5826 |
| 3 | 0.5843 | 0.5538 |
| 5 | 0.5654 | – |
| 7 | 0.5508 | – |

**Projection kernel (sector, `k = 3`):** 1×1 0.5538 (0.427M), **3×3 0.6757** (1.213M), 5×5 0.6563 (2.786M); softmax ViT 0.6356 (0.402M). This is the best Phase-0 result, but not parameter-matched.

**K/V projection mode and capacity:** unmatched, `stride` at `k = 3` led `pool` by 3.1 points (0.6061 vs 0.5755) at 2.7× the parameters. At matched parameters (`stride_k3_matched`, 0.444M) the lead is 1.2 points (0.5870).

**Feature map:**

| φ | sector `k=1` | sector `k=3` | conv `k=3` |
|---|---|---|---|
| `relu_pow_norm` (default) | 0.5826 | 0.5538 | 0.5755 |
| `elu1` | 0.5276 | 0.5545 | 0.5142 |
| `relu` | 0.5636 | 0.5876 | 0.5548 |
| `relu2` | 0.5940 | 0.5385 | 0.5697 |
| `identity` | **0.5959** | **0.5917** | 0.5690 |

No feature map at all (`identity`) did best under the sector readout; the ranking below it is unstable across `k`.

**Other:** removing the projection bias or the squeeze-excite bias costs 1–3 points at `k = 1`, within noise elsewhere; heads 1/4/8 give 0.5459/0.5538/0.5636; removing the clamp does not rescue large `k` (it slightly helps at `k = 3, 5`). Without patch pooling (32×32 grid), the conv readout gains 8.2 points (0.6576), the sector readout does not, and softmax ViT is still best (0.6887).

### 7.4 CUB-200 segmentation (v11, `final5_iou`)

| Run | Configuration | Params | IoU | Dice | Time |
|---|---|---|---|---|---|
| `cub11_conv2d_k3` | Static 3×3 conv control | 3.43M | **0.586** | 0.738 | 22 min |
| `cub11_d2` | Sector, `k=2` | 3.27M | 0.573 | 0.728 | 32 min |
| `cub11_flick_d1_relu` | Sector, `k=1`, `relu` | 3.27M | 0.562 | 0.719 | 29 min |
| `cub11_stride_r4_d1` | `k=1`, strided K/V, `R=4` | 5.57M | 0.534 | 0.696 | 34 min |
| `cub11_pool_r4_d1` | `k=1`, pooled K/V, `R=4` | 3.27M | 0.531 | 0.693 | 41 min |
| `cub11_stride_r8_d1` | `k=1`, strided K/V, `R=8` | 3.80M | 0.517 | 0.680 | 38 min |
| `cub11_d5` | Sector, `k=5` | 3.27M | 0.516 | 0.680 | 31 min |
| `cub11_flick_d1_rpn` | Sector, `k=1`, `relu_pow_norm` | 3.27M | 0.493 | 0.659 | 31 min |
| `cub11_conv2d_k1` | Static 1×1 conv control | 3.21M | 0.438 | 0.608 | 39 min |
| `cub11_la_l2` | `ExactLinearAttention`, `relu_l2` | 3.27M | 0.406 | 0.576 | 28 min |
| `cub11_la_relu` | `ExactLinearAttention`, `relu` | 3.27M | 0.366 | 0.534 | 26 min |
| `cub11_softmax` | Softmax attention | 3.27M | 0.365 | 0.533 | 311 min |
| `cub11_la_rpn` | `ExactLinearAttention`, `relu_pow_norm` | 3.27M | 0.317 | 0.481 | 29 min |
| `cub11_d3` | Sector, `k=3` | 3.27M | 0.133 | 0.235 | 31 min |
| `cub11_flick_d1_l2` | Sector, `k=1`, `relu_l2` | 3.27M | 0.108 | 0.194 | 30 min |
| `cub11_stride_r2_d1` | `k=1`, strided K/V, `R=2` | 12.65M | 0.000 | 0.000 | 33 min |

How to read this table:

- **Identical operators disagree by a lot.** Each `cub11_la_*` / `cub11_flick_d1_*` pair computes the same function, yet the IoUs are 0.317 vs 0.493 (`relu_pow_norm`), 0.406 vs 0.108 (`relu_l2`) and 0.366 vs 0.562 (`relu`). The setups differ only in the random initial weights (and GPU nondeterminism). At one seed, this sweep cannot separate configurations closer than about 0.2–0.3 IoU.
- **Three runs collapsed:** `cub11_flick_d1_l2` predicts almost no foreground (1.7%), `cub11_d3` predicts 60% foreground, and `cub11_stride_r2_d1` predicts none. Their best-epoch IoUs (0.35–0.37) show they trained before collapsing.
- **The static 3×3 convolution is the best run**, and softmax attention, at about 10× the training time, is in the lower half. Given the noise above, neither of these is established.

### 7.5 Takeaways from `RESULTS.md` (as of 2026-09-08)

1. The linear-attention identity is solid.
2. The one positive result for regional summaries is `k = 2` on the 16×16 CIFAR grid (+0.9 points, one seed).
3. The best absolute number comes from 3×3 Q/K/V projections (0.6757), not parameter-matched.
4. Capacity is the recurring confound: matched controls shrink effects toward noise.
5. Keeping the within-sector covariance did not help.
6. The default φ is not the best one under the corrected operator.
7. The `32/k²` clamp is not the cause of large-`k` degradation.

Open gaps listed there: multi-seed the 16×16 `k` sweep; a parameter-matched control for 3×3 projections; explain the seed-1 identity gap; rerun `sector_d3`; a static-vs-adaptive control for the classifier. The v11 sweep adds one more: multiple seeds for CUB.

---

## 8. FLICK and CLA side by side

| | CLA | FLICK |
|---|---|---|
| **Core claim** | Linear attention on a grid is a dynamic 1×1 convolution | Same |
| **Exact linear attention** | Default configuration | Sector readout, `k = 1`, no reduction, 1×1 projections |
| **Normalization** | Per-query denominator `φ(q)ᵀ Σ φ(k)` (ones channel), as in Katharopoulos et al. | No denominator: mean over positions, then LayerNorm over `(C, H, W)` |
| **Spatial variation of the context** | Optional block mixing (MHLA-style): each query block uses a learned, locality-initialized mix of all block summaries, so it still sees the whole input | Sector readout: each query reads only its own region (block mixing with the identity as mixing matrix) |
| **Input-conditioned `k × k` convolution** | None | Conv readout (mode A) |
| **K/V reduction** | `kv_stride` (strided conv) | `kv_reduction` by area pool, strided conv or dilated conv |
| **Projections** | Any odd kernel; 1×1 output projection | Separate kernel, stride and dilation for Q, K, V; heads merged by a 3×3 conv by default |
| **Extras** | Local depthwise branch (FLatten) | Squeeze-excite bias; clamp |
| **Feature maps** | elu+1, ReLU, softmax, focused (per token) | elu+1, ReLU, ReLU², identity, `relu_pow_norm` (global norm), `relu_l2` |
| **Implementations** | Batched matmul and grouped conv (`groups = B·h`) | `einsum` (sector readout) and grouped conv (`groups = B·h`, conv readout) |
| **Dimensions** | 1D, 2D, 3D; causal 1D | 2D only |
| **Input resolution** | Any (no shape-dependent parameters) | Fixed `internal_resolution` per block |
| **Experiments** | Segmentation: U-Net, SegFormer, FCN, PSPNet, DeepLabV3+ on CUB, Pets, VOC; diffusion: FCDiT on Imagenette; A100 speed benchmarks | CIFAR-10 ViT ablations; CUB U-Net; SegFormer hybrid |

---

## 9. Points to align on

1. **The paper's claim.** Both write-ups state the same central observation. Decide whether this is one paper or two, and if two, how the claims split. One natural split: CLA covers N-D, causal and fully convolutional Transformers; FLICK covers regional summaries and the conv-readout operator.
2. **Normalization.** Pick one convention (Katharopoulos denominator, or mean + LayerNorm), so that "exact linear attention" means the same function in both codebases.
3. **Regional summaries vs block mixing.** FLICK's sector readout is a special case of MHLA-style block mixing. Running both in one codebase would show whether the learned mixing matters.
4. **3×3 projections.** FLICK's strongest result. CLA supports it (`qkv_kernel_size`) but does not test it yet; worth adding, with a parameter-matched control.
5. **Seeds and metrics.** Single-seed differences on CUB are not interpretable. Agree on at least 3 seeds and on IoU/mIoU as the reported metric.
6. **Feature map.** FLICK found `identity` best and `elu1` worst on CIFAR; CLA defaults to `elu+1`.
7. **Precision.** FLICK's sector readout reaches about 4×10⁴ at 128 px, so it is unsafe in fp16. CLA runs its reduction and normalization in fp32 under autocast.

---

## 10. Speed (A100, 2026-12-31)

One layer, C = 256, 8 heads, batch 4, bf16, forward + backward, `FLICKAttentionNd` in the four configurations of the
DiT, segmentation and 3D runs. Full tables: README, "FLICK and CLA's dynamic kernel"; files in
`Module/benchmark_results/a100-torch-7-of-7_20261231_2241/`.

| Layer (2D) | 16² | 64² | 128² | 128², batch 16 | 128², inference | 256² |
|---|---|---|---|---|---|---|
| Softmax (SDPA) | 1.5 | 3.3 | 31.1 | 123 | 8.9 | 467 |
| CLA (grouped conv) | 2.7 | 3.3 | 9.2 | 28.7 | 4.8 | 34.6 |
| CLA, 3×3 dynamic kernel | 3.4 | 5.9 | 21.3 | 83.5 | 8.3 | 84.2 |
| FLICK, one summary | 3.2 | 6.9 | 29.9 | 51.1 | 14.6 | 118 |
| FLICK, 2×2 regions | 3.9 | 6.9 | 29.7 | 63.5 | 14.5 | 119 |
| FLICK, 3×3 conv readout, K/V at 8×8 | 3.9 | 6.4 | 25.7 | 44.9 | 12.0 | 99.6 |
| FLICK static 3×3 conv (control) | 1.4 | 5.0 | 20.8 | 27.7 | 10.3 | 81.9 |

- FLICK takes 2.2-3.4× CLA's time at large N, about SDPA's time at 128² and batch 4; it is clearly faster than SDPA
  only at batch 16 or 256². In bf16 inference it is slower than SDPA at 128².
- Even the single-summary configuration, which is plain linear attention, takes 2.6× CLA's time. Likely causes (not
  profiled): the squeeze-excite bias and the LayerNorm over all channels and positions.
- FLICK uses less memory than CLA (775 vs. 905 MiB at 128²) and much less than CLA's 3×3 dynamic kernel (2,194 MiB).
- The conv readout pools K/V to 8×8, so its cost does not grow with the kernel's offsets in 3D the way CLA's dynamic
  kernel does (3D, 16,384 positions: 44.4 ms vs. 55.0 ms and 788 vs. 5,656 MiB).

## 11. Open question from DiT

FLICK's 3×3 conv readout reached FID 36.5 in DiT-B/2 (run 22), level with softmax (36.3), while CLA's 3×3 dynamic
kernel reached 44.4 (run 19). Both compare positions over a 3×3 neighborhood. Differences that could explain the gap:
FLICK's normalization (mean over positions and a LayerNorm on the output instead of a per-query denominator), its
squeeze-excite bias, the K/V pooling to 8×8, and 7M more parameters. Run 23 (the static 3×3 conv, trained, not scored)
tells first whether the input-dependent kernel matters at all. Then port FLICK's normalization and bias to CLA one at
a time (README, "Next steps", item 9).

