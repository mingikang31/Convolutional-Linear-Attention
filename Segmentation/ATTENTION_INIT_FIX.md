# Attention init fix: instructions for other sessions

Written 2026-12-23 in the segmentation session. Read this if you train models that compare CLA with softmax, MHLA, KVT or ConvNN attention.

## The short version

- **Problem:** CLA uses 1×1 convs for its Q/K/V/output projections, while MHLA uses `nn.Linear`. A model's init code can treat the two differently, so the attention types start from different weight scales and the comparison is unfair.
- **Fix:** after the model's own init, re-initialize the attention projections the same way for every attention type.
- **Where:** in the model code. The layers in `Module/` are correct and should not change.
- **Effect in SegFormer-B1 (CLA, only the init changed):** VOC 17.3 → 24.9 mIoU, Pets 91.8 → 93.4, CUB 90.1 → 91.1.

| Code | Affected? | What to do |
|---|---|---|
| `Segmentation/` | Yes, SegFormer strongly | Already fixed, rerun in progress. **Do not edit or pull there on this node while it runs** |
| `Diffusion/DiT/models.py` (DiT) | Yes, mildly | Recipe B, then retrain CLA and ConvNN runs |
| `Diffusion/DiT/models_fcdit.py` (FCDiT) | Only when compared with DiT | Recipe B, then retrain if you make that comparison |
| `3D-problems/` | No: the scales already match | Nothing |
| Anything else | Check | Use `print_attention_std` below |

The fix is not committed yet, so it does not arrive with `git pull`. The code below is all you need.

## Why it happens

Weight std for `C` channels:

| Init | MHLA `qkv` (one Linear, C → 3C) | CLA `q_proj` (C → C) | CLA `kv_proj` (C → 2C) | Match? |
|---|---|---|---|---|
| PyTorch default (U-Net, 3D models) | 1/√(3C) | 1/√(3C) | 1/√(3C) | Yes |
| Xavier (DiT) | √(1/2C) | √(1/C), 1.41× larger | √(2/3C), 1.15× larger | **No** |
| SegFormer `_init_weights` (convs only, fan-out) | 1/√(3C), left at the default | √(2/C), 2.4× larger | √(1/C), 1.7× larger | **No** |

- **SegFormer:** the init loop handled `Conv2d` but not `nn.Linear`.
- **DiT:** the loop handles both, but Xavier depends on the output size. One fused `qkv` layer therefore gets smaller weights than separate `q` and `kv` layers.

Measured std, before the fix:

| Model | MHLA | CLA `q_proj` | CLA `kv_proj` |
|---|---|---|---|
| SegFormer-B1, stage 1 (C = 64) | 0.072 | 0.179 | 0.125 |
| SegFormer-B1, stage 4 (C = 512) | 0.026 | 0.063 | 0.044 |
| DiT-S (C = 384) | 0.036 | 0.051 | 0.042 |
| 3D transformer block (C = 256) | 0.036 | 0.036 | 0.036 |

## The code

```python
import math
import torch.nn as nn

POINTWISE = (nn.Conv1d, nn.Conv2d, nn.Conv3d)


def _projections(attn):
    """The attention's projections: every nn.Linear and every ungrouped conv with kernel size 1."""
    for m in attn.modules():
        if isinstance(m, nn.Linear) or (isinstance(m, POINTWISE) and m.groups == 1 and set(m.kernel_size) == {1}):
            yield m


def init_attention_trunc_normal(attn, std=0.02):
    """Recipe A: every projection ~ truncated normal, zero bias."""
    for m in _projections(attn):
        nn.init.trunc_normal_(m.weight, std=std)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def init_attention_like_fused_qkv(attn, dim):
    """Recipe B: Q, K and V as if they were one Xavier-initialized nn.Linear(dim, 3 * dim). For models whose softmax
    baseline has a fused qkv layer. The output projection must keep the model's own Xavier init."""
    bound = math.sqrt(6.0 / (dim + 3 * dim))
    for name, m in attn.named_modules():
        if name.split(".")[-1] in ("q", "kv", "qkv", "q_proj", "kv_proj", "W_q", "W_k", "W_v"):
            nn.init.uniform_(m.weight, -bound, bound)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def print_attention_std(attn):
    for name, p in attn.named_parameters():
        if p.dim() > 1:
            print(f"  {name:28s} {str(tuple(p.shape)):24s} std {p.std().item():.4f}")
```

Which recipe:
- **A, truncated normal (std 0.02):** the ViT and SegFormer standard. Used in `Segmentation/`. It changes every attention type, so **every** run must be retrained.
- **B, match the fused `qkv`:** for DiT. It keeps the distribution of the original softmax baseline (and of MHLA and KVT), so those runs stay valid and only the others need retraining.

Do not mix recipes within one comparison.

## Applying it

### DiT and FCDiT (recipe B)

Add the helper code to the model file, or import it. Then add this at the **end** of `initialize_weights()` in both `DiT` and `FCDiT`:

```python
        for block in self.blocks:
            init_attention_like_fused_qkv(block.attn, block.attn_dim)
```

and store the width in `DiTBlock.__init__` and `FCDiTBlock.__init__`:

```python
        self.attn_dim = hidden_size
```

Expected std for DiT-S after the fix: 0.036 for all Q/K/V weights and 0.051 for the output projection, for every attention type.

| Runs | Retrain? |
|---|---|
| DiT with `mha`, `mhla`, `kvt` | No, same distribution as before |
| DiT with `cla`, `convnn`, `convnn-sampled`, `convnn-fast` | **Yes** |
| FCDiT with `cla`, `mha` | Only to compare them with DiT. Both have the same layers, so CLA vs. softmax inside FCDiT is already fair |

The size of the effect in DiT is **unknown**. The mismatch is smaller than in SegFormer (at most 1.4× instead of 2.4×). Test one small model (such as DiT-S with CLA, old vs. new init, same seed) before retraining everything.

### 3D models

No change needed: `unetr`, `stt` and `unet3d` keep PyTorch's default init, which gives every attention type the same scale.

### Segmentation (already done, for reference)

- `models/blocks.py`: `init_attention_projections` is recipe A.
- `models/__init__.py`: option `--attn-same-init`, on by default. `--no-attn-same-init` gives the old model.
- `models/segformer.py`: also adds a **LayerNorm** after the strided conv that shrinks K/V for softmax (`ReducedAttention2d`), as in the original SegFormer. This is a separate fix for softmax. You need it only if your softmax attention also uses a strided K/V reduction in a SegFormer-style model.

## Checklist

1. Run `print_attention_std(model.blocks[0].attn)` for each attention type **before** the change. If the Q/K/V numbers already match, stop: there is nothing to fix.
2. Call the fix **after** the model's own init (`self.apply(...)`), or it will be overwritten.
3. Print the std again. Q/K/V must match across attention types, and so must the output projection.
4. Put the fix behind an option so the old runs stay reproducible, and record it in the run's saved arguments.
5. Write new runs to **new** folders (segmentation uses the suffix `_sameinit`). Do not overwrite the old results.
6. Keep epochs, learning rate, batch size and seed unchanged, so only the init differs.
7. Do not resume old checkpoints: training must start from scratch. Evaluating old checkpoints still works, because the init recipes do not change the architecture. (SegFormer's LayerNorm does.)

## Limits

- **Only pointwise projections are covered.** With `kv_stride > 1` or `qkv_kernel_size > 1`, CLA's wider convs are skipped by recipe A and keep the model's own init. In SegFormer this affects `segformer_b1_cla_kv2`: its `kv_proj` std is 0.063 in stage 1 and 0.022 in stage 4, not 0.02. Treat that configuration's result with care.
- Recipe B selects layers by name (`q`, `kv`, `qkv`, `q_proj`, `kv_proj`, `W_q`, `W_k`, `W_v`). Add yours if they differ. It also overwrites wider kernels, so do not use it with `kv_stride > 1` or `qkv_kernel_size > 1`.
- ConvNN's extra convolution, CLA's local branch, and the learned feature-map and block-mixing parameters keep their own init.

## What we saw in SegFormer

Test mIoU (%), old → new, one seed each:

| Size | Dataset | Softmax* | MHLA | CLA |
|---|---|---|---|---|
| B0 | CUB | 85.5 → 89.8 | 89.3 → 89.2 | 88.4 → 89.4 |
| B0 | Pets | 83.5 → 92.5 | 92.1 → 91.8 | 89.9 → 92.1 |
| B0 | VOC | 10.4 → 21.2 | 21.7 → 22.0 | 15.8 → 21.5 |
| B1 | CUB | 74.8 → 90.5 | 91.0 → 91.0 | 90.1 → 91.1 |
| B1 | Pets | 79.6 → 93.4 | 93.9 → 93.8 | 91.8 → 93.4 |
| B1 | VOC | 4.7 → 24.0 | 22.8 → 23.0 | 17.3 → 24.9 |
| B2 | CUB | 75.2 → 90.6 | 91.6 → 91.5 | 91.1 → 91.6 |
| B2 | Pets | 82.1 → 93.7 | 94.4 → 94.1 | 92.8 → 94.1 |
| B2 | VOC | 5.3 → 24.4 | 23.7 → 25.5 | 19.1 → 25.9 |

\* Softmax got the init fix and the LayerNorm together, so its gain cannot be credited to the init alone.

CLA and MHLA compute the same attention, so a large gap between them is a warning sign: check the init first. More background is in `SAMEINIT_NOTES.md`.
