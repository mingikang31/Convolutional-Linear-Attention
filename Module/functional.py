"""Shared math for the attention modules in this package.

Layout convention used by every function here ("channel-first, per head"):

    x : (B, heads, channels, *spatial)      spatial = (N,) | (H, W) | (T, H, W)

Token-layout modules (B, N, C) transpose into this layout, which is a free view.

Normalisation trick used throughout: a channel of ones is appended to V, so a single
product phi(K)^T [V, 1] yields both the numerator context (C_k x C_v) and the
normaliser sum_j phi(k_j) (its last column).  Applying it to phi(Q) gives
[numerator, denominator] in one pointwise convolution / matmul.
"""

from contextlib import contextmanager
from math import prod

import torch
import torch.nn as nn
import torch.nn.functional as F

CONV_ND = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}
F_CONV_ND = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}


@contextmanager
def maybe_fp32(x: torch.Tensor, enabled: bool):
    """Disable autocast so the attention math runs in float32.

    Linear attention sums phi(k) v^T over *all* N positions; in fp16/bf16 that sum and
    the division by the normaliser are the usual source of NaNs in mixed precision.
    """
    if not enabled:
        yield
        return
    with torch.autocast(device_type=x.device.type, enabled=False):
        yield


def append_ones(v: torch.Tensor) -> torch.Tensor:
    """(B, h, d, *S) -> (B, h, d + 1, *S) with a constant-one channel at the end."""
    ones = torch.ones_like(v[:, :, :1])
    return torch.cat([v, ones], dim=2)


def normalize(out: torch.Tensor, eps: float) -> torch.Tensor:
    """Split [numerator, denominator] along the channel dim and divide."""
    return out[:, :, :-1] / (out[:, :, -1:] + eps)


# ----------------------------------------------------------------------------------------
# Non-causal (global) linear attention -- paper Eqs. (12)-(13), (16)-(17), (19)-(20)
# ----------------------------------------------------------------------------------------

def context_matrix(k: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
    """A = phi(K)^T [V, 1], summed over every spatial position.

    k : (B, h, C_k, *S_kv)      already feature-mapped
    v1: (B, h, C_v + 1, *S_kv)  values with the ones channel appended
    returns (B, h, C_k, C_v + 1)

    `flatten(3)` on a contiguous channel-first tensor is a view, so this is the paper's
    "einsum over the spatial dimensions" with no data movement.
    """
    return torch.einsum("bhkn,bhvn->bhkv", k.flatten(3), v1.flatten(3))


def dynamic_pointwise_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Pointwise convolution with a *different* kernel for every group (paper Sec. 4.4).

    x     : (G, C_in, *S)
    weight: (G, C_in, C_out)     weight[g] is the 1x1 kernel for group g
    returns (G, C_out, *S)

    torch's conv applies one kernel to the whole batch, so the G groups (batch x heads
    [x blocks]) are folded into the channel axis of a single "image" and a grouped
    convolution with groups=G applies each group's own kernel.
    """
    G, c_in, *spatial = x.shape
    c_out = weight.shape[-1]
    nd = len(spatial)
    if nd not in F_CONV_ND:
        raise ValueError(f"conv backend supports 1-3 spatial dims, got {nd}")
    w = weight.transpose(1, 2).reshape(G * c_out, c_in, *([1] * nd))
    y = F_CONV_ND[nd](x.reshape(1, G * c_in, *spatial), w, groups=G)
    return y.view(G, c_out, *spatial)


def apply_context(q: torch.Tensor, A: torch.Tensor, backend: str) -> torch.Tensor:
    """PWConv(A, phi(Q)): treat A as the weights of a per-sample pointwise conv.

    q: (B, h, C_k, *S), A: (B, h, C_k, C_out) -> (B, h, C_out, *S)
    """
    B, h, c_k, *spatial = q.shape
    if backend == "einsum":
        out = torch.einsum("bhkv,bhkn->bhvn", A, q.flatten(3))
        return out.unflatten(3, spatial)
    if backend == "conv":
        out = dynamic_pointwise_conv(q.reshape(B * h, c_k, *spatial), A.reshape(B * h, c_k, -1))
        return out.view(B, h, -1, *spatial)
    raise ValueError(f"unknown backend {backend!r}; expected 'einsum' or 'conv'")


def pad_neighborhood(x: torch.Tensor, size: int) -> torch.Tensor:
    """Zero-pad the spatial dims of (B, h, d, *S) so that a window of `size` fits at every position.
    Odd sizes are centered; even sizes reach one position further forward (size 2 covers offsets 0 and +1)."""
    return F.pad(x, ((size - 1) // 2, size // 2) * (x.dim() - 3))


def unfold_neighborhood(x: torch.Tensor, size: int) -> torch.Tensor:
    """(B, h, d, *S) -> (B, h, d * size^dims, *S): every position gets the channels of its size^dims neighborhood."""
    nd = x.dim() - 3
    x = pad_neighborhood(x, size)
    for i in range(nd):
        x = x.unfold(3 + i, size, 1)                                     # (B, h, d, *S, size, ...)
    return x.movedim(tuple(range(-nd, 0)), tuple(range(3, 3 + nd))).flatten(2, 2 + nd)


def wide_linear_attention(q, k, v, *, kernel_size: int, backend: str = "einsum", eps: float = 1e-6) -> torch.Tensor:
    """Linear attention whose context is a K x K dynamic convolution kernel instead of a 1x1 one.

        A_delta = sum_j phi(k_{j + delta}) [v_j, 1]^T        one C_k x (C_v + 1) matrix per kernel offset delta
        Y_i     = sum_delta A_delta^T phi(q_{i + delta})     = Conv_KxK(phi(Q); A), then the usual normaliser

    Substituting A gives Y_i = sum_j [sum_delta phi(q_{i + delta})^T phi(k_{j + delta})] v_j: exact linear attention
    in which two positions are compared by their whole K x K neighborhoods. The kernel matrix can have rank
    C_k * K^dims instead of C_k, at K^dims times the cost and with no extra parameters. K = 1 is `linear_attention`.
    Neighbors outside the map count as zero. Shapes as in `linear_attention`, except that S_q and S_kv should have
    the same resolution, or the neighborhoods would not cover the same area.
    """
    A = context_matrix(unfold_neighborhood(k, kernel_size), append_ones(v))   # (B, h, C_k * K^nd, C_v + 1)
    if backend == "einsum":
        return normalize(apply_context(unfold_neighborhood(q, kernel_size), A, backend), eps)
    if backend != "conv":
        raise ValueError(f"unknown backend {backend!r}; expected 'einsum' or 'conv'")
    B, h, c_k, *spatial = q.shape
    nd, G, c_out = len(spatial), B * h, A.shape[-1]
    weight = A.transpose(-1, -2).reshape(G * c_out, c_k, *([kernel_size] * nd))
    x = pad_neighborhood(q, kernel_size)
    y = F_CONV_ND[nd](x.reshape(1, G * c_k, *x.shape[3:]), weight, groups=G)
    return normalize(y.view(B, h, c_out, *spatial), eps)


def linear_attention(q, k, v, *, backend: str = "einsum", eps: float = 1e-6) -> torch.Tensor:
    """Global (non-causal) linear attention in channel-first layout.

    q: (B, h, C_k, *S_q), k: (B, h, C_k, *S_kv), v: (B, h, C_v, *S_kv)  (q, k feature-mapped)
    S_q and S_kv may differ (strided K/V projections, cross-attention).
    returns (B, h, C_v, *S_q)
    """
    A = context_matrix(k, append_ones(v))
    return normalize(apply_context(q, A, backend), eps)


# ----------------------------------------------------------------------------------------
# Causal linear attention (1D only) -- chunkwise-parallel form
# ----------------------------------------------------------------------------------------

def causal_linear_attention(q, k, v, *, chunk_size: int = 64, eps: float = 1e-6) -> torch.Tensor:
    """Causal linear attention for sequences, O(N * (C * d + d^2)) time.

    q, k: (B, h, d_k, N) feature-mapped; v: (B, h, d_v, N). Returns (B, h, d_v, N).

    Under a causal mask the context A_i = sum_{j<=i} phi(k_j) v_j^T differs per position,
    so this is *not* a single dynamic pointwise conv. The sequence is split into chunks:
    within a chunk a masked (C x C) product is used, across chunks the running prefix of
    per-chunk context matrices is used.
    """
    B, h, d_k, N = q.shape
    C = chunk_size
    pad = (-N) % C
    v1 = append_ones(v)
    qt, kt, vt = (t.transpose(-1, -2) for t in (q, k, v1))  # (B, h, N, d)
    if pad:  # zero keys/values contribute nothing; padded queries are dropped below
        qt, kt, vt = (F.pad(t, (0, 0, 0, pad)) for t in (qt, kt, vt))
    n = (N + pad) // C
    qt, kt, vt = (t.reshape(B, h, n, C, t.shape[-1]) for t in (qt, kt, vt))

    mask = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    scores = (qt @ kt.transpose(-1, -2)).masked_fill(~mask, 0.0)  # (B, h, n, C, C)
    intra = scores @ vt                                           # (B, h, n, C, d_v+1)

    kv = kt.transpose(-1, -2) @ vt                                # (B, h, n, d_k, d_v+1)
    prefix = kv.cumsum(dim=2) - kv                                # exclusive prefix sum
    inter = qt @ prefix                                           # (B, h, n, C, d_v+1)

    out = (intra + inter).reshape(B, h, n * C, -1)[:, :, :N]
    return normalize(out.transpose(-1, -2), eps)


# ----------------------------------------------------------------------------------------
# Block-mixed linear attention (optional; Zhang et al. 2026, arXiv:2601.07832)
# ----------------------------------------------------------------------------------------

def to_blocks(x: torch.Tensor, grid) -> torch.Tensor:
    """(B, h, d, *S) -> (B, h, d, M, *S_b): split the spatial grid into M = prod(grid) blocks."""
    B, h, d, *spatial = x.shape
    nd = len(spatial)
    for s, g in zip(spatial, grid):
        if s % g:
            raise ValueError(f"spatial size {tuple(spatial)} is not divisible by block grid {tuple(grid)}")
    block = [s // g for s, g in zip(spatial, grid)]
    shape = [B, h, d] + [v for g, b in zip(grid, block) for v in (g, b)]
    perm = [0, 1, 2] + [3 + 2 * i for i in range(nd)] + [4 + 2 * i for i in range(nd)]
    return x.reshape(shape).permute(perm).reshape(B, h, d, prod(grid), *block)


def from_blocks(x: torch.Tensor, grid) -> torch.Tensor:
    """Inverse of `to_blocks`: (B, h, d, M, *S_b) -> (B, h, d, *S)."""
    B, h, d, _, *block = x.shape
    nd = len(block)
    x = x.reshape(B, h, d, *grid, *block)
    perm = [0, 1, 2] + [v for i in range(nd) for v in (3 + i, 3 + nd + i)]
    return x.permute(perm).reshape(B, h, d, *[g * b for g, b in zip(grid, block)])


def locality_mixing_init(grid) -> torch.Tensor:
    """Locality-biased init of the (M x M) mixing matrix: m_ij ∝ 1 - dist(i,j) / max_k dist(i,k)."""
    M = prod(grid)
    if M == 1:
        return torch.ones(1, 1)
    axes = [torch.arange(g, dtype=torch.float32) for g in grid]
    coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(M, -1)
    dist = torch.cdist(coords, coords)
    m = 1.0 - dist / dist.max(dim=1, keepdim=True).values
    return m / m.sum(dim=1, keepdim=True)


def block_linear_attention(q, k, v, mixing, grid, *, backend="einsum", eps=1e-6) -> torch.Tensor:
    """Linear attention where each query block sees its own mixture of block-local contexts.

    Each block b gets a local context A_b = phi(K_b)^T [V_b, 1]; query block i uses
    sum_b mixing[i, b] * A_b. In conv terms the dynamic pointwise kernel is no longer
    global but piecewise-constant over the spatial grid (a dynamic, locally-connected
    1x1 conv). With grid = (1, ..., 1) this reduces exactly to `linear_attention`.

    mixing: (M, M) non-negative. q/k/v as in `linear_attention`; the same grid is laid
    over the query map and the key/value map (they may have different sizes).
    """
    qb = to_blocks(q, grid)                        # (B, h, C_k, M, *S_qb)
    kb = to_blocks(k, grid).flatten(4)             # (B, h, C_k, M, n_kv)
    vb = to_blocks(append_ones(v), grid).flatten(4)
    A_local = torch.einsum("bhkmn,bhvmn->bhmkv", kb, vb)          # (B, h, M, C_k, C_v+1)
    A_mixed = torch.einsum("ij,bhjkv->bhikv", mixing, A_local)    # (B, h, M, C_k, C_v+1)

    B, h, c_k, M, *block = qb.shape
    if backend == "einsum":
        out = torch.einsum("bhmkv,bhkmn->bhvmn", A_mixed, qb.flatten(4)).unflatten(4, block)
    elif backend == "conv":
        x = qb.movedim(3, 2).reshape(B * h * M, c_k, *block)
        out = dynamic_pointwise_conv(x, A_mixed.reshape(B * h * M, c_k, -1))
        out = out.view(B, h, M, -1, *block).movedim(2, 3)
    else:
        raise ValueError(f"unknown backend {backend!r}; expected 'einsum' or 'conv'")
    return normalize(from_blocks(out, grid), eps)
