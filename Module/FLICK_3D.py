"""FLICK with 3D operations: FLICKAttention3D on (B, C, T|D, H, W) volumes. Module/FLICK.py is 2D only.

Covers the configurations of the diffusion runs (Diffusion/DiT/experiments/20-23, TokenFLICK in
Diffusion/DiT/models.py): pointwise Q/K/V and head projections. The code is written for n = 1, 2 or 3 spatial dims, so
that the 2D case can be checked against the original and divided space-time attention (2D + 1D) works.

readout "sector": k regions per axis, each query reads the summary mean(phi(K) V^T) of its own region
                  (k = 1: one global summary, linear attention)
        "conv":   the k^n summaries are the weight of a k^n grouped conv on phi(Q) (k odd): FLICK's original operator
        "static": control, a learned k^n grouped conv on phi(Q); no K, V or squeeze-excite bias
reduction: area-pool phi(K) and V to this many positions per axis first; axes that are already shorter stay as they
           are (Moving MNIST has only 5 time positions). 0 = none for "sector", k for "conv" (rank-1 summaries).

What the third axis changes: k^n regions / kernel positions instead of k^2, and FLICK's clamp on the summaries of the
conv readout, 32 / k^2, becomes 32 / k^n (32 / number of kernel positions). With 2D input and the same weights this is
the same function as Module.FLICK.FLICKAttention (parameter names are the same too).
The attention math runs in float32 under autocast, like CLA and MHLA here (FLICK overflows in fp16, see its notes).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .FLICK import PHI_FNS
from .functional import CONV_ND, F_CONV_ND, maybe_fp32

READOUTS = ("sector", "conv", "static")
_REGIONS = {}


def regions(shape, k, device):
    """Cut a grid into k contiguous regions per axis, like FLICK's _sector_gather. Returns
        index    (k^n, longest region) positions of each region; short regions are filled with position N (a zero)
        counts   (k^n,) positions per region
        inverse  (N,) where each position sits in the flattened index"""
    key = (tuple(shape), k, str(device))
    if key not in _REGIONS:
        if min(shape) < k:
            raise ValueError(f"FLICK: cannot cut the grid {tuple(shape)} into {k} regions per axis")
        region = torch.zeros((), dtype=torch.long)
        for s in shape:
            region = region.unsqueeze(-1) * k + (torch.arange(s) * k) // s
        region, n = region.reshape(-1), math.prod(shape)
        counts = torch.bincount(region, minlength=k ** len(shape))
        index = torch.full((len(counts), int(counts.max())), n)
        for r in range(len(counts)):
            index[r, :counts[r]] = (region == r).nonzero().squeeze(1)
        flat = index.reshape(-1)
        inverse = torch.empty(n, dtype=torch.long)
        slots = (flat < n).nonzero().squeeze(1)
        inverse[flat[slots]] = slots
        _REGIONS[key] = tuple(t.to(device) for t in (index, counts, inverse))
    return _REGIONS[key]


def by_region(x, index):
    """(G, C, N) -> (G, C, regions, longest region), zero-filled."""
    return F.pad(x, (0, 1)).index_select(2, index.reshape(-1)).reshape(*x.shape[:2], *index.shape)


class FLICKAttentionNd(nn.Module):
    """FLICK attention on (B, C, *S) with `dims` spatial dims."""
    def __init__(self, dim, num_heads, dims, readout="sector", k=1, reduction=0, phi="elu1"):
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"FLICK readout must be one of {READOUTS}, got {readout!r}")
        if readout != "sector" and k % 2 == 0:
            raise ValueError(f"FLICK readout {readout!r} needs an odd k to keep the resolution, got {k}")
        if readout == "static" and reduction:
            raise ValueError("FLICK readout 'static' has no K/V to reduce")
        if reduction and reduction < k:
            raise ValueError(f"FLICK reduction {reduction} must be at least k = {k}")
        if dim % num_heads:
            raise ValueError(f"dim {dim} is not divisible by {num_heads} heads")
        self.num_heads, self.dims, self.readout, self.k = num_heads, dims, readout, k
        self.reduction = reduction or (k if readout == "conv" else 0)
        self.phi = PHI_FNS[phi]
        conv = CONV_ND[dims]
        if readout == "static":
            self.static_kv_conv = conv(dim, dim, k, padding=k // 2, groups=num_heads)
        self.q_net = conv(dim, dim, 1)
        if readout != "static":
            self.k_net = conv(dim, dim, 1)
            self.v_net = conv(dim, dim, 1)
            self.bias_net = nn.Linear(dim, dim)       # squeeze-excite bias
        if num_heads > 1:
            self.head_unification = conv(dim, dim, 1)

    def heads(self, x):
        """(B, C, *S) -> (B * heads, C / heads, *S)"""
        return x.reshape(x.shape[0] * self.num_heads, -1, *x.shape[2:])

    def summaries(self, k, v):
        """Mean of phi(K) V^T over each region: (G, k^n, C / heads, C / heads)."""
        if self.k == 1:
            return torch.einsum("bin,bjn->bij", k.flatten(2), v.flatten(2)).unsqueeze(1) / math.prod(k.shape[2:])
        index, counts, _ = regions(k.shape[2:], self.k, k.device)
        m = torch.einsum("bisn,bjsn->bsij", by_region(k.flatten(2), index), by_region(v.flatten(2), index))
        return m / counts.view(1, -1, 1, 1)

    def adaptive(self, q, k, v):
        q, k, v = self.phi(self.heads(q), 1), self.phi(self.heads(k), 1), self.heads(v)
        if self.reduction:
            grid = tuple(min(self.reduction, s) for s in k.shape[2:])
            if grid != tuple(k.shape[2:]):
                k, v = F.interpolate(k, grid, mode="area"), F.interpolate(v, grid, mode="area")
        m = self.summaries(k, v)
        G, C, *S = q.shape
        if self.readout == "conv":
            limit = 32 / self.k ** self.dims
            m = m.clamp(-limit, limit).permute(0, 3, 2, 1).reshape(G * C, C, *[self.k] * self.dims)
            return F_CONV_ND[self.dims](q.reshape(1, G * C, *S), m, padding=self.k // 2, groups=G).reshape(G, C, *S)
        if self.k == 1:
            return torch.einsum("bij,bin->bjn", m[:, 0], q.flatten(2)).reshape(G, C, *S)
        index, _, inverse = regions(S, self.k, q.device)
        out = torch.einsum("bsij,bisn->bjsn", m, by_region(q.flatten(2), index))
        return out.flatten(2).index_select(2, inverse).reshape(G, C, *S)

    def forward(self, x):
        q = self.q_net(x)
        if self.readout == "static":
            out = self.static_kv_conv(self.phi(q, 1))
        else:
            k, v = self.k_net(x), self.v_net(x)
            with maybe_fp32(x, True):
                out = self.adaptive(*(t if t.dtype == torch.float64 else t.float() for t in (q, k, v))).reshape(x.shape)
            bias = self.bias_net(x.mean(dim=tuple(range(2, x.ndim))))
            out = out + bias.view(*bias.shape, *[1] * self.dims)
        if self.num_heads > 1:
            out = self.head_unification(out)
        return F.layer_norm(out, out.shape[1:])       # over channels and positions, no learned weights


class FLICKAttention3D(FLICKAttentionNd):
    """FLICK attention on (B, C, T, H, W) volumes."""
    def __init__(self, dim, num_heads, readout="sector", k=1, reduction=0, phi="elu1"):
        super().__init__(dim, num_heads, 3, readout, k, reduction, phi)


__all__ = ["READOUTS", "FLICKAttention3D", "FLICKAttentionNd", "regions"]
