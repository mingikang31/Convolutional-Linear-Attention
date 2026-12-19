"""Softmax Multi-Head Attention baselines (O(N^2)).

* MultiHeadAttention:      tokens (B, N, C) with nn.Linear projections -- the standard
                           ViT / DiT / GPT-2 layer (timm-compatible constructor).
* ConvMultiHeadAttention:  channel-first (B, C, *spatial) with conv projections -- the same
                           "fully convolutional" interface as CLA, so swapping CLA <-> softmax
                           in an architecture changes nothing but the attention kernel.

Both use F.scaled_dot_product_attention by default (fused=True), which dispatches to FlashAttention /
memory-efficient kernels when available. fused=False computes standard softmax attention explicitly,
softmax(Q K^T / sqrt(d)) V with the full N x N matrix in memory (timm's non-fused path): the textbook
baseline for speed and memory, numerically the same layer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .functional import CONV_ND


def softmax_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, fused=True):
    """q: (B, h, N, d), k/v: (B, h, M, d). fused: F.scaled_dot_product_attention; otherwise the explicit
    N x M score matrix. attn_mask: bool (True = attend) or additive float, broadcastable to (B, h, N, M)."""
    if fused:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)
    scores = (q * q.shape[-1] ** -0.5) @ k.transpose(-2, -1)
    if is_causal:
        N, M = scores.shape[-2:]
        keep = torch.ones(N, M, dtype=torch.bool, device=q.device).tril(M - N)
        scores = scores.masked_fill(~keep, float("-inf"))
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else scores + attn_mask
    attn = scores.softmax(dim=-1)
    if dropout_p > 0:
        attn = F.dropout(attn, p=dropout_p)
    return attn @ v


class MultiHeadAttention(nn.Module):
    """Softmax attention on tokens (B, N, C).

    Args mirror timm's Attention: dim, num_heads, qkv_bias, attn_drop, proj_drop.
    causal=True applies an autoregressive mask (GPT-2).
    fused=False: explicit softmax attention (full N x N matrix) instead of SDPA.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        *,
        causal: bool = False,
        fused: bool = True,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.causal, self.attn_drop, self.fused = causal, attn_drop, fused
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: (B, N, C); context: optional (B, M, C) for cross-attention;
        attn_mask: optional bool (True = attend) or additive float mask broadcastable to (B, h, N, M)."""
        B, N, C = x.shape
        src = x if context is None else context
        q = self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(src).view(B, src.shape[1], 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = softmax_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=self.causal and attn_mask is None,
            fused=self.fused,
        )
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class ConvMultiHeadAttention(nn.Module):
    """Softmax attention on channel-first maps (B, C, *spatial) with convolutional projections.

    Args:
        dim, num_heads, dims: as in ConvLinearAttention.
        qkv_bias, attn_drop, proj_drop: as in MultiHeadAttention.
        qkv_kernel_size: odd kernel size of the Q/K/V projection convs.
        kv_stride: strided K/V projection (SegFormer-style spatial reduction); reduces the
                   N x N score matrix to N x N / kv_stride^dims.
        fused:     False = explicit softmax attention (full score matrix) instead of SDPA.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dims: int = 2,
        *,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qkv_kernel_size: int = 1,
        kv_stride: int = 1,
        fused: bool = True,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        if dims not in CONV_ND:
            raise ValueError(f"dims must be 1, 2 or 3, got {dims}")
        if qkv_kernel_size % 2 == 0:
            raise ValueError("qkv_kernel_size must be odd")
        Conv = CONV_ND[dims]
        self.dim, self.dims, self.num_heads, self.head_dim = dim, dims, num_heads, dim // num_heads
        self.attn_drop, self.fused = attn_drop, fused
        pad = qkv_kernel_size // 2
        self.q_proj = Conv(dim, dim, qkv_kernel_size, padding=pad, bias=qkv_bias)
        if kv_stride > 1:
            self.kv_proj = Conv(dim, 2 * dim, kv_stride, stride=kv_stride, bias=qkv_bias)
        else:
            self.kv_proj = Conv(dim, 2 * dim, qkv_kernel_size, padding=pad, bias=qkv_bias)
        self.out_proj = Conv(dim, dim, 1)
        self.proj_drop = nn.Dropout(proj_drop)

    def _tokens(self, x):  # (B, h*d, *S) -> (B, h, N, d)
        # Fused SDPA kernels need a unit-stride last dim; the transposed view would fall back to the N x N math kernel.
        return x.unflatten(1, (self.num_heads, self.head_dim)).flatten(3).transpose(-1, -2).contiguous()

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, C, *S); context: optional (B, C, *S_ctx) for cross-attention."""
        B, C, *spatial = x.shape
        q = self._tokens(self.q_proj(x))
        k, v = (self._tokens(t) for t in self.kv_proj(x if context is None else context).chunk(2, dim=1))
        out = softmax_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0, fused=self.fused)
        out = out.transpose(-1, -2).reshape(B, C, *spatial)
        return self.proj_drop(self.out_proj(out))
