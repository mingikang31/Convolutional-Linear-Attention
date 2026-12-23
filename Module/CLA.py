"""Convolutional Linear Attention (CLA).

Linear attention computed entirely with convolutions on channel-first tensors
(B, C, *spatial), so one layer covers sequences (B, C, N), images (B, C, H, W) and
videos/volumes (B, C, T, H, W) without reshaping to (B, N, C) tokens.

    Q, K, V = f_Q(X), f_K(X), f_V(X)          convolutional projections (pointwise by default)
    A       = phi(K)^T V   in R^{C_k x C_v}   context: einsum over all spatial positions
    Y       = PWConv(A, phi(Q))               A is used as the weight of a per-sample 1x1 conv
    Y       = Y / (phi(Q) . sum_j phi(K_j))   normaliser (Eq. 9); computed in the same conv
                                              by appending a ones-channel to V

This is exactly kernelised linear attention, O(N * C_k * C_v) instead of O(N^2 * C).
Multi-head = the dynamic conv is grouped: each head has its own (C_k/h x C_v/h) kernel.

Options beyond the paper's base formulation, all off by default:
  * qk_dim / v_dim:  channel width of the dynamic kernel ("kernel reduction"); cost scales
                     with qk_dim * v_dim / num_heads.
  * qkv_kernel_size: f_Q, f_K, f_V may be any convolution (Eq. 15); k > 1 adds locality and
                     implicit positional information.
  * kv_stride:       strided K/V projection. A sums over positions, so K/V need not share
                     Q's resolution; this cuts the cost of computing A by kv_stride^dims.
  * local_kernel_size: depthwise conv on V added to the output (FLatten-style local branch,
                     restores the rank/locality linear attention lacks).
  * num_blocks:      block-mixed context (Zhang et al. 2026, arXiv:2601.07832). The spatial
                     grid is split into blocks, each with its own local context A_b; each
                     query block uses a learned mixture of them. Makes the dynamic 1x1 kernel
                     spatially varying instead of global.
  * dynamic_kernel_size: K > 1 makes the dynamic kernel K x K instead of 1x1. Still exact linear
                     attention, but positions are compared by their K x K neighborhoods, which raises
                     the rank limit of the attention matrix from C_k/h to C_k/h * K^dims per head.
  * causal (dims=1): chunkwise causal linear attention for autoregressive models (GPT-2).
                     Under a causal mask A changes per position, so this path is *not* a
                     single dynamic conv.
"""

import torch
import torch.nn as nn

from .feature_maps import build_feature_map
from .functional import (
    CONV_ND,
    block_linear_attention,
    causal_linear_attention,
    linear_attention,
    locality_mixing_init,
    maybe_fp32,
    wide_linear_attention,
)


class ConvLinearAttention(nn.Module):
    """Multi-head Convolutional Linear Attention for 1D / 2D / 3D channel-first inputs.

    Args:
        dim:        input/output channels C.
        num_heads:  heads h; the dynamic conv kernel is block-diagonal with h blocks.
        dims:       number of spatial dims (1 = sequence, 2 = image, 3 = video/volume).
        qk_dim:     total query/key channels C_k (default: dim). Must divide by num_heads.
        v_dim:      total value channels C_v (default: dim). Must divide by num_heads.
        qkv_bias:   bias in the Q/K/V projections.
        feature_map: "elu" | "relu" | "softmax" | "focused" | "performer" or a FeatureMap instance.
        backend:    "einsum" (batched matmul; runs as torch.bmm) or "conv" (the literal
                    grouped-convolution form of paper Sec. 4.4). Numerically identical and
                    about equally fast.
        qkv_kernel_size: odd kernel size of the Q/K/V projection convs (1 = pointwise).
        kv_stride:  stride of the K/V projection (kernel = stride, like patch merging).
        kv_stride_type: "full" = one strided conv, with kv_stride^dims times the K/V parameters; "depthwise" = a strided
                    depthwise conv that starts as average pooling, then the usual pointwise K/V projection (almost
                    no extra parameters).
        local_kernel_size: if > 0, add a depthwise conv of V (odd size) to the output.
        num_blocks: int or per-dim tuple; enables block-mixed context (see module doc).
        dynamic_kernel_size: spatial size K of the dynamic kernel (1 = pointwise). Costs K^dims times more;
                    needs kv_stride == 1 and no num_blocks.
        causal:     causal masking (dims=1 only, pointwise projections only).
        chunk_size: chunk length for the causal algorithm.
        proj_drop:  dropout after the output projection.
        eps:        added to the normaliser.
        attn_fp32:  run the attention math in float32 even under autocast (recommended).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dims: int = 2,
        *,
        qk_dim: int | None = None,
        v_dim: int | None = None,
        qkv_bias: bool = False,
        feature_map="elu",
        backend: str = "einsum",
        qkv_kernel_size: int = 1,
        kv_stride: int = 1,
        kv_stride_type: str = "full",
        local_kernel_size: int = 0,
        num_blocks=None,
        dynamic_kernel_size: int = 1,
        causal: bool = False,
        chunk_size: int = 64,
        proj_drop: float = 0.0,
        eps: float = 1e-6,
        attn_fp32: bool = True,
    ):
        super().__init__()
        qk_dim = qk_dim or dim
        v_dim = v_dim or dim
        if dims not in CONV_ND:
            raise ValueError(f"dims must be 1, 2 or 3, got {dims}")
        if qk_dim % num_heads or v_dim % num_heads:
            raise ValueError(f"qk_dim ({qk_dim}) and v_dim ({v_dim}) must be divisible by num_heads ({num_heads})")
        if qkv_kernel_size % 2 == 0:
            raise ValueError("qkv_kernel_size must be odd so that Q keeps the input resolution")
        if local_kernel_size and (local_kernel_size % 2 == 0 or kv_stride != 1):
            raise ValueError("local_kernel_size must be odd and requires kv_stride == 1")
        if kv_stride_type not in ("full", "depthwise"):
            raise ValueError(f"kv_stride_type must be 'full' or 'depthwise', got {kv_stride_type!r}")
        if backend not in ("einsum", "conv"):
            raise ValueError(f"backend must be 'einsum' or 'conv', got {backend!r}")
        if dynamic_kernel_size < 1:
            raise ValueError("dynamic_kernel_size must be at least 1")
        if dynamic_kernel_size > 1 and (kv_stride != 1 or num_blocks or causal):
            raise ValueError("dynamic_kernel_size > 1 requires kv_stride=1, no num_blocks and causal=False")
        if causal:
            if dims != 1:
                raise ValueError("causal attention is only defined for dims=1 (sequences)")
            if qkv_kernel_size != 1 or kv_stride != 1 or local_kernel_size or num_blocks:
                raise ValueError(
                    "causal=True requires pointwise projections, kv_stride=1, no local branch "
                    "and no num_blocks: wider kernels would mix future positions into the past"
                )

        Conv = CONV_ND[dims]
        self.dim, self.dims, self.num_heads = dim, dims, num_heads
        self.qk_dim, self.v_dim = qk_dim, v_dim
        self.backend, self.causal, self.chunk_size = backend, causal, chunk_size
        self.eps, self.attn_fp32 = eps, attn_fp32
        self.dynamic_kernel_size = dynamic_kernel_size

        pad = qkv_kernel_size // 2
        self.q_proj = Conv(dim, qk_dim, qkv_kernel_size, padding=pad, bias=qkv_bias)
        self.kv_down = None
        if kv_stride > 1 and kv_stride_type == "depthwise":
            # skip_init: draws no random numbers, so the other weights start as they would without the stride
            self.kv_down = nn.utils.skip_init(Conv, dim, dim, kv_stride, stride=kv_stride, groups=dim, bias=False)
            nn.init.constant_(self.kv_down.weight, kv_stride ** -dims)
        if kv_stride > 1 and self.kv_down is None:
            self.kv_proj = Conv(dim, qk_dim + v_dim, kv_stride, stride=kv_stride, bias=qkv_bias)
        else:
            self.kv_proj = Conv(dim, qk_dim + v_dim, qkv_kernel_size, padding=pad, bias=qkv_bias)
        self.local = (
            Conv(v_dim, v_dim, local_kernel_size, padding=local_kernel_size // 2, groups=v_dim)
            if local_kernel_size else None
        )
        self.out_proj = Conv(v_dim, dim, 1)
        self.proj_drop = nn.Dropout(proj_drop)

        self.phi = build_feature_map(feature_map, num_heads, qk_dim // num_heads)
        if causal and not self.phi.pointwise:
            raise ValueError("this feature map normalises over positions and cannot be used causally")

        if num_blocks is None:
            self.block_grid = None
        else:
            grid = (num_blocks,) * dims if isinstance(num_blocks, int) else tuple(num_blocks)
            if len(grid) != dims:
                raise ValueError(f"num_blocks must have {dims} entries, got {grid}")
            self.block_grid = grid
            self.mixing = nn.Parameter(locality_mixing_init(grid))  # (M, M), shared across heads

    def _split_heads(self, x):
        return x.unflatten(1, (self.num_heads, -1))  # (B, h, d, *S)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, C, *S). context: optional (B, C, *S_ctx) for cross-attention (K, V from context)."""
        if x.dim() != self.dims + 2:
            raise ValueError(f"expected a (B, C, {self.dims} spatial dims) tensor, got shape {tuple(x.shape)}")
        if context is not None and self.causal:
            raise ValueError("cross-attention context is not supported with causal=True")
        q = self.q_proj(x)
        kv_in = x if context is None else context
        if self.kv_down is not None:
            kv_in = self.kv_down(kv_in)
        k, v = self.kv_proj(kv_in).split([self.qk_dim, self.v_dim], dim=1)

        with maybe_fp32(x, self.attn_fp32):
            dtype = q.dtype
            qh, kh, vh = (self._split_heads(t) for t in (q, k, v))
            if self.attn_fp32:
                qh, kh, vh = qh.float(), kh.float(), vh.float()
            spatial = tuple(range(3, qh.dim()))
            qh = self.phi(qh, "q", channel_dim=2, token_dims=spatial)
            kh = self.phi(kh, "k", channel_dim=2, token_dims=spatial)

            if self.causal:
                out = causal_linear_attention(qh, kh, vh, chunk_size=self.chunk_size, eps=self.eps)
            elif self.block_grid is not None:
                out = block_linear_attention(
                    qh, kh, vh, self.mixing.clamp(0.0, 1.0).to(qh.dtype), self.block_grid,
                    backend=self.backend, eps=self.eps,
                )
            elif self.dynamic_kernel_size > 1:
                out = wide_linear_attention(
                    qh, kh, vh, kernel_size=self.dynamic_kernel_size, backend=self.backend, eps=self.eps
                )
            else:
                out = linear_attention(qh, kh, vh, backend=self.backend, eps=self.eps)
            out = out.flatten(1, 2).to(dtype)  # (B, C_v, *S)

        if self.local is not None:
            if v.shape[2:] != out.shape[2:]:
                raise ValueError("local_kernel_size needs K/V at the query resolution (no differently-sized context)")
            out = out + self.local(v)
        return self.proj_drop(self.out_proj(out))

    def extra_repr(self):
        return (
            f"dims={self.dims}, heads={self.num_heads}, qk_dim={self.qk_dim}, v_dim={self.v_dim}, "
            f"phi={type(self.phi).__name__}, backend={self.backend}, causal={self.causal}, "
            f"blocks={self.block_grid}, dynamic_kernel={self.dynamic_kernel_size}"
        )


class CLA1d(ConvLinearAttention):
    """CLA for sequences (B, C, N). Supports causal=True for autoregressive models."""

    def __init__(self, dim, num_heads=8, **kwargs):
        super().__init__(dim, num_heads, dims=1, **kwargs)


class CLA2d(ConvLinearAttention):
    """CLA for images / feature maps (B, C, H, W)."""

    def __init__(self, dim, num_heads=8, **kwargs):
        super().__init__(dim, num_heads, dims=2, **kwargs)


class CLA3d(ConvLinearAttention):
    """CLA for videos / volumes (B, C, T, H, W)."""

    def __init__(self, dim, num_heads=8, **kwargs):
        super().__init__(dim, num_heads, dims=3, **kwargs)
