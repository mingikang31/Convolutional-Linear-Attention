"""Multi-Head Linear Attention (MHLA) on token sequences (B, N, C).

Standard kernelised linear attention (Katharopoulos et al. 2020, arXiv:2006.16236):

    out_i = phi(q_i)^T (sum_j phi(k_j) v_j^T) / (phi(q_i)^T sum_j phi(k_j))

with nn.Linear projections, i.e. the "flattened tokens" formulation that CLA is compared
against. With identical weights, CLA1d/CLA2d/CLA3d produce the same output as this module
applied to the flattened tokens (verified in test_attention.py).

The constructor mirrors timm's `Attention(dim, num_heads, qkv_bias, proj_drop)` so it can
replace the attention in DiT / ViT blocks directly; `causal=True` gives a GPT-2 style
autoregressive layer (chunkwise-parallel, linear in N).
"""

import torch
import torch.nn as nn

from .feature_maps import build_feature_map
from .functional import causal_linear_attention, linear_attention, maybe_fp32


class MultiHeadLinearAttention(nn.Module):
    """Args:
        dim:         embedding dim C.
        num_heads:   number of heads.
        qkv_bias:    bias in the fused QKV projection.
        proj_drop:   dropout after the output projection.
        feature_map: "elu" | "relu" | "softmax" | "focused" | "performer" or a FeatureMap instance.
        causal:      autoregressive masking (chunkwise algorithm).
        chunk_size:  chunk length for the causal algorithm.
        eps:         added to the normaliser.
        attn_fp32:   run the attention math in float32 even under autocast (recommended).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_drop: float = 0.0,
        *,
        feature_map="elu",
        causal: bool = False,
        chunk_size: int = 64,
        eps: float = 1e-6,
        attn_fp32: bool = True,
    ):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.causal, self.chunk_size, self.eps, self.attn_fp32 = causal, chunk_size, eps, attn_fp32

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.phi = build_feature_map(feature_map, num_heads, self.head_dim)
        if causal and not self.phi.pointwise:
            raise ValueError("this feature map normalises over positions and cannot be used causally")

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, N, C). key_padding_mask: optional (B, N) bool, True = real token, False = padding."""
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim).unbind(dim=2)  # (B, N, h, d)

        with maybe_fp32(x, self.attn_fp32):
            dtype = q.dtype
            # channel-first per-head layout (B, h, d, N); a view, no copy
            q, k, v = (t.permute(0, 2, 3, 1) for t in (q, k, v))
            if self.attn_fp32:
                q, k, v = q.float(), k.float(), v.float()
            q = self.phi(q, "q", channel_dim=2, token_dims=(3,))
            k = self.phi(k, "k", channel_dim=2, token_dims=(3,))
            if key_padding_mask is not None:  # padded keys drop out of numerator and normaliser
                k = k * key_padding_mask[:, None, None, :].to(k.dtype)

            if self.causal:
                out = causal_linear_attention(q, k, v, chunk_size=self.chunk_size, eps=self.eps)
            else:
                out = linear_attention(q, k, v, eps=self.eps)
            out = out.permute(0, 3, 1, 2).reshape(B, N, C).to(dtype)

        return self.proj_drop(self.proj(out))
