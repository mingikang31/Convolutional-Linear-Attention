"""Building blocks shared by the segmentation models, including the interchangeable attention.

Every model takes an AttentionConfig. Its `attention` field selects the layer:
    none            no attention (the classic CNN)
    mha             softmax multi-head attention with conv projections (Module.ConvMultiHeadAttention)
    cla             convolutional linear attention (Module.CLA2d), channel-first, no flattening
  on flattened tokens (Module/factory.py):
    mhla            multi-head linear attention, nn.Linear projections
    kvt             top-k softmax attention (KVT)
    convnn          ConvNN attention: top-k neighbors per query, then a convolution over them
    convnn-sampled  ConvNN over a sampled subset of keys
    convnn-fast     ConvNN with fused Triton kernels (needs triton and a CUDA GPU)
kvt and the convnn layers build the full N x N score matrix: use them at low-resolution feature maps.
"""

from dataclasses import dataclass

import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath

from Module import CLA2d, ConvMultiHeadAttention
from Module.factory import TOKEN_ATTENTIONS, build_token_attention

ATTENTIONS = ("none", "mha", "cla") + TOKEN_ATTENTIONS


@dataclass
class AttentionConfig:
    attention: str = "none"
    head_dim: int = 64          # heads = channels // head_dim, unless a model fixes the head count
    feature_map: str = "elu"    # mhla / cla
    backend: str = "einsum"     # cla: "einsum" (bmm) or "conv" (grouped 1x1 conv)
    num_blocks: int = 0         # cla: block-mixed context on an n x n grid (0 = global)
    local_kernel: int = 0       # cla: depthwise-conv local branch on V (0 = off)
    kv_stride: int = 1          # mha / cla: strided K/V projection
    depth: int = 1              # transformer blocks at each place a model inserts attention
    topk: int = 100             # kvt: keys kept per query
    convnn_k: int = 9           # convnn*: neighbors per query (= conv kernel size)
    convnn_type: str = "depthwise"  # convnn*: standard | depthwise | depthwise-separable
    num_samples: int = 32       # convnn-sampled: keys sampled per forward pass
    sampling: str = "random"    # convnn-sampled: random | spatial
    sample_padding: int = 0     # convnn-sampled: spatial sampling skips this many tokens at both ends


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, kernel_size=3, stride=1, dilation=1):
        padding = dilation * (kernel_size // 2)
        super().__init__(
            nn.Conv2d(cin, cout, kernel_size, stride, padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels at every pixel of a (B, C, H, W) map."""
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class TokenAttention2d(nn.Module):
    """Runs a (B, N, C) attention layer on a (B, C, H, W) map by flattening to tokens and back."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        B, C, H, W = x.shape
        return self.layer(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)


def build_attention2d(cfg: AttentionConfig, dim, num_heads=None, kv_stride=None):
    num_heads = num_heads or max(1, dim // cfg.head_dim)
    kv_stride = cfg.kv_stride if kv_stride is None else kv_stride
    if cfg.attention == "mha":
        return ConvMultiHeadAttention(dim, num_heads, dims=2, qkv_bias=True, kv_stride=kv_stride)
    if cfg.attention in TOKEN_ATTENTIONS:
        if kv_stride != 1:
            raise ValueError(f"{cfg.attention} works on flattened tokens and has no kv_stride")
        return TokenAttention2d(build_token_attention(
            cfg.attention, dim, num_heads, feature_map=cfg.feature_map, topk=cfg.topk, convnn_k=cfg.convnn_k,
            convnn_type=cfg.convnn_type, num_samples=cfg.num_samples, sampling=cfg.sampling,
            sample_padding=cfg.sample_padding,
        ))
    if cfg.attention == "cla":
        return CLA2d(
            dim, num_heads, qkv_bias=True, feature_map=cfg.feature_map, backend=cfg.backend,
            num_blocks=cfg.num_blocks or None, local_kernel_size=cfg.local_kernel, kv_stride=kv_stride,
        )
    raise ValueError(f"unknown attention {cfg.attention!r}; expected one of {ATTENTIONS}")


class MixFFN(nn.Module):
    """SegFormer's feed-forward: 1x1 conv -> 3x3 depthwise conv -> GELU -> 1x1 conv."""
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x):
        return self.fc2(F.gelu(self.dw(self.fc1(x))))


class TransformerBlock2d(nn.Module):
    """Pre-norm transformer block on a feature map: x + attn(LN(x)), then x + MixFFN(LN(x))."""
    def __init__(self, dim, cfg: AttentionConfig, num_heads=None, kv_stride=None, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.norm1 = LayerNorm2d(dim, eps=1e-6)
        self.attn = build_attention2d(cfg, dim, num_heads, kv_stride)
        self.norm2 = LayerNorm2d(dim, eps=1e-6)
        self.mlp = MixFFN(dim, mlp_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


def context_block(dim, cfg: AttentionConfig):
    """Attention inserted into a CNN: cfg.depth transformer blocks, or nothing for attention='none'."""
    if cfg.attention == "none":
        return nn.Identity()
    return nn.Sequential(*[TransformerBlock2d(dim, cfg) for _ in range(cfg.depth)])


def resize_to(x, ref):
    """Bilinearly resize x to the spatial size of ref (a tensor or a (H, W) tuple)."""
    size = ref.shape[-2:] if hasattr(ref, "shape") else ref
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)
