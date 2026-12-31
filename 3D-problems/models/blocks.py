"""Building blocks for the 3D models, with interchangeable attention on (B, C, T|D, H, W) volumes.

AttentionConfig.attention selects the layer:
    none            no attention
    mha             softmax attention. Flattens the volume to N = T*H*W tokens, the way ViViT, TimeSformer,
                    VideoMAE and UNETR do (F.scaled_dot_product_attention: flash / memory-efficient kernels)
    cla             convolutional linear attention (Module.CLA3d): channel-first, never flattens
    flick           FLICK (Module/FLICK_3D.py): regional summaries or an input-dependent conv kernel
  on flattened tokens (Module/factory.py):
    mhla            multi-head linear attention, nn.Linear projections
    kvt             top-k softmax attention
    convnn          ConvNN attention: top-k neighbors per query, then a convolution over them
    convnn-sampled  ConvNN over a sampled subset of keys
    convnn-fast     ConvNN with fused Triton kernels (needs triton and a CUDA GPU)

AttentionConfig.pattern:
    joint    one attention over all T*H*W positions (ViViT model 1, UNETR)
    divided  TimeSformer's divided space-time attention: attention over H*W within each frame, then over T at
             each position (two layers, each with the selected attention). Cheaper for softmax attention, at the
             cost of never mixing space and time in one step.

AttentionConfig.ffn: the feed-forward of every TransformerBlock (video, UNETR, U-Net stages and inserted blocks):
    pointwise  1x1x1 convs, a ViT MLP at every position (all runs before 2026-12-31)
    mix        MixFFN (SegFormer): 1x1x1 -> 3x3x3 depthwise conv -> GELU -> 1x1x1, a local mixing step outside
               the attention
AttentionConfig.mode (CNNs only, like Segmentation/):
    insert   transformer blocks added after the CNN's convolutions
    replace  attention stages instead of the convolutions (U-Net DoubleConvs at the lowest levels)
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath

from Module import ConvLinearAttention, MultiHeadAttention, MultiHeadLinearAttention
from Module.FLICK_3D import FLICKAttentionNd
from Module.MHA import softmax_attention
from Module.factory import TOKEN_ATTENTIONS, build_token_attention
from Module.functional import CONV_ND, linear_attention, maybe_fp32

ATTENTIONS = ("none", "mha", "cla", "flick") + TOKEN_ATTENTIONS


@dataclass
class AttentionConfig:
    attention: str = "none"
    pattern: str = "joint"      # joint | divided (space within frames, then time)
    mode: str = "insert"        # CNNs: insert (after the convs) | replace (instead of them)
    head_dim: int = 64          # heads = channels // head_dim
    depth: int = 1              # transformer blocks per insertion point / replaced stage
    feature_map: str = "elu"    # mhla / cla
    backend: str = "einsum"     # cla: "einsum" (bmm) or "conv" (grouped 1x1 conv)
    num_blocks: tuple = ()      # cla: block-mixed context grid, (n,) for n^3 or (nT, nH, nW); () = global
    local_kernel: int = 0       # cla / mha / mhla: depthwise-conv local branch on V (0 = off)
    qkv_kernel: int = 1         # cla: kernel of the Q/K/V projection convs
    kv_stride: int = 1          # cla: strided K/V projection
    dynamic_kernel: int = 1     # cla: spatial size of the dynamic kernel (1 = pointwise); K^dims times the cost
    ffn: str = "pointwise"      # feed-forward of every TransformerBlock: pointwise | mix (MixFFN, 3x3x3 depthwise)
    topk: int = 100             # kvt
    convnn_k: int = 9           # convnn*
    convnn_type: str = "depthwise"
    num_samples: int = 32       # convnn-sampled
    sampling: str = "random"
    flick_readout: str = "sector"   # flick: sector | conv | static
    flick_k: int = 1            # flick: regions per axis, or conv kernel size
    flick_reduction: int = 0    # flick: pool K/V to at most this many positions per axis first (0 = FLICK's default)
    flick_phi: str = "elu1"     # flick: feature map


class LayerNormNd(nn.LayerNorm):
    """LayerNorm over the channels at every position of a (B, C, *S) tensor."""
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class ConvNormAct(nn.Sequential):
    """Conv3d + InstanceNorm + LeakyReLU (the nnU-Net / UNETR convention for 3D volumes)."""
    def __init__(self, cin, cout, kernel_size=3, stride=1):
        super().__init__(
            nn.Conv3d(cin, cout, kernel_size, stride, kernel_size // 2, bias=False),
            nn.InstanceNorm3d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )


class OnTokens(nn.Module):
    """Run a (B, N, C) attention on (B, C, *S): flatten the positions to a sequence and back."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(x.shape)


class LocalMHA(MultiHeadAttention):
    """Softmax attention on (B, C, *S) with CLA's local branch: proj(attention(Q, K, V) + depthwise_conv(V)).
    The control for cla + local_kernel: same extra convolution, softmax instead of linear attention."""
    def __init__(self, dim, num_heads, dims, kernel_size):
        super().__init__(dim, num_heads, qkv_bias=True)
        self.local = CONV_ND[dims](dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)

    def forward(self, x):
        B, C, *S = x.shape
        t = x.flatten(2).transpose(1, 2)
        q = self.q(t).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(t).chunk(2, dim=-1)
        local = self.local(v.transpose(1, 2).reshape(B, C, *S))
        k, v = (a.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2) for a in (k, v))
        out = softmax_attention(q, k, v).transpose(1, 2).reshape(B, -1, C)
        out = self.proj(out + local.flatten(2).transpose(1, 2))
        return out.transpose(1, 2).reshape(x.shape)


class LocalMHLA(MultiHeadLinearAttention):
    """MultiHeadLinearAttention on (B, C, *S) with CLA's local branch (see LocalMHA). With identical weights it
    computes the same function as ConvLinearAttention with local_kernel_size."""
    def __init__(self, dim, num_heads, dims, kernel_size, feature_map="elu"):
        super().__init__(dim, num_heads, qkv_bias=True, feature_map=feature_map)
        self.local = CONV_ND[dims](dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)

    def forward(self, x):
        B, C, *S = x.shape
        qkv = self.qkv(x.flatten(2).transpose(1, 2)).transpose(1, 2)                      # (B, 3C, N)
        local = self.local(qkv[:, 2 * C:].reshape(B, C, *S))
        with maybe_fp32(x, self.attn_fp32):
            q, k, v = qkv.reshape(B, 3, self.num_heads, self.head_dim, -1).unbind(1)      # (B, h, d, N)
            if self.attn_fp32:
                q, k, v = q.float(), k.float(), v.float()
            q = self.phi(q, "q", channel_dim=2, token_dims=(3,))
            k = self.phi(k, "k", channel_dim=2, token_dims=(3,))
            out = linear_attention(q, k, v, eps=self.eps).flatten(1, 2).to(qkv.dtype)     # (B, C, N)
        out = self.proj((out + local.flatten(2)).transpose(1, 2))
        return out.transpose(1, 2).reshape(x.shape)


def block_grid(num_blocks, dims):
    """cfg.num_blocks for a layer with `dims` spatial dims: (n,) -> n per dim; (nT, nH, nW) -> the last `dims`
    entries for spatial (2D) layers and the first for temporal (1D) layers of divided attention."""
    if not num_blocks or all(n == 1 for n in num_blocks):
        return None
    if len(num_blocks) == 1:
        return num_blocks[0]
    if len(num_blocks) != 3:
        raise ValueError(f"--attn-num-blocks takes 1 or 3 numbers, got {num_blocks}")
    grid = {3: tuple(num_blocks), 2: tuple(num_blocks[1:]), 1: (num_blocks[0],)}[dims]
    return None if all(n == 1 for n in grid) else grid


def build_attention(cfg: AttentionConfig, dim, dims, num_heads=None):
    """One attention layer on (B, C, *S) with `dims` spatial dims."""
    num_heads = num_heads or max(1, dim // cfg.head_dim)
    if cfg.attention == "cla":
        return ConvLinearAttention(
            dim, num_heads, dims=dims, qkv_bias=True, feature_map=cfg.feature_map, backend=cfg.backend,
            num_blocks=block_grid(cfg.num_blocks, dims), local_kernel_size=cfg.local_kernel, qkv_kernel_size=cfg.qkv_kernel,
            kv_stride=cfg.kv_stride, dynamic_kernel_size=cfg.dynamic_kernel,
        )
    if cfg.local_kernel:
        if cfg.local_kernel % 2 == 0:
            raise ValueError("--attn-local-kernel must be odd")
        if cfg.attention == "mha":
            return LocalMHA(dim, num_heads, dims, cfg.local_kernel)
        if cfg.attention == "mhla":
            return LocalMHLA(dim, num_heads, dims, cfg.local_kernel, cfg.feature_map)
        raise ValueError(f"--attn-local-kernel supports cla, mha and mhla, not {cfg.attention}")
    if cfg.attention == "flick":
        return FLICKAttentionNd(dim, num_heads, dims, cfg.flick_readout, cfg.flick_k, cfg.flick_reduction, cfg.flick_phi)
    if cfg.attention == "mha":
        return OnTokens(MultiHeadAttention(dim, num_heads, qkv_bias=True))
    if cfg.attention in TOKEN_ATTENTIONS:
        return OnTokens(build_token_attention(
            cfg.attention, dim, num_heads, feature_map=cfg.feature_map, topk=cfg.topk, convnn_k=cfg.convnn_k,
            convnn_type=cfg.convnn_type, num_samples=cfg.num_samples, sampling=cfg.sampling,
        ))
    raise ValueError(f"unknown attention {cfg.attention!r}; expected one of {ATTENTIONS}")


def over_frames(layer, x):
    """Apply a 2D attention to every frame of (B, C, T, H, W) (frames become the batch)."""
    B, C, T, H, W = x.shape
    y = layer(x.transpose(1, 2).reshape(B * T, C, H, W))
    return y.reshape(B, T, C, H, W).transpose(1, 2)


def over_time(layer, x):
    """Apply a 1D attention along T at every (h, w) position of (B, C, T, H, W) (positions become the batch)."""
    B, C, T, H, W = x.shape
    y = layer(x.permute(0, 3, 4, 1, 2).reshape(B * H * W, C, T))
    return y.reshape(B, H, W, C, T).permute(0, 3, 4, 1, 2)


class PointwiseMLP(nn.Sequential):
    """The transformer feed-forward as 1x1x1 convs (a ViT MLP applied at every position)."""
    def __init__(self, dim, mlp_ratio=4.0):
        hidden = int(dim * mlp_ratio)
        super().__init__(nn.Conv3d(dim, hidden, 1), nn.GELU(), nn.Conv3d(hidden, dim, 1))


class MixMLP(nn.Module):
    """MixFFN (SegFormer) on (B, C, *S): 1x1x1 conv -> 3x3x3 depthwise conv -> GELU -> 1x1x1 conv.
    The depthwise conv adds 28 * hidden parameters (weights and bias) to PointwiseMLP."""
    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv3d(dim, hidden, 1)
        self.dw = nn.Conv3d(hidden, hidden, 3, padding=1, groups=hidden)
        self.fc2 = nn.Conv3d(hidden, dim, 1)

    def forward(self, x):
        return self.fc2(F.gelu(self.dw(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm ViT block on (B, C, T, H, W).
        joint:    x + attn(LN(x)), then x + MLP(LN(x))
        divided:  x + attn_time(LN(x)), then x + attn_space(LN(x)), then x + MLP(LN(x))   (TimeSformer)
        none:     x + MLP(LN(x)) only
    MLP: PointwiseMLP, or MixMLP with cfg.ffn "mix" (always over the full (T, H, W) grid, also when divided).
    """
    def __init__(self, dim, cfg: AttentionConfig, num_heads=None, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.divided = cfg.pattern == "divided" and cfg.attention != "none"
        self.attn = self.norm1 = self.attn_time = self.norm_time = None
        if cfg.attention != "none":
            self.norm1 = LayerNormNd(dim, eps=1e-6)
            self.attn = build_attention(cfg, dim, 2 if self.divided else 3, num_heads)
        if self.divided:
            self.norm_time = LayerNormNd(dim, eps=1e-6)
            self.attn_time = build_attention(cfg, dim, 1, num_heads)
        self.norm2 = LayerNormNd(dim, eps=1e-6)
        if cfg.ffn not in ("pointwise", "mix"):
            raise ValueError(f"unknown ffn {cfg.ffn!r}; expected 'pointwise' or 'mix'")
        self.mlp = (MixMLP if cfg.ffn == "mix" else PointwiseMLP)(dim, mlp_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        if self.divided:
            x = x + self.drop_path(over_time(self.attn_time, self.norm_time(x)))
            x = x + self.drop_path(over_frames(self.attn, self.norm1(x)))
        elif self.attn is not None:
            x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class AttentionStage(nn.Sequential):
    """Conv-free stand-in for a stack of 3x3x3 convs (cin -> cout, same resolution): a 1x1x1 projection,
    cfg.depth transformer blocks (mlp_ratio 2: ~16 C^2 parameters for two blocks vs 54 C^2 for two 3x3x3 convs),
    and a final LayerNorm. With attention "none" it has no spatial mixing at all (a control)."""
    def __init__(self, cin, cout, cfg: AttentionConfig, mlp_ratio=2.0):
        blocks = [TransformerBlock(cout, cfg, mlp_ratio=mlp_ratio) for _ in range(cfg.depth)]
        super().__init__(nn.Conv3d(cin, cout, 1), *blocks, LayerNormNd(cout, eps=1e-6))


def context_block(dim, cfg: AttentionConfig):
    """cfg.depth transformer blocks inserted after a CNN stage; nothing for attention none or replace mode."""
    if cfg.attention == "none" or cfg.mode == "replace":
        return nn.Identity()
    return nn.Sequential(*[TransformerBlock(dim, cfg) for _ in range(cfg.depth)])


def pad_to_multiple(x, multiple):
    """Zero-pad the spatial dims of (B, C, *S) at the end up to multiples of `multiple`; returns x and the crop."""
    spatial = x.shape[2:]
    target = [-(-s // multiple) * multiple for s in spatial]
    pad = []
    for s, t in reversed(list(zip(spatial, target))):
        pad += [0, t - s]
    return (F.pad(x, pad) if any(pad) else x), tuple(slice(0, s) for s in spatial)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


__all__ = ["ATTENTIONS", "AttentionConfig", "AttentionStage", "ConvNormAct", "LayerNormNd", "MixMLP", "OnTokens",
           "PointwiseMLP", "TransformerBlock", "build_attention", "context_block", "count_parameters", "over_frames",
           "over_time", "pad_to_multiple"]
