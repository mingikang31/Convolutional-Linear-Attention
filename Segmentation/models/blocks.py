"""Building blocks shared by the segmentation models, including the interchangeable attention.

Every model takes an AttentionConfig. Its `attention` field selects the layer:
    none            no attention (the classic CNN)
    mha             softmax multi-head attention with conv projections (Module.ConvMultiHeadAttention)
    cla             convolutional linear attention (Module.CLA2d), channel-first, no flattening
    flick           FLICK (Module/FLICK_3D.py with 2 dims, the same function as Module/FLICK.py): regional summaries
                    or an input-dependent conv kernel; channel-first, no flattening
  on flattened tokens (Module/factory.py):
    mhla            multi-head linear attention, nn.Linear projections
    kvt             top-k softmax attention (KVT)
    convnn          ConvNN attention: top-k neighbors per query, then a convolution over them
    convnn-sampled  ConvNN over a sampled subset of keys
    convnn-fast     ConvNN with fused Triton kernels (needs triton and a CUDA GPU)
kvt and the convnn layers build the full N x N score matrix: use them at low-resolution feature maps.

Two ways a CNN gets attention (AttentionConfig.mode):
    insert   context_block: transformer blocks added after the model's own convolutions
    replace  AttentionStage: a 1x1 projection and transformer blocks with a pointwise FFN take the place of a
             stack of 3x3 convolutions, so the attention is the stage's only spatial mixing. With attention
             "none" the stage is pointwise only: the control that shows what the spatial mixing contributes.
             stage_ffn "mix" gives the stage MixFFN instead (SegFormer's FFN, with a 3x3 depthwise conv).
"""

from dataclasses import dataclass

import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F
from timm.layers import DropPath

from Module import CLA2d, ConvMultiHeadAttention
from Module.FLICK_3D import FLICKAttentionNd
from Module.factory import TOKEN_ATTENTIONS, build_token_attention

ATTENTIONS = ("none", "mha", "cla", "flick") + TOKEN_ATTENTIONS


@dataclass
class AttentionConfig:
    attention: str = "none"
    mode: str = "insert"        # insert: after the convs (context_block) | replace: instead of them (AttentionStage)
    head_dim: int = 64          # heads = channels // head_dim, unless a model fixes the head count
    feature_map: str = "elu"    # mhla / cla
    backend: str = "einsum"     # cla: "einsum" (bmm) or "conv" (grouped 1x1 conv)
    num_blocks: int = 0         # cla: block-mixed context on an n x n grid (0 = global)
    local_kernel: int = 0       # cla: depthwise-conv local branch on V (0 = off)
    kv_stride: int = 1          # mha / cla: strided K/V projection
    dynamic_kernel: int = 1     # cla: spatial size of the dynamic kernel (1 = pointwise)
    stage_ffn: str = "pointwise"  # replace mode: FFN of the AttentionStage blocks, "pointwise" or "mix" (MixFFN)
    depth: int = 1              # transformer blocks per insertion point / per replaced conv stage
    topk: int = 100             # kvt: keys kept per query
    convnn_k: int = 9           # convnn*: neighbors per query (= conv kernel size)
    convnn_type: str = "depthwise"  # convnn*: standard | depthwise | depthwise-separable
    num_samples: int = 32       # convnn-sampled: keys sampled per forward pass
    sampling: str = "random"    # convnn-sampled: random | spatial
    sample_padding: int = 0     # convnn-sampled: spatial sampling skips this many tokens at both ends
    flick_readout: str = "sector"   # flick: sector | conv | static
    flick_k: int = 1            # flick: regions per axis, or conv kernel size
    flick_reduction: int = 0    # flick: pool K/V to at most this many positions per axis first (0 = FLICK's default)
    flick_phi: str = "elu1"     # flick: feature map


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
            dynamic_kernel_size=cfg.dynamic_kernel,
        )
    if cfg.attention == "flick":
        if kv_stride != 1:
            raise ValueError("flick has no kv_stride; use flick_reduction")
        return FLICKAttentionNd(dim, num_heads, 2, cfg.flick_readout, cfg.flick_k, cfg.flick_reduction, cfg.flick_phi)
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


class PointwiseFFN(nn.Sequential):
    """Transformer feed-forward as 1x1 convs: no spatial mixing."""
    def __init__(self, dim, mlp_ratio=4.0):
        hidden = int(dim * mlp_ratio)
        super().__init__(nn.Conv2d(dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, dim, 1))


class TransformerBlock2d(nn.Module):
    """Pre-norm transformer block on a feature map: x + attn(LN(x)), then x + FFN(LN(x)).

    ffn: "mix" (SegFormer's MixFFN, has a 3x3 depthwise conv) or "pointwise" (1x1 convs only).
    attention "none" drops the attention half, leaving x + FFN(LN(x)).
    """
    def __init__(self, dim, cfg: AttentionConfig, num_heads=None, kv_stride=None, mlp_ratio=4.0, drop_path=0.0,
                 ffn="mix"):
        super().__init__()
        self.norm1 = LayerNorm2d(dim, eps=1e-6) if cfg.attention != "none" else None
        self.attn = build_attention2d(cfg, dim, num_heads, kv_stride) if cfg.attention != "none" else None
        self.norm2 = LayerNorm2d(dim, eps=1e-6)
        self.mlp = {"mix": MixFFN, "pointwise": PointwiseFFN}[ffn](dim, mlp_ratio)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.grad_checkpoint = False    # train.py --grad-checkpoint: recompute activations in backward

    def forward(self, x):
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)

    def _forward(self, x):
        if self.attn is not None:
            x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


def init_attention_projections(model, std=0.02):
    """The same init for every attention type, in every transformer block of the model: nn.Linear and 1x1 Conv2d
    weights of the attention ~ truncated normal, zero bias (SegFormer's and ViT's init)."""
    for block in model.modules():
        if not isinstance(block, TransformerBlock2d) or block.attn is None:
            continue
        for m in block.attn.modules():
            if isinstance(m, nn.Linear) or (isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1)):
                nn.init.trunc_normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class AttentionStage(nn.Sequential):
    """Conv-free stand-in for a stack of 3x3 convs (cin -> cout channels, same resolution): a 1x1 projection,
    cfg.depth transformer blocks with a pointwise FFN, and a final LayerNorm. Its only spatial mixing is the
    attention; with attention "none" it has none at all. With mlp_ratio 2, two blocks hold about 16 C^2
    parameters, close to the 18 C^2 of the two 3x3 convs of a U-Net DoubleConv.
    cfg.stage_ffn "mix" uses MixFFN instead (+20 C parameters per block for the 3x3 depthwise conv and its bias): the stage is
    then no longer conv-free."""
    def __init__(self, cin, cout, cfg: AttentionConfig, mlp_ratio=2.0):
        blocks = [TransformerBlock2d(cout, cfg, mlp_ratio=mlp_ratio, ffn=cfg.stage_ffn) for _ in range(cfg.depth)]
        super().__init__(nn.Conv2d(cin, cout, 1), *blocks, LayerNorm2d(cout, eps=1e-6))


def context_block(dim, cfg: AttentionConfig):
    """Attention inserted into a CNN: cfg.depth transformer blocks, or nothing for attention="none" or in
    replace mode (there the attention is in the AttentionStage that took the convs' place)."""
    if cfg.attention == "none" or cfg.mode == "replace":
        return nn.Identity()
    return nn.Sequential(*[TransformerBlock2d(dim, cfg) for _ in range(cfg.depth)])


def resize_to(x, ref):
    """Bilinearly resize x to the spatial size of ref (a tensor or a (H, W) tuple)."""
    size = ref.shape[-2:] if hasattr(ref, "shape") else ref
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)
