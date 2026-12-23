"""SegFormer (Xie et al. 2021): hierarchical transformer encoder (MiT) + lightweight all-MLP decoder.

Written channel-first: every "Linear" of the original is a 1x1 conv and nothing is flattened, so with
attention="cla" this is a fully convolutional transformer. The attention is interchangeable:
    mha   SegFormer's own efficient self-attention: softmax with K/V reduced by sr_ratio (strided conv)
    mhla  multi-head linear attention on flattened tokens (no reduction needed)
    cla   convolutional linear attention (no reduction needed; AttentionConfig.kv_stride still applies)
Trained from scratch here: the ImageNet-pretrained MiT weights are not loaded.

same_init=True (default, train.py --attn-same-init) follows the original SegFormer in two ways:
    * every attention's Q/K/V/output projections start from the same truncated normal (std 0.02, zero bias),
      whether the layer implements them as nn.Linear (mhla, kvt, convnn*) or as 1x1 convs (mha, cla);
    * mha reduces K/V with a strided conv followed by a LayerNorm, then projects them (ReducedAttention2d).
same_init=False is the model of the runs before 2026-12-23: the conv projections got the conv init (fan-out
normal, 1.7-2.4x larger weights) while nn.Linear kept PyTorch's default, and mha reduced K/V inside a strided
K/V projection without a LayerNorm.
"""

import math
from dataclasses import replace

import torch
import torch.nn as nn

from Module import ConvMultiHeadAttention

from .blocks import AttentionConfig, ConvBNReLU, LayerNorm2d, TransformerBlock2d, init_attention_projections, resize_to

_CONFIGS = {  # dims, depths, heads (MiT-B0/B1/B2)
    "b0": ((32, 64, 160, 256), (2, 2, 2, 2), (1, 2, 5, 8)),
    "b1": ((64, 128, 320, 512), (2, 2, 2, 2), (1, 2, 5, 8)),
    "b2": ((64, 128, 320, 512), (3, 4, 6, 3), (1, 2, 5, 8)),
}


class OverlapPatchEmbed(nn.Sequential):
    def __init__(self, cin, cout, kernel_size, stride):
        super().__init__(nn.Conv2d(cin, cout, kernel_size, stride, kernel_size // 2), LayerNorm2d(cout, eps=1e-6))


class ReducedAttention2d(nn.Module):
    """SegFormer's efficient attention: K/V come from a map reduced by a strided conv (kernel = stride = sr)
    and a LayerNorm; Q keeps the full resolution."""
    def __init__(self, dim, num_heads, sr):
        super().__init__()
        self.sr = nn.Conv2d(dim, dim, sr, stride=sr)
        self.norm = LayerNorm2d(dim)
        self.attn = ConvMultiHeadAttention(dim, num_heads, dims=2, qkv_bias=True)

    def forward(self, x):
        return self.attn(x, context=self.norm(self.sr(x)))


class SegFormer(nn.Module):
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(attention="cla"), variant="b1",
                 sr_ratios=(8, 4, 2, 1), mlp_ratio=4.0, decoder_dim=256, drop_path=0.1, same_init=True):
        super().__init__()
        if attn.attention == "none":
            raise ValueError("SegFormer needs an attention layer: mha, mhla or cla")
        dims, depths, heads = _CONFIGS[variant]
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()

        self.embeds, self.stages = nn.ModuleList(), nn.ModuleList()
        cin, k = 3, 0
        for i, (dim, depth, h, sr) in enumerate(zip(dims, depths, heads, sr_ratios)):
            self.embeds.append(OverlapPatchEmbed(cin, dim, 7 if i == 0 else 3, 4 if i == 0 else 2))
            reduced = attn.attention == "mha" and same_init   # K/V reduction moves into ReducedAttention2d
            stage_attn = replace(attn, kv_stride=1 if reduced else sr) if attn.attention == "mha" else attn
            blocks = [TransformerBlock2d(dim, stage_attn, num_heads=h, mlp_ratio=mlp_ratio, drop_path=rates[k + j])
                      for j in range(depth)]
            if reduced and sr > 1:
                for block in blocks:
                    block.attn = ReducedAttention2d(dim, h, sr)
            self.stages.append(nn.Sequential(*blocks, LayerNorm2d(dim, eps=1e-6)))
            cin, k = dim, k + depth

        self.decode = nn.ModuleList(nn.Conv2d(d, decoder_dim, 1) for d in dims)
        self.fuse = nn.Sequential(ConvBNReLU(4 * decoder_dim, decoder_dim, 1), nn.Dropout(0.1))
        self.classifier = nn.Conv2d(decoder_dim, num_classes, 1)
        self.apply(self._init_weights)
        if same_init:
            init_attention_projections(self)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
            nn.init.normal_(m.weight, 0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        feats, y = [], x
        for embed, stage in zip(self.embeds, self.stages):
            y = stage(embed(y))
            feats.append(y)
        size = feats[0].shape[-2:]
        y = torch.cat([resize_to(proj(f), size) for proj, f in zip(self.decode, feats)], dim=1)
        return resize_to(self.classifier(self.fuse(y)), x)
