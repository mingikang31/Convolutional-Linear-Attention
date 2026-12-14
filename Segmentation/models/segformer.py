"""SegFormer (Xie et al. 2021): hierarchical transformer encoder (MiT) + lightweight all-MLP decoder.

Written channel-first: every "Linear" of the original is a 1x1 conv and nothing is flattened, so with
attention="cla" this is a fully convolutional transformer. The attention is interchangeable:
    mha   SegFormer's own efficient self-attention: softmax with K/V reduced by sr_ratio (strided conv)
    mhla  multi-head linear attention on flattened tokens (no reduction needed)
    cla   convolutional linear attention (no reduction needed; AttentionConfig.kv_stride still applies)
Trained from scratch here: the ImageNet-pretrained MiT weights are not loaded.
"""

import math
from dataclasses import replace

import torch
import torch.nn as nn

from .blocks import AttentionConfig, ConvBNReLU, LayerNorm2d, TransformerBlock2d, resize_to

_CONFIGS = {  # dims, depths, heads (MiT-B0/B1/B2)
    "b0": ((32, 64, 160, 256), (2, 2, 2, 2), (1, 2, 5, 8)),
    "b1": ((64, 128, 320, 512), (2, 2, 2, 2), (1, 2, 5, 8)),
    "b2": ((64, 128, 320, 512), (3, 4, 6, 3), (1, 2, 5, 8)),
}


class OverlapPatchEmbed(nn.Sequential):
    def __init__(self, cin, cout, kernel_size, stride):
        super().__init__(nn.Conv2d(cin, cout, kernel_size, stride, kernel_size // 2), LayerNorm2d(cout, eps=1e-6))


class SegFormer(nn.Module):
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(attention="cla"), variant="b1",
                 sr_ratios=(8, 4, 2, 1), mlp_ratio=4.0, decoder_dim=256, drop_path=0.1):
        super().__init__()
        if attn.attention == "none":
            raise ValueError("SegFormer needs an attention layer: mha, mhla or cla")
        dims, depths, heads = _CONFIGS[variant]
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()

        self.embeds, self.stages = nn.ModuleList(), nn.ModuleList()
        cin, k = 3, 0
        for i, (dim, depth, h, sr) in enumerate(zip(dims, depths, heads, sr_ratios)):
            self.embeds.append(OverlapPatchEmbed(cin, dim, 7 if i == 0 else 3, 4 if i == 0 else 2))
            stage_attn = replace(attn, kv_stride=sr) if attn.attention == "mha" else attn
            blocks = [TransformerBlock2d(dim, stage_attn, num_heads=h, mlp_ratio=mlp_ratio, drop_path=rates[k + j])
                      for j in range(depth)]
            self.stages.append(nn.Sequential(*blocks, LayerNorm2d(dim, eps=1e-6)))
            cin, k = dim, k + depth

        self.decode = nn.ModuleList(nn.Conv2d(d, decoder_dim, 1) for d in dims)
        self.fuse = nn.Sequential(ConvBNReLU(4 * decoder_dim, decoder_dim, 1), nn.Dropout(0.1))
        self.classifier = nn.Conv2d(decoder_dim, num_classes, 1)
        self.apply(self._init_weights)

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
