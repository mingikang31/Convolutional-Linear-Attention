"""3D U-Net (Cicek et al. 2016; nnU-Net conventions: InstanceNorm, LeakyReLU, strided-conv downsampling).

attn_levels counts resolution levels from the bottom: 1 = bottleneck, 2 = also the next level up, ...,
depth + 1 = full resolution. What happens there depends on attn.mode:
    insert   attention blocks after the convs of the bottleneck and of the decoder stages at those levels
    replace  the double 3x3x3 convs at those levels (encoder, bottleneck, decoder) become AttentionStages,
             so those levels mix space only through the attention
Input sizes must be divisible by 2**depth.
"""

import torch
import torch.nn as nn

from .blocks import AttentionConfig, AttentionStage, ConvNormAct, context_block


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(ConvNormAct(cin, cout, stride=stride), ConvNormAct(cout, cout))


class UNet3D(nn.Module):
    def __init__(self, num_classes, in_channels=1, attn: AttentionConfig = AttentionConfig(), base_channels=32,
                 depth=4, max_channels=320, attn_levels=1):
        super().__init__()
        if not 1 <= attn_levels <= depth + 1:
            raise ValueError(f"attn_levels must be in 1..{depth + 1}, got {attn_levels}")
        replace = attn.mode == "replace"
        chs = [min(base_channels * 2 ** i, max_channels) for i in range(depth + 1)]   # 32, 64, 128, 256, 320

        def stage(cin, cout, level, stride=1):    # level 1 = bottleneck, depth + 1 = full resolution
            if replace and level <= attn_levels:
                down = nn.Conv3d(cin, cin, 2, stride=2) if stride == 2 else nn.Identity()
                return nn.Sequential(down, AttentionStage(cin, cout, attn))
            return DoubleConv(cin, cout, stride)

        # encoder stage i works at 1/2**i = level depth + 1 - i; stride-2 convs downsample (nnU-Net)
        self.encoder = nn.ModuleList([stage(in_channels, chs[0], depth + 1)])
        self.encoder.extend(stage(chs[i - 1], chs[i], depth + 1 - i, stride=2) for i in range(1, depth))
        self.bottleneck = nn.Sequential(stage(chs[depth - 1], chs[depth], 1, stride=2), context_block(chs[depth], attn))

        self.up, self.decoder = nn.ModuleList(), nn.ModuleList()
        for level, i in enumerate(reversed(range(depth)), start=2):
            self.up.append(nn.ConvTranspose3d(chs[i + 1], chs[i], 2, stride=2))
            extra = context_block(chs[i], attn) if level <= attn_levels else nn.Identity()
            self.decoder.append(nn.Sequential(stage(2 * chs[i], chs[i], level), extra))
        self.head = nn.Conv3d(chs[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
        x = self.bottleneck(x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = block(torch.cat([up(x), skip], dim=1))
        return self.head(x)
