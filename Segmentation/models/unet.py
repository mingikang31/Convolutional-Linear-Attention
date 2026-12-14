"""U-Net (Ronneberger et al. 2015), with BatchNorm and same-padding so the output matches the input size."""

import torch
import torch.nn as nn

from .blocks import AttentionConfig, AttentionStage, ConvBNReLU, context_block


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(ConvBNReLU(cin, cout), ConvBNReLU(cout, cout))


class UNet(nn.Module):
    """
    attn_levels counts resolution levels from the bottom: 1 = bottleneck (1/16 with depth 4), 2 = 1/8,
    3 = 1/4, 4 = 1/2, depth + 1 = full resolution. What happens there depends on attn.mode:
        insert   attention blocks after the convs of the bottleneck and of the decoder stages at those levels
        replace  the DoubleConvs at those levels (encoder, bottleneck and decoder) become AttentionStages,
                 so those levels have no 3x3 convs and their only spatial mixing is the attention
    Input height and width must be divisible by 2**depth.
    """
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(), base_channels=64, depth=4,
                 attn_levels=1, in_channels=3):
        super().__init__()
        if not 1 <= attn_levels <= depth + 1:
            raise ValueError(f"attn_levels must be in 1..{depth + 1}, got {attn_levels}")
        replace = attn.mode == "replace"

        def conv_stage(cin, cout, level):   # level 1 = bottleneck, depth + 1 = full resolution
            if replace and level <= attn_levels:
                return AttentionStage(cin, cout, attn)
            return DoubleConv(cin, cout)

        chs = [base_channels * 2 ** i for i in range(depth + 1)]   # 64, 128, 256, 512, 1024
        # encoder block i works at 1/2**i resolution = level depth + 1 - i
        self.encoder = nn.ModuleList([conv_stage(in_channels, chs[0], depth + 1)])
        self.encoder.extend(conv_stage(chs[i], chs[i + 1], depth - i) for i in range(depth - 1))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(conv_stage(chs[depth - 1], chs[depth], 1), context_block(chs[depth], attn))

        self.up, self.decoder = nn.ModuleList(), nn.ModuleList()
        for level, i in enumerate(reversed(range(depth)), start=2):    # decoder levels 2..depth+1
            self.up.append(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2))
            attention = context_block(chs[i], attn) if level <= attn_levels else nn.Identity()
            self.decoder.append(nn.Sequential(conv_stage(2 * chs[i], chs[i], level), attention))
        self.head = nn.Conv2d(chs[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.encoder):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = self.bottleneck(self.pool(x))
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = block(torch.cat([up(x), skip], dim=1))
        return self.head(x)
