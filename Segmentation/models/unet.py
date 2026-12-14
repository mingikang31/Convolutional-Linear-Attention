"""U-Net (Ronneberger et al. 2015), with BatchNorm and same-padding so the output matches the input size."""

import torch
import torch.nn as nn

from .blocks import AttentionConfig, ConvBNReLU, context_block


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(ConvBNReLU(cin, cout), ConvBNReLU(cout, cout))


class UNet(nn.Module):
    """
    attn_levels: how many of the lowest-resolution levels get attention (after their convs).
        1 = bottleneck only (1/16 resolution), 2 = also the first decoder stage (1/8), ...,
        depth + 1 = every decoder stage up to full resolution, where linear attention pays off most.
    Input height and width must be divisible by 2**depth.
    """
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(), base_channels=64, depth=4,
                 attn_levels=1, in_channels=3):
        super().__init__()
        chs = [base_channels * 2 ** i for i in range(depth + 1)]   # 64, 128, 256, 512, 1024
        self.encoder = nn.ModuleList([DoubleConv(in_channels, chs[0])])
        self.encoder.extend(DoubleConv(chs[i], chs[i + 1]) for i in range(depth - 1))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(DoubleConv(chs[depth - 1], chs[depth]), context_block(chs[depth], attn))

        self.up, self.decoder = nn.ModuleList(), nn.ModuleList()
        for level, i in enumerate(reversed(range(depth)), start=2):    # decoder levels 2..depth+1
            self.up.append(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2))
            attention = context_block(chs[i], attn) if level <= attn_levels else nn.Identity()
            self.decoder.append(nn.Sequential(DoubleConv(2 * chs[i], chs[i]), attention))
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
