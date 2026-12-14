"""PSPNet (Zhao et al. 2017): dilated ResNet (output stride 8) + pyramid pooling module (bins 1, 2, 3, 6).

attn.mode "replace" puts an AttentionStage in place of the pyramid pooling module and its 3x3 bottleneck conv.
"""

import torch
import torch.nn as nn

from .backbones import ResNetFeatures
from .blocks import AttentionConfig, AttentionStage, ConvBNReLU, context_block, resize_to


class PyramidPooling(nn.Module):
    def __init__(self, cin, bins=(1, 2, 3, 6), branch_channels=512):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(b), ConvBNReLU(cin, branch_channels, 1)) for b in bins
        )
        self.out_channels = cin + len(bins) * branch_channels

    def forward(self, x):
        return torch.cat([x] + [resize_to(branch(x), x) for branch in self.branches], dim=1)


class PSPNet(nn.Module):
    """The auxiliary loss on layer3 from the paper is not used."""
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(), backbone="resnet50",
                 pretrained_backbone=True):
        super().__init__()
        self.backbone = ResNetFeatures(backbone, pretrained_backbone, output_stride=8)
        if attn.mode == "replace":
            self.ppm = nn.Identity()
            self.bottleneck = nn.Sequential(AttentionStage(ResNetFeatures.channels[-1], 512, attn), nn.Dropout(0.1))
        else:
            self.ppm = PyramidPooling(ResNetFeatures.channels[-1])
            self.bottleneck = nn.Sequential(ConvBNReLU(self.ppm.out_channels, 512), nn.Dropout(0.1))
        self.context = context_block(512, attn)
        self.classifier = nn.Conv2d(512, num_classes, 1)

    def forward(self, x):
        c4 = self.backbone(x)[-1]
        y = self.context(self.bottleneck(self.ppm(c4)))
        return resize_to(self.classifier(y), x)
