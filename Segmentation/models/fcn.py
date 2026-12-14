"""FCN-8s (Long et al. 2015) on a ResNet backbone: stride-32 scores refined with stride-16 and stride-8 skips."""

import torch.nn as nn

from .backbones import ResNetFeatures
from .blocks import AttentionConfig, ConvBNReLU, context_block, resize_to


class FCN8s(nn.Module):
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(), backbone="resnet50",
                 pretrained_backbone=True):
        super().__init__()
        self.backbone = ResNetFeatures(backbone, pretrained_backbone, output_stride=32)
        _, c2, c3, c4 = ResNetFeatures.channels
        self.head = nn.Sequential(ConvBNReLU(c4, 512), nn.Dropout(0.1))
        self.context = context_block(512, attn)
        self.score32 = nn.Conv2d(512, num_classes, 1)
        self.score16 = nn.Conv2d(c3, num_classes, 1)
        self.score8 = nn.Conv2d(c2, num_classes, 1)
        for skip in (self.score16, self.score8):  # as in FCN: skips start at zero, training begins as FCN-32s
            nn.init.zeros_(skip.weight)
            nn.init.zeros_(skip.bias)

    def forward(self, x):
        _, c2, c3, c4 = self.backbone(x)
        s = self.score32(self.context(self.head(c4)))
        s = resize_to(s, c3) + self.score16(c3)
        s = resize_to(s, c2) + self.score8(c2)
        return resize_to(s, x)
