"""DeepLabV3+ (Chen et al. 2018): dilated ResNet (output stride 16) + ASPP + a decoder with stride-4 features.

attn.mode "replace" puts an AttentionStage in place of ASPP: attention instead of atrous convolutions and image
pooling as the context module.
"""

import torch
import torch.nn as nn

from .backbones import ResNetFeatures
from .blocks import AttentionConfig, AttentionStage, ConvBNReLU, context_block, resize_to


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling: 1x1, three 3x3 atrous convs, and global image pooling."""
    def __init__(self, cin, cout=256, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([ConvBNReLU(cin, cout, 1)] + [ConvBNReLU(cin, cout, 3, dilation=r) for r in rates])
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), ConvBNReLU(cin, cout, 1))
        self.project = nn.Sequential(ConvBNReLU((len(rates) + 2) * cout, cout, 1), nn.Dropout(0.5))

    def forward(self, x):
        feats = [branch(x) for branch in self.branches] + [resize_to(self.image_pool(x), x)]
        return self.project(torch.cat(feats, dim=1))


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(), backbone="resnet50",
                 pretrained_backbone=True):
        super().__init__()
        self.backbone = ResNetFeatures(backbone, pretrained_backbone, output_stride=16)
        c1, _, _, c4 = ResNetFeatures.channels
        self.aspp = AttentionStage(c4, 256, attn) if attn.mode == "replace" else ASPP(c4)
        self.context = context_block(256, attn)
        self.low_level = ConvBNReLU(c1, 48, 1)
        self.decoder = nn.Sequential(ConvBNReLU(256 + 48, 256), ConvBNReLU(256, 256))
        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        c1, _, _, c4 = self.backbone(x)
        y = resize_to(self.context(self.aspp(c4)), c1)
        y = self.decoder(torch.cat([y, self.low_level(c1)], dim=1))
        return resize_to(self.classifier(y), x)
