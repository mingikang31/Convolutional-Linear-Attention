"""SegNet (Badrinarayanan et al. 2017): VGG16-BN encoder; the decoder upsamples with the encoder's max-pool indices."""

import torch.nn as nn
import torch.nn.functional as F

from .backbones import vgg16_bn_stages
from .blocks import AttentionConfig, ConvBNReLU, context_block

# (input channels, output channels of each conv) of decoder stages 5..1, mirroring the encoder
_DECODER = [(512, [512, 512, 512]), (512, [512, 512, 256]), (256, [256, 256, 128]), (128, [128, 64]), (64, [64])]


class SegNet(nn.Module):
    """Input height and width must be divisible by 32."""
    def __init__(self, num_classes, attn: AttentionConfig = AttentionConfig(), pretrained_backbone=True):
        super().__init__()
        self.encoder = vgg16_bn_stages(pretrained_backbone)
        self.context = context_block(512, attn)
        self.decoder = nn.ModuleList()
        for cin, couts in _DECODER:
            layers, c = [], cin
            for cout in couts:
                layers.append(ConvBNReLU(c, cout))
                c = cout
            self.decoder.append(nn.Sequential(*layers))
        self.head = nn.Conv2d(64, num_classes, 3, padding=1)

    def forward(self, x):
        pools = []
        for stage in self.encoder:
            x = stage(x)
            size = x.shape[-2:]
            x, idx = F.max_pool2d(x, 2, 2, return_indices=True)
            pools.append((idx, size))
        x = self.context(x)
        for stage, (idx, size) in zip(self.decoder, reversed(pools)):
            x = stage(F.max_unpool2d(x, idx, 2, 2, output_size=size))
        return self.head(x)
