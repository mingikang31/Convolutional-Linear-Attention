"""ResNet and VGG encoders from torchvision, optionally with ImageNet weights."""

import torch.nn as nn
import torchvision

_RESNET_WEIGHTS = {"resnet50": "ResNet50_Weights", "resnet101": "ResNet101_Weights"}


class ResNetFeatures(nn.Module):
    """Returns the outputs of layer1..layer4: strides 4, 8, 16, 32 (16 and 32 become 8 when dilated)."""
    channels = (256, 512, 1024, 2048)

    def __init__(self, name="resnet50", pretrained=True, output_stride=32):
        super().__init__()
        if name not in _RESNET_WEIGHTS:
            raise ValueError(f"backbone must be one of {list(_RESNET_WEIGHTS)} (they support dilation), got {name!r}")
        dilation = {32: [False, False, False], 16: [False, False, True], 8: [False, True, True]}[output_stride]
        weights = getattr(torchvision.models, _RESNET_WEIGHTS[name]).IMAGENET1K_V2 if pretrained else None
        net = getattr(torchvision.models, name)(weights=weights, replace_stride_with_dilation=dilation)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4

    def forward(self, x):
        c1 = self.layer1(self.stem(x))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return c1, c2, c3, c4


def vgg16_bn_stages(pretrained=True):
    """The 5 conv stages of VGG16-BN (the max-pools are left out, so the caller can keep their indices)."""
    weights = torchvision.models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
    features = torchvision.models.vgg16_bn(weights=weights).features
    stages, current = [], []
    for layer in features:
        if isinstance(layer, nn.MaxPool2d):
            stages.append(nn.Sequential(*current))
            current = []
        else:
            current.append(layer)
    return nn.ModuleList(stages)
