"""Segmentation models and the model/attention command-line options shared by train.py and evaluate.py.

    unet            U-Net (Ronneberger et al. 2015), from scratch
    fcn8s           FCN-8s (Long et al. 2015), ResNet backbone
    segnet          SegNet (Badrinarayanan et al. 2017), VGG16-BN backbone
    pspnet          PSPNet (Zhao et al. 2017), dilated ResNet backbone
    deeplabv3plus   DeepLabV3+ (Chen et al. 2018), dilated ResNet backbone
    segformer-b0/b1/b2  SegFormer (Xie et al. 2021), channel-first, from scratch

--attention adds attention to the CNNs at their lowest-resolution features (U-Net: also --attn-levels decoder
stages) and selects the attention inside SegFormer: none | mha | cla | mhla | kvt | convnn | convnn-sampled |
convnn-fast. See models/blocks.py.
"""

import argparse
import os
import sys
from pathlib import Path

# The attention layers live in <repo>/Module; set CLA_REPO if this folder was copied elsewhere.
_REPO = os.environ.get("CLA_REPO", str(Path(__file__).resolve().parents[2]))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from .blocks import ATTENTIONS, AttentionConfig  # noqa: E402
from .deeplabv3plus import DeepLabV3Plus  # noqa: E402
from .fcn import FCN8s  # noqa: E402
from .pspnet import PSPNet  # noqa: E402
from .segformer import SegFormer  # noqa: E402
from .segnet import SegNet  # noqa: E402
from .unet import UNet  # noqa: E402

MODELS = ("unet", "fcn8s", "segnet", "pspnet", "deeplabv3plus", "segformer-b0", "segformer-b1", "segformer-b2")
_RESNET_MODELS = {"fcn8s": FCN8s, "pspnet": PSPNet, "deeplabv3plus": DeepLabV3Plus}


def add_model_args(parser):
    g = parser.add_argument_group("model")
    g.add_argument("--model", choices=MODELS, default="unet")
    g.add_argument("--backbone", choices=["resnet50", "resnet101"], default="resnet50",
                   help="fcn8s / pspnet / deeplabv3plus")
    g.add_argument("--pretrained-backbone", action=argparse.BooleanOptionalAction, default=True,
                   help="ImageNet weights for the ResNet / VGG backbones (not used by unet and segformer)")
    g = parser.add_argument_group("attention")
    g.add_argument("--attention", choices=ATTENTIONS, default=None,
                   help="none | mha (softmax) | cla (convolutional linear) | mhla (multi-head linear) | kvt (top-k "
                        "softmax) | convnn | convnn-sampled | convnn-fast (Triton). Default: none, or cla for segformer")
    g.add_argument("--attn-head-dim", type=int, default=64, help="heads = channels // head-dim (not segformer)")
    g.add_argument("--attn-depth", type=int, default=1, help="transformer blocks per insertion point (not segformer)")
    g.add_argument("--attn-levels", type=int, default=1,
                   help="unet: attention at the bottleneck (1) and also at the next n-1 decoder stages")
    g.add_argument("--attn-feature-map", choices=["elu", "relu", "softmax", "focused"], default="elu",
                   help="mhla / cla")
    g.add_argument("--attn-backend", choices=["einsum", "conv"], default="einsum",
                   help="cla: batched matmul or grouped 1x1 conv")
    g.add_argument("--attn-num-blocks", type=int, default=0, help="cla: block-mixed context on an n x n grid (0 = off)")
    g.add_argument("--attn-local-kernel", type=int, default=0, help="cla: depthwise-conv local branch (0 = off)")
    g.add_argument("--attn-kv-stride", type=int, default=1, help="mha / cla: strided K/V projection")
    g.add_argument("--attn-topk", type=int, default=100, help="kvt: keys kept per query")
    g.add_argument("--attn-convnn-k", type=int, default=9, help="convnn*: neighbors per query (= conv kernel size)")
    g.add_argument("--attn-convnn-type", choices=["standard", "depthwise", "depthwise-separable"], default="depthwise",
                   help="convnn*: convolution over the neighbors (convnn-fast: standard or depthwise)")
    g.add_argument("--attn-num-samples", type=int, default=32, help="convnn-sampled: keys sampled per forward pass")
    g.add_argument("--attn-sampling", choices=["random", "spatial"], default="random", help="convnn-sampled")
    g.add_argument("--attn-sample-padding", type=int, default=0,
                   help="convnn-sampled: spatial sampling skips this many tokens at both ends")


# AttentionConfig field -> argparse dest
_ATTN_FIELDS = {
    "head_dim": "attn_head_dim", "feature_map": "attn_feature_map", "backend": "attn_backend",
    "num_blocks": "attn_num_blocks", "local_kernel": "attn_local_kernel", "kv_stride": "attn_kv_stride",
    "depth": "attn_depth", "topk": "attn_topk", "convnn_k": "attn_convnn_k", "convnn_type": "attn_convnn_type",
    "num_samples": "attn_num_samples", "sampling": "attn_sampling", "sample_padding": "attn_sample_padding",
}


def attention_config(args):
    """Options missing from args (a checkpoint that predates them) keep AttentionConfig's defaults."""
    attention = args.attention or ("cla" if args.model.startswith("segformer") else "none")
    return AttentionConfig(attention=attention, **{field: getattr(args, dest) for field, dest in _ATTN_FIELDS.items()
                                                   if hasattr(args, dest)})


def build_model(args, num_classes, pretrained_backbone=None):
    """pretrained_backbone overrides args (evaluate.py passes False: the weights come from the checkpoint)."""
    attn = attention_config(args)
    pretrained = args.pretrained_backbone if pretrained_backbone is None else pretrained_backbone
    if args.model == "unet":
        return UNet(num_classes, attn, attn_levels=args.attn_levels)
    if args.model in _RESNET_MODELS:
        return _RESNET_MODELS[args.model](num_classes, attn, backbone=args.backbone, pretrained_backbone=pretrained)
    if args.model == "segnet":
        return SegNet(num_classes, attn, pretrained_backbone=pretrained)
    if args.model.startswith("segformer"):
        return SegFormer(num_classes, attn, variant=args.model.split("-")[1])
    raise ValueError(f"unknown model {args.model!r}")


def backbone_parameters(model):
    """Parameters of a pretrained backbone (trained with a lower learning rate), or an empty list."""
    for name in ("backbone", "encoder"):
        if hasattr(model, name) and not isinstance(model, UNet):
            return list(getattr(model, name).parameters())
    return []


def describe(args):
    attn = attention_config(args)
    tag = attn.attention
    if attn.attention in ("mhla", "cla") and attn.feature_map != "elu":
        tag += f"-{attn.feature_map}"
    if attn.attention == "cla":
        tag += f"-blk{attn.num_blocks}" if attn.num_blocks else ""
        tag += f"-loc{attn.local_kernel}" if attn.local_kernel else ""
    if attn.attention == "kvt":
        tag += f"-top{attn.topk}"
    if attn.attention.startswith("convnn"):
        tag += f"-k{attn.convnn_k}-{attn.convnn_type}"
    if attn.attention == "convnn-sampled":
        tag += f"-{attn.sampling}{attn.num_samples}"
    if args.model == "unet" and attn.attention != "none" and args.attn_levels > 1:
        tag += f"-lv{args.attn_levels}"
    return tag
