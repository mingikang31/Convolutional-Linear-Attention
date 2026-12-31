"""Segmentation models and the model/attention command-line options shared by train.py and evaluate.py.

    unet            U-Net (Ronneberger et al. 2015), from scratch
    fcn8s           FCN-8s (Long et al. 2015), ResNet backbone
    segnet          SegNet (Badrinarayanan et al. 2017), VGG16-BN backbone
    pspnet          PSPNet (Zhao et al. 2017), dilated ResNet backbone
    deeplabv3plus   DeepLabV3+ (Chen et al. 2018), dilated ResNet backbone
    segformer-b0/b1/b2  SegFormer (Xie et al. 2021), channel-first, from scratch

--attention selects the attention: none | mha | cla | mhla | kvt | convnn | convnn-sampled | convnn-fast.
--attn-mode says where it goes in the CNNs (SegFormer is all attention and ignores it):
    insert   (default) transformer blocks after the lowest-resolution features (U-Net: also --attn-levels decoder
             stages); attention none = the plain CNN
    replace  attention instead of convolutions: U-Net's DoubleConvs at the lowest --attn-levels resolutions,
             DeepLabV3+'s ASPP, PSPNet's pyramid pooling; attention none = the same stage without spatial mixing.
             Their FFN is pointwise unless --attn-ffn mix (MixFFN, a 3x3 depthwise conv: then the stage also
             mixes space outside the attention)
See models/blocks.py.
"""

import argparse
import os
import sys
from pathlib import Path

# The attention layers live in <repo>/Module; set CLA_REPO if this folder was copied elsewhere.
_REPO = os.environ.get("CLA_REPO", str(Path(__file__).resolve().parents[2]))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from .blocks import ATTENTIONS, AttentionConfig, init_attention_projections  # noqa: E402
from .deeplabv3plus import DeepLabV3Plus  # noqa: E402
from .fcn import FCN8s  # noqa: E402
from .pspnet import PSPNet  # noqa: E402
from .segformer import SegFormer  # noqa: E402
from .segnet import SegNet  # noqa: E402
from .unet import UNet  # noqa: E402

MODELS = ("unet", "fcn8s", "segnet", "pspnet", "deeplabv3plus", "segformer-b0", "segformer-b1", "segformer-b2")
REPLACE_MODELS = ("unet", "pspnet", "deeplabv3plus")   # models with a conv stage --attn-mode replace can swap out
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
                        "softmax) | convnn | convnn-sampled | convnn-fast (Triton) | flick. Default: none, or cla for segformer")
    g.add_argument("--attn-same-init", "--segformer-same-init", dest="attn_same_init",
                   action=argparse.BooleanOptionalAction, default=True,
                   help="same projection init (truncated normal, std 0.02) for every attention type, and in segformer a "
                        "LayerNorm after mha's K/V reduction; --no-attn-same-init reproduces the runs before 2026-12-23")
    g.add_argument("--attn-mode", choices=["insert", "replace"], default="insert",
                   help="insert: attention blocks after the convs; replace: attention stages instead of the convs "
                        f"({', '.join(REPLACE_MODELS)})")
    g.add_argument("--attn-head-dim", type=int, default=64, help="heads = channels // head-dim (not segformer)")
    g.add_argument("--attn-depth", type=int, default=None,
                   help="transformer blocks per insertion point or replaced stage (not segformer). "
                        "Default: 1 for insert, 2 for replace (a DoubleConv has two 3x3 convs)")
    g.add_argument("--attn-levels", type=int, default=1,
                   help="unet: lowest resolution levels that get attention (1 = bottleneck, 2 = also 1/8, ...). "
                        "insert: bottleneck and decoder stages; replace: encoder, bottleneck and decoder stages")
    g.add_argument("--attn-feature-map", choices=["elu", "relu", "softmax", "focused"], default="elu",
                   help="mhla / cla")
    g.add_argument("--attn-backend", choices=["einsum", "conv"], default="einsum",
                   help="cla: batched matmul or grouped 1x1 conv")
    g.add_argument("--attn-num-blocks", type=int, default=0, help="cla: block-mixed context on an n x n grid (0 = off)")
    g.add_argument("--attn-local-kernel", type=int, default=0, help="cla: depthwise-conv local branch (0 = off)")
    g.add_argument("--attn-kv-stride", type=int, default=1, help="mha / cla: strided K/V projection")
    g.add_argument("--attn-dynamic-kernel", type=int, default=1,
                   help="cla: spatial size of the dynamic kernel (1 = pointwise); needs kv-stride 1 and no blocks")
    g.add_argument("--attn-ffn", choices=["pointwise", "mix"], default="pointwise",
                   help="FFN of the replace-mode attention stages: pointwise (1x1 convs) or mix (MixFFN: 1x1 -> 3x3 "
                        "depthwise -> GELU -> 1x1). Insert-mode blocks and SegFormer always use MixFFN")
    g.add_argument("--attn-topk", type=int, default=100, help="kvt: keys kept per query")
    g.add_argument("--attn-convnn-k", type=int, default=9, help="convnn*: neighbors per query (= conv kernel size)")
    g.add_argument("--attn-convnn-type", choices=["standard", "depthwise", "depthwise-separable"], default="depthwise",
                   help="convnn*: convolution over the neighbors (convnn-fast: standard or depthwise)")
    g.add_argument("--attn-num-samples", type=int, default=32, help="convnn-sampled: keys sampled per forward pass")
    g.add_argument("--attn-sampling", choices=["random", "spatial"], default="random", help="convnn-sampled")
    g.add_argument("--attn-sample-padding", type=int, default=0,
                   help="convnn-sampled: spatial sampling skips this many tokens at both ends")
    # Same names and defaults as Diffusion/DiT/model_config.py and 3D-problems/models
    g.add_argument("--attn-flick-readout", choices=["sector", "conv", "static"], default="sector",
                   help="flick: regional summaries, k x k input-dependent conv, or a learned static conv (control)")
    g.add_argument("--attn-flick-k", type=int, default=1, help="flick: regions per axis, or conv kernel size")
    g.add_argument("--attn-flick-reduction", type=int, default=0,
                   help="flick: pool K/V to at most this many positions per axis first (0 = FLICK's default)")
    g.add_argument("--attn-flick-phi", choices=["elu1", "relu", "relu2", "relu_l2", "identity", "relu_pow_norm"],
                   default="elu1", help="flick: feature map; relu_pow_norm mixes the images of a batch")


# AttentionConfig field -> argparse dest
_ATTN_FIELDS = {
    "head_dim": "attn_head_dim", "feature_map": "attn_feature_map", "backend": "attn_backend",
    "num_blocks": "attn_num_blocks", "local_kernel": "attn_local_kernel", "kv_stride": "attn_kv_stride",
    "dynamic_kernel": "attn_dynamic_kernel", "stage_ffn": "attn_ffn",
    "mode": "attn_mode", "topk": "attn_topk", "convnn_k": "attn_convnn_k", "convnn_type": "attn_convnn_type",
    "num_samples": "attn_num_samples", "sampling": "attn_sampling", "sample_padding": "attn_sample_padding",
    "flick_readout": "attn_flick_readout", "flick_k": "attn_flick_k", "flick_reduction": "attn_flick_reduction",
    "flick_phi": "attn_flick_phi",
}


def attention_config(args):
    """Options missing from args (a checkpoint that predates them) keep AttentionConfig's defaults."""
    segformer = args.model.startswith("segformer")
    attention = args.attention or ("cla" if segformer else "none")
    fields = {field: getattr(args, dest) for field, dest in _ATTN_FIELDS.items() if hasattr(args, dest)}
    if segformer:
        fields["mode"] = "insert"
    elif fields.get("mode") == "replace" and args.model not in REPLACE_MODELS:
        raise ValueError(f"--attn-mode replace works with {', '.join(REPLACE_MODELS)}, not {args.model}")
    depth = getattr(args, "attn_depth", None)
    fields["depth"] = depth if depth is not None else (2 if fields.get("mode") == "replace" else 1)
    return AttentionConfig(attention=attention, **fields)


def same_init(args):
    """Checkpoints from before the option existed: False. The first SegFormer runs stored it as segformer_same_init."""
    return getattr(args, "attn_same_init", getattr(args, "segformer_same_init", False))


def build_model(args, num_classes, pretrained_backbone=None):
    """pretrained_backbone overrides args (evaluate.py passes False: the weights come from the checkpoint)."""
    model = _build_model(args, num_classes, pretrained_backbone)
    if same_init(args):
        init_attention_projections(model)
    return model


def _build_model(args, num_classes, pretrained_backbone):
    attn = attention_config(args)
    pretrained = args.pretrained_backbone if pretrained_backbone is None else pretrained_backbone
    if args.model == "unet":
        return UNet(num_classes, attn, attn_levels=args.attn_levels)
    if args.model in _RESNET_MODELS:
        return _RESNET_MODELS[args.model](num_classes, attn, backbone=args.backbone, pretrained_backbone=pretrained)
    if args.model == "segnet":
        return SegNet(num_classes, attn, pretrained_backbone=pretrained)
    if args.model.startswith("segformer"):
        return SegFormer(num_classes, attn, variant=args.model.split("-")[1],
                         same_init=same_init(args))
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
    if attn.mode == "replace":
        tag = f"rep-{tag}"
    if attn.attention in ("mhla", "cla") and attn.feature_map != "elu":
        tag += f"-{attn.feature_map}"
    if attn.attention == "cla":
        tag += f"-blk{attn.num_blocks}" if attn.num_blocks else ""
        tag += f"-loc{attn.local_kernel}" if attn.local_kernel else ""
        tag += f"-dyn{attn.dynamic_kernel}" if attn.dynamic_kernel != 1 else ""
        tag += "-convbk" if attn.backend == "conv" else ""
    if attn.attention == "flick":
        tag += f"-{attn.flick_readout}{attn.flick_k}"
        tag += f"-r{attn.flick_reduction}" if attn.flick_reduction else ""
        tag += f"-{attn.flick_phi}" if attn.flick_phi != "elu1" else ""
    if attn.attention == "kvt":
        tag += f"-top{attn.topk}"
    if attn.attention.startswith("convnn"):
        tag += f"-k{attn.convnn_k}-{attn.convnn_type}"
    if attn.attention == "convnn-sampled":
        tag += f"-{attn.sampling}{attn.num_samples}"
    if attn.mode == "replace" or attn.attention != "none":
        tag += f"-d{attn.depth}" if attn.depth != (2 if attn.mode == "replace" else 1) else ""
        tag += f"-hd{attn.head_dim}" if attn.head_dim != 64 and attn.attention != "none" else ""
        tag += f"-kv{attn.kv_stride}" if attn.kv_stride != 1 else ""
        tag += "-mixffn" if attn.mode == "replace" and attn.stage_ffn == "mix" else ""
    if args.model == "unet" and (attn.attention != "none" or attn.mode == "replace") and args.attn_levels > 1:
        tag += f"-lv{args.attn_levels}"
    return tag
