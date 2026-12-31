"""3D models and the attention command-line options shared by train_seg.py and train_video.py.

    unet3d   3D U-Net (nnU-Net conventions), attention inserted after or replacing its convs
    unetr    UNETR: ViT encoder on 3D patches + conv decoder (the original flattens: --attention mha)
    stt      space-time transformer for video prediction (ViViT / TimeSformer-style encoder as a predictor)

--attention none | mha | cla | flick | mhla | kvt | convnn | convnn-sampled | convnn-fast (models/blocks.py)
--attn-pattern joint | divided (TimeSformer: time then space), --attn-mode insert | replace (unet3d)
--attn-ffn pointwise | mix (MixFFN: a 3x3x3 depthwise conv in every transformer block's feed-forward)
"""

import os
import sys
from pathlib import Path

# The attention layers live in <repo>/Module; set CLA_REPO if this folder was copied elsewhere.
_REPO = os.environ.get("CLA_REPO", str(Path(__file__).resolve().parents[2]))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from .blocks import ATTENTIONS, AttentionConfig, count_parameters  # noqa: E402
from .unet3d import UNet3D  # noqa: E402
from .unetr import SIZES as UNETR_SIZES, UNETR  # noqa: E402
from .video import SpaceTimeTransformer  # noqa: E402

SEG_MODELS = ("unet3d", "unetr")
VIDEO_MODELS = ("stt",)

# AttentionConfig field -> argparse dest
_ATTN_FIELDS = {
    "pattern": "attn_pattern", "mode": "attn_mode", "head_dim": "attn_head_dim", "feature_map": "attn_feature_map",
    "backend": "attn_backend", "num_blocks": "attn_num_blocks", "local_kernel": "attn_local_kernel",
    "qkv_kernel": "attn_qkv_kernel", "kv_stride": "attn_kv_stride", "dynamic_kernel": "attn_dynamic_kernel",
    "ffn": "attn_ffn", "topk": "attn_topk", "convnn_k": "attn_convnn_k",
    "convnn_type": "attn_convnn_type", "num_samples": "attn_num_samples", "sampling": "attn_sampling",
    "flick_readout": "attn_flick_readout", "flick_k": "attn_flick_k", "flick_reduction": "attn_flick_reduction",
    "flick_phi": "attn_flick_phi",
}


def add_attention_args(parser):
    g = parser.add_argument_group("attention")
    g.add_argument("--attention", choices=ATTENTIONS, default=None,
                   help="none | mha (softmax; flattens to tokens) | cla (CLA3d; no flattening) | flick | mhla | kvt | convnn | "
                        "convnn-sampled | convnn-fast. Default: mha for unetr / stt, none for unet3d")
    g.add_argument("--attn-pattern", choices=["joint", "divided"], default="joint",
                   help="joint: one attention over all T*H*W positions; divided: TimeSformer's time-then-space")
    g.add_argument("--attn-mode", choices=["insert", "replace"], default="insert",
                   help="unet3d: attention after the convs (insert) or instead of them (replace)")
    g.add_argument("--attn-levels", type=int, default=1, help="unet3d: lowest resolution levels with attention")
    g.add_argument("--attn-depth", type=int, default=None,
                   help="unet3d: blocks per insertion point / replaced stage (default 1 insert, 2 replace)")
    g.add_argument("--attn-head-dim", type=int, default=64, help="heads = channels // head-dim (not unetr)")
    g.add_argument("--attn-feature-map", choices=["elu", "relu", "softmax", "focused", "performer"], default="elu",
                   help="mhla / cla")
    g.add_argument("--attn-backend", choices=["einsum", "conv"], default="einsum", help="cla")
    g.add_argument("--attn-num-blocks", type=int, nargs="+", default=[],
                   help="cla: block-mixed context grid: n (n^3 blocks) or nT nH nW (e.g. 1 2 2 when T is odd)")
    g.add_argument("--attn-local-kernel", type=int, default=0, help="cla / mha / mhla: depthwise-conv local branch on V")
    g.add_argument("--attn-qkv-kernel", type=int, default=1, help="cla: kernel of the Q/K/V projection convs")
    g.add_argument("--attn-kv-stride", type=int, default=1, help="cla: strided K/V projection")
    g.add_argument("--attn-dynamic-kernel", type=int, default=1,
                   help="cla: spatial size of the dynamic kernel (1 = pointwise); needs kv-stride 1 and no blocks")
    g.add_argument("--attn-ffn", choices=["pointwise", "mix"], default="pointwise",
                   help="feed-forward of every transformer block: pointwise (1x1x1 convs) or mix (MixFFN: 1x1x1 -> "
                        "3x3x3 depthwise -> GELU -> 1x1x1)")
    g.add_argument("--attn-topk", type=int, default=100, help="kvt")
    g.add_argument("--attn-convnn-k", type=int, default=9, help="convnn*")
    g.add_argument("--attn-convnn-type", choices=["standard", "depthwise", "depthwise-separable"], default="depthwise")
    g.add_argument("--attn-num-samples", type=int, default=32, help="convnn-sampled")
    g.add_argument("--attn-sampling", choices=["random", "spatial"], default="random", help="convnn-sampled")
    # Same names and defaults as Diffusion/DiT/model_config.py
    g.add_argument("--attn-flick-readout", choices=["sector", "conv", "static"], default="sector",
                   help="flick: regional summaries, k^3 input-dependent conv, or a learned static conv (control)")
    g.add_argument("--attn-flick-k", type=int, default=1, help="flick: regions per axis, or conv kernel size")
    g.add_argument("--attn-flick-reduction", type=int, default=0,
                   help="flick: pool K/V to at most this many positions per axis first (0 = FLICK's default)")
    g.add_argument("--attn-flick-phi", choices=["elu1", "relu", "relu2", "relu_l2", "identity", "relu_pow_norm"],
                   default="elu1", help="flick: feature map; relu_pow_norm mixes the samples of a batch")


def add_seg_model_args(parser):
    g = parser.add_argument_group("model")
    g.add_argument("--model", choices=SEG_MODELS, default="unet3d")
    g.add_argument("--base-channels", type=int, default=32, help="unet3d")
    g.add_argument("--unetr-size", choices=list(UNETR_SIZES), default="base", help="unetr encoder (paper: base)")
    g.add_argument("--patch-size", type=int, default=16, help="unetr: 16 (paper), 8 or 4")
    g.add_argument("--drop-path", type=float, default=0.0)
    add_attention_args(parser)


def add_video_model_args(parser):
    g = parser.add_argument_group("model")
    g.add_argument("--model", choices=VIDEO_MODELS, default="stt")
    g.add_argument("--dim", type=int, default=256)
    g.add_argument("--depth", type=int, default=8)
    g.add_argument("--tubelet", type=int, nargs=3, default=[2, 4, 4], metavar=("T", "H", "W"))
    g.add_argument("--drop-path", type=float, default=0.0)
    add_attention_args(parser)


def attention_config(args):
    """Options missing from args (an older checkpoint) keep AttentionConfig's defaults."""
    attention = args.attention or ("none" if args.model == "unet3d" else "mha")
    fields = {f: getattr(args, d) for f, d in _ATTN_FIELDS.items() if hasattr(args, d)}
    fields["num_blocks"] = tuple(fields.get("num_blocks") or ())
    if args.model != "unet3d":
        fields["mode"] = "insert"
    depth = getattr(args, "attn_depth", None)
    fields["depth"] = depth if depth is not None else (2 if fields.get("mode") == "replace" else 1)
    return AttentionConfig(attention=attention, **fields)


def build_seg_model(args, num_classes, in_channels, crop_size):
    attn = attention_config(args)
    if args.model == "unet3d":
        return UNet3D(num_classes, in_channels, attn, base_channels=args.base_channels, attn_levels=args.attn_levels)
    return UNETR(num_classes, in_channels, img_size=crop_size, patch_size=args.patch_size, size=args.unetr_size,
                 attn=attn, drop_path=args.drop_path)


def build_video_model(args, in_frames, frame_size, channels=1):
    return SpaceTimeTransformer(in_frames, in_frames, frame_size, channels, tuple(args.tubelet), args.dim, args.depth,
                                attention_config(args), drop_path=args.drop_path)


def describe(args):
    """Short run tag, e.g. 'cla-blk2', 'mha-divided', 'rep-cla-lv2', 'p8-cla'."""
    attn = attention_config(args)
    tag = attn.attention
    if attn.mode == "replace":
        tag = f"rep-{tag}"
    if attn.attention != "none" and attn.pattern == "divided":
        tag += "-divided"
    if attn.attention in ("mhla", "cla") and attn.feature_map != "elu":
        tag += f"-{attn.feature_map}"
    if attn.attention == "cla":
        tag += f"-blk{'x'.join(map(str, attn.num_blocks))}" if attn.num_blocks else ""
    if attn.attention in ("cla", "mha", "mhla"):
        tag += f"-loc{attn.local_kernel}" if attn.local_kernel else ""
    if attn.attention == "cla":
        tag += f"-qkv{attn.qkv_kernel}" if attn.qkv_kernel != 1 else ""
        tag += f"-kv{attn.kv_stride}" if attn.kv_stride != 1 else ""
        tag += f"-dyn{attn.dynamic_kernel}" if attn.dynamic_kernel != 1 else ""
        tag += "-convbk" if attn.backend == "conv" else ""
    if attn.attention == "flick":
        tag += f"-{attn.flick_readout}{attn.flick_k}"
        tag += f"-r{attn.flick_reduction}" if attn.flick_reduction else ""
        tag += f"-{attn.flick_phi}" if attn.flick_phi != "elu1" else ""
    if attn.attention == "kvt":
        tag += f"-top{attn.topk}"
    if attn.attention.startswith("convnn"):
        tag += f"-k{attn.convnn_k}"
    if attn.attention == "convnn-sampled":
        tag += f"-s{attn.num_samples}"
    if attn.ffn == "mix":
        tag += "-mixffn"
    if args.model == "unet3d" and (attn.attention != "none" or attn.mode == "replace") and args.attn_levels > 1:
        tag += f"-lv{args.attn_levels}"
    if args.model == "unetr":
        tag = f"p{args.patch_size}-{args.unetr_size}-{tag}"
    if args.model == "stt":
        tag = f"t{'x'.join(map(str, args.tubelet))}-{tag}"
    return tag


__all__ = ["SEG_MODELS", "VIDEO_MODELS", "add_seg_model_args", "add_video_model_args", "attention_config",
           "build_seg_model", "build_video_model", "count_parameters", "describe"]
