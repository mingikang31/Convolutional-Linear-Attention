"""
Model registry and the attention command-line options shared by train.py, sample.py and sample_ddp.py.

    --attention   mha             softmax attention (original DiT layer; conv-projection softmax in FCDiT)
                  mhla            multi-head linear attention                          (DiT only)
                  cla             convolutional linear attention
                  kvt             top-k softmax attention (KVT)                        (DiT only)
                  convnn          ConvNN attention: top-k neighbors, then a conv        (DiT only)
                  convnn-sampled  ConvNN over a sampled subset of keys                  (DiT only)
                  convnn-fast     ConvNN with fused Triton kernels; needs triton + CUDA (DiT only)
                  flick           FLICK (Module/FLICK.py) with pointwise projections    (DiT only)

    option                 applies to            default
    --attn-feature-map     mhla, cla             elu      phi: elu (elu+1) | relu | softmax | focused | performer
    --attn-backend         cla                   einsum   apply the context as a bmm or a grouped 1x1 conv
    --attn-num-blocks      cla                   0        block-mixed context on an n x n grid (0 = global)
    --attn-local-kernel    cla                   0        depthwise-conv local branch on V (0 = off)
    --attn-qkv-kernel      cla                   1        kernel size of the Q/K/V projection convs
    --attn-kv-stride       cla                   1        stride (= kernel size) of the K/V projection conv
    --attn-kv-stride-type  cla                   depthwise  depthwise (starts as average pooling; same model size) |
                                                          full (one strided conv: DiT-B/2 grows from 130M parameters
                                                          to 172M at stride 2 and 342M at stride 4)
    --attn-dynamic-kernel  cla                   1        spatial size of the dynamic kernel (1 = pointwise); needs
                                                          kv-stride 1 and no blocks
    --attn-topk            kvt                   100      keys kept per query (all of them if fewer tokens)
    --attn-convnn-k        convnn*               9        neighbors per query = conv kernel size
    --attn-convnn-type     convnn*               depthwise  standard | depthwise | depthwise-separable
    --attn-num-samples     convnn-sampled        32       keys sampled per forward pass
    --attn-sampling        convnn-sampled        random   random | spatial
    --attn-sample-padding  convnn-sampled        0        spatial sampling: tokens skipped at both ends
    --attn-flick-readout   flick                 sector   sector (each query reads its own region) | conv (the summaries
                                                          are a k x k conv kernel) | static (learned conv, control)
    --attn-flick-k         flick                 1        regions per side, or kernel size of conv / static
    --attn-flick-reduction flick                 0        pool K/V to this grid first (0 = none; for conv: k, rank-1)
    --attn-flick-phi       flick                 elu1     feature map. relu_pow_norm, FLICK's own default, takes its norm
                                                          over the whole batch: images in a batch affect each other
    --ffn                  every attention       mlp      feed-forward of each block: mlp (original DiT: Linear -> GELU ->
                                                          Linear) | mix (MixFFN, as in SegFormer: a 3x3 depthwise conv on
                                                          the hidden layer, between the first Linear and the GELU)
    --attn-init            cla, convnn*, flick, FCDiT  fused    Q/K/V weight scale at the start of training: fused (that of
                                                          mha/mhla/kvt's single qkv layer) | legacy (runs before
                                                          2026-12-23, 1.15-1.41x larger). No effect on the others

train.py saves the resolved values in the checkpoint's "args". sample.py and sample_ddp.py read them
back, so a checkpoint is sampled with the attention it was trained with unless a flag overrides it.
Options missing from a checkpoint (it predates them) take their defaults; old checkpoints resolve to mha, to
--attn-init legacy and to --ffn mlp.
"""

from models import DiT_models
from models_fcdit import FCDiT_models

MODELS = {**DiT_models, **FCDiT_models}
ATTENTIONS = ("mha", "mhla", "cla", "kvt", "convnn", "convnn-sampled", "convnn-fast", "flick")
_CONVNN = ("convnn", "convnn-sampled", "convnn-fast")

# argparse dest -> (default, attentions it applies to, constructor kwarg, argparse type/choices, help)
OPTIONS = {
    "attn_feature_map": ("elu", ("mhla", "cla"), "feature_map", dict(choices=["elu", "relu", "softmax", "focused", "performer"]),
                         "feature map phi"),
    "attn_backend": ("einsum", ("cla",), "backend", dict(choices=["einsum", "conv"]),
                     "apply the context with a batched matmul or a grouped 1x1 conv"),
    "attn_num_blocks": (0, ("cla",), "num_blocks", dict(type=int),
                        "block-mixed context on an n x n grid of the latent; must divide it (0 = off)"),
    "attn_local_kernel": (0, ("cla",), "local_kernel_size", dict(type=int),
                          "odd kernel size of a depthwise-conv local branch on V (0 = off)"),
    "attn_qkv_kernel": (1, ("cla",), "qkv_kernel_size", dict(type=int),
                        "odd kernel size of the Q/K/V projection convs"),
    "attn_kv_stride": (1, ("cla",), "kv_stride", dict(type=int),
                       "stride (= kernel size) of the K/V projection conv; must divide the token grid"),
    "attn_kv_stride_type": ("depthwise", ("cla",), "kv_stride_type", dict(choices=["depthwise", "full"]),
                            "strided depthwise conv + pointwise projection, or one full strided conv"),
    "attn_dynamic_kernel": (1, ("cla",), "dynamic_kernel_size", dict(type=int),
                            "spatial size of the dynamic kernel (1 = pointwise)"),
    "attn_topk": (100, ("kvt",), "topk", dict(type=int), "keys kept per query"),
    "attn_convnn_k": (9, _CONVNN, "convnn_k", dict(type=int), "neighbors per query (= conv kernel size)"),
    "attn_convnn_type": ("depthwise", _CONVNN, "convnn_type",
                         dict(choices=["standard", "depthwise", "depthwise-separable"]), "convolution over neighbors"),
    "attn_num_samples": (32, ("convnn-sampled",), "num_samples", dict(type=int), "keys sampled per forward pass"),
    "attn_sampling": ("random", ("convnn-sampled",), "sampling", dict(choices=["random", "spatial"]),
                      "how keys are sampled"),
    "attn_sample_padding": (0, ("convnn-sampled",), "sample_padding", dict(type=int),
                            "spatial sampling: tokens skipped at both ends"),
    "attn_flick_readout": ("sector", ("flick",), "readout", dict(choices=["sector", "conv", "static"]),
                           "regional summaries, k x k dynamic conv, or a learned static conv (control)"),
    "attn_flick_k": (1, ("flick",), "k", dict(type=int), "regions per side, or conv kernel size"),
    "attn_flick_reduction": (0, ("flick",), "reduction", dict(type=int), "pool K/V to this grid size first (0 = FLICK's default)"),
    "attn_flick_phi": ("elu1", ("flick",), "phi",
                       dict(choices=["elu1", "relu", "relu2", "relu_l2", "identity", "relu_pow_norm"]),
                       "feature map; relu_pow_norm mixes the images of a batch"),
}


ATTN_INITS = ("fused", "legacy")
FFNS = ("mlp", "mix")


def default_attention(model_name):
    return "cla" if model_name.startswith("FCDiT") else "mha"


def add_attention_args(parser):
    g = parser.add_argument_group("attention (defaults: from the checkpoint when sampling; see model_config.py)")
    g.add_argument("--attention", type=str, choices=ATTENTIONS, default=None,
                   help="Default: mha for DiT-*, cla for FCDiT-*.")
    g.add_argument("--attn-init", choices=ATTN_INITS, default=None,
                   help="Q/K/V weight scale at the start of training: fused = the same for every attention type, "
                        "legacy = runs before 2026-12-23 (default fused; legacy for checkpoints without the option)")
    g.add_argument("--ffn", choices=FFNS, default=None,
                   help="feed-forward of each block: mlp (original) or mix (MixFFN: 3x3 depthwise conv on the hidden "
                        "layer) (default mlp)")
    for dest, (default, users, _, kind, help_text) in OPTIONS.items():
        g.add_argument("--" + dest.replace("_", "-"), default=None, **kind,
                       help=f"{', '.join(users)}: {help_text} (default {default})")


def resolve_attention_args(args, ckpt_args=None):
    """Fill unset attention options in place: command line > checkpoint args > defaults."""
    defaults = {"attention": default_attention(args.model), **{k: v[0] for k, v in OPTIONS.items()}}
    for name, default in defaults.items():
        if getattr(args, name) is None:
            saved = getattr(ckpt_args, name, None) if ckpt_args is not None else None
            setattr(args, name, default if saved is None else saved)
    if args.attn_init is None:
        args.attn_init = "fused" if ckpt_args is None else getattr(ckpt_args, "attn_init", "legacy")
    if args.ffn is None:
        args.ffn = getattr(ckpt_args, "ffn", None) or "mlp"
    unused = [f"--{dest.replace('_', '-')}" for dest, (default, users, *_) in OPTIONS.items()
              if args.attention not in users and getattr(args, dest) != default]
    if unused:
        raise ValueError(f"{', '.join(unused)} do not apply to --attention {args.attention}")
    return args


def attention_kwargs(args):
    """Constructor kwargs for the attention layer selected by (resolved) args."""
    kwargs = {kwarg: getattr(args, dest) for dest, (_, users, kwarg, *_) in OPTIONS.items() if args.attention in users}
    if "num_blocks" in kwargs:
        kwargs["num_blocks"] = kwargs["num_blocks"] or None
    return kwargs


def attention_summary(args):
    parts = [args.attention] + [f"{k}={v}" for k, v in attention_kwargs(args).items()]
    if args.model.startswith("FCDiT") or args.attention not in ("mha", "mhla", "kvt"):  # separate Q/K/V layers
        parts.append(f"init={args.attn_init}")
    if args.ffn != "mlp":
        parts.append(f"ffn={args.ffn}")
    return " ".join(parts)


def build_model(args, latent_size):
    return MODELS[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        attention=args.attention,
        attn_kwargs=attention_kwargs(args),
        attn_init=args.attn_init,
        ffn=args.ffn,
    )
