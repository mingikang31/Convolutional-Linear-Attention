"""Attention layers for the Convolutional Linear Attention project.

    from Module import CLA2d, MultiHeadLinearAttention, MultiHeadAttention

    channel-first (B, C, *S):  ConvLinearAttention / CLA1d / CLA2d / CLA3d, ConvMultiHeadAttention
    tokens (B, N, C):          MultiHeadAttention, MultiHeadLinearAttention, MultiHeadKvtAttention,
                               MultiHeadConvNNAttention, MultiHeadConvNNAttention_Sampled,
                               FastMultiHeadConvNNAttention (Triton kernels: needs triton and a CUDA GPU;
                               imported only when it is first used)

Scripts that live in a subdirectory (Segmentation/, Diffusion/DiT/) need the repo root
on sys.path first, e.g. `sys.path.insert(0, str(Path(__file__).resolve().parents[N]))`.
"""

from .CLA import CLA1d, CLA2d, CLA3d, ConvLinearAttention
from .ConvNN import MultiHeadConvNNAttention, MultiHeadConvNNAttention_Sampled
from .feature_maps import FEATURE_MAPS, FeatureMap, build_feature_map
from .KvtAttention import MultiHeadKvtAttention
from .MHA import ConvMultiHeadAttention, MultiHeadAttention
from .MHLA import MultiHeadLinearAttention

__all__ = [
    "ConvLinearAttention", "CLA1d", "CLA2d", "CLA3d",
    "MultiHeadLinearAttention",
    "MultiHeadAttention", "ConvMultiHeadAttention",
    "MultiHeadKvtAttention",
    "MultiHeadConvNNAttention", "MultiHeadConvNNAttention_Sampled", "FastMultiHeadConvNNAttention",
    "FeatureMap", "FEATURE_MAPS", "build_feature_map",
]


def __getattr__(name):
    if name == "FastMultiHeadConvNNAttention":  # importing it needs triton
        from .FastConvNN import FastMultiHeadConvNNAttention
        return FastMultiHeadConvNNAttention
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
