"""One constructor for the token-layout attention layers, used by the DiT and segmentation builders.

    name            layer                                   options it uses
    mhla            MultiHeadLinearAttention                feature_map
    kvt             MultiHeadKvtAttention (top-k softmax)   topk
    convnn          MultiHeadConvNNAttention                convnn_k, convnn_type
    convnn-sampled  MultiHeadConvNNAttention_Sampled        convnn_k, convnn_type, num_samples, sampling, sample_padding
    convnn-fast     FastMultiHeadConvNNAttention (Triton)   convnn_k, convnn_type (standard | depthwise)

All take and return (B, N, C). kvt and the convnn layers build the full N x N score matrix, so their memory
grows with N^2 like softmax attention.
"""

TOKEN_ATTENTIONS = ("mhla", "kvt", "convnn", "convnn-sampled", "convnn-fast")


def build_token_attention(name, dim, num_heads, *, qkv_bias=True, feature_map="elu", topk=100, convnn_k=9,
                          convnn_type="depthwise", num_samples=32, sampling="random", sample_padding=0):
    if name == "mhla":
        from .MHLA import MultiHeadLinearAttention
        return MultiHeadLinearAttention(dim, num_heads, qkv_bias=qkv_bias, feature_map=feature_map)
    if name == "kvt":
        from .KvtAttention import MultiHeadKvtAttention
        return MultiHeadKvtAttention(dim, num_heads, qkv_bias=qkv_bias, topk=topk)
    if name == "convnn":
        from .ConvNN import MultiHeadConvNNAttention
        return MultiHeadConvNNAttention(dim, num_heads, 0.0, convnn_k, convolution_type=convnn_type)
    if name == "convnn-sampled":
        from .ConvNN import MultiHeadConvNNAttention_Sampled
        return MultiHeadConvNNAttention_Sampled(dim, num_heads, 0.0, convnn_k, num_samples, sampling_type=sampling,
                                                sample_padding=sample_padding, convolution_type=convnn_type)
    if name == "convnn-fast":
        if convnn_type not in ("standard", "depthwise"):
            raise ValueError(f"convnn-fast supports convnn_type 'standard' or 'depthwise', got {convnn_type!r}")
        try:
            from .FastConvNN import FastMultiHeadConvNNAttention
        except ImportError as e:
            raise ImportError("convnn-fast needs triton (pip install triton) and a CUDA GPU") from e
        return FastMultiHeadConvNNAttention(dim, num_heads, 0.0, convnn_k, convolution_type=convnn_type)
    raise ValueError(f"unknown token attention {name!r}; expected one of {TOKEN_ATTENTIONS}")
