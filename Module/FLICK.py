"""Usage examples for FLICKAttention (flick-experiments/flick.py).

Run from flick-experiments/ (so `import flick` works):  python flick_examples.py
"""
import torch
from flick import FLICKAttention, ExactLinearAttention, FLICK_TransformerBlock

torch.manual_seed(0)
B, C, H, W = 2, 64, 16, 16
x = torch.randn(B, C, H, W)

# Every *_dilation_factor defaults to 1, which means dilation = internal_resolution[0]
# (a receptive field spanning the whole map). Set them to 0 for ordinary convolutions.
NO_DILATION = dict(
    query_projection_dilation_factor=0,
    key_projection_dilation_factor=0,
    value_projection_dilation_factor=0,
    kv_dilation_factor=0,
    head_unification_dilation_factor=0,
)
# 1x1 Q/K/V projections. The key/value paddings default to 1 (for 3x3 kernels),
# so they must be set to 0 here or the K/V maps grow by 2 pixels.
POINTWISE = dict(
    query_projection_kernel_size=1, key_projection_kernel_size=1, value_projection_kernel_size=1,
    query_projection_padding=0, key_projection_padding=0, value_projection_padding=0,
)
COMMON = dict(embed_dim=C, q_dim=C, v_dim=C, num_heads=4, internal_resolution=(H, W),
              **NO_DILATION, **POINTWISE)

# 1) The linear-attention corner: sector readout, one sector, no K/V reduction.
#    Same function as ExactLinearAttention (mean-normalized, LayerNorm output).
la = FLICKAttention(**COMMON, kv_readout="sector", kv_kernel_size=1, phi_type="relu_l2")

# 2) Regional linear attention: a 2x2 grid of summaries, each query reads its own region.
regional = FLICKAttention(**COMMON, kv_readout="sector", kv_kernel_size=2)

# 3) Conv readout (the original FLICK operator): the 3x3 grid of summaries is used as the
#    weight of a 3x3 grouped conv. kv_reduction=8 keeps 8x8 K/V positions before the
#    3x3 summary, so each summary is full rank; kv_reduction=3 (the default) is rank-1.
conv_mode = FLICKAttention(**COMMON, kv_readout="conv", kv_kernel_size=3, kv_padding=1,
                           kv_reduction=8)

# 4) K/V reduced to 4x4 by a learned strided conv before one global summary.
strided = FLICKAttention(**COMMON, kv_readout="sector", kv_kernel_size=1,
                         kv_projection_mode="stride", kv_reduction=4)

# 5) Static control: same shape, but an ordinary learned conv instead of the
#    data-dependent kernel.
static = FLICKAttention(**COMMON, kv_kernel_size=3, kv_padding=1, use_adaptive_kv_kernel=False)

for name, m in [("linear-attention corner", la), ("regional d=2", regional),
                ("conv readout d=3, R=8", conv_mode), ("strided K/V R=4", strided),
                ("static 3x3 control", static)]:
    m.eval()
    with torch.no_grad():
        y = m(x)
    print(f"{name:24s} out {tuple(y.shape)}  params {sum(p.numel() for p in m.parameters()):,}")

# Check (1) against the token-layout reference with tied weights.
ref = ExactLinearAttention(C, num_heads=4, phi_type="relu_l2").eval()
with torch.no_grad():
    for conv, lin in [(la.q_net, ref.q_net), (la.k_net, ref.k_net), (la.v_net, ref.v_net)]:
        lin.weight.copy_(conv.weight.flatten(1)); lin.bias.copy_(conv.bias)
    ref.bias_net.load_state_dict(la.bias_net.state_dict())
    # FLICK merges heads with a 3x3 conv by default; the reference uses a Linear.
    # Rebuild FLICK's head unification as 1x1 so the two can be tied.
    la.head_unification = torch.nn.Conv2d(C, C, 1)
    la.head_unification.weight.copy_(ref.head_unification.weight[:, :, None, None])
    la.head_unification.bias.copy_(ref.head_unification.bias)
    err = (la.double()(x.double()) - ref.double()(x.double())).abs().max().item()
print(f"linear-attention corner vs ExactLinearAttention: max abs diff {err:.1e}")

# A full pre-norm block (conv FFN). kernel_size sets every projection's kernel at once.
block = FLICK_TransformerBlock(embed_dim=C, hidden_dim=2 * C, q_dim=C, v_dim=C, num_heads=4,
                               internal_resolution=(H, W), kernel_size=1,
                               kv_readout="sector", **NO_DILATION)
print("FLICK_TransformerBlock out", tuple(block(x).shape))