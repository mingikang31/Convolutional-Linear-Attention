"""Correctness tests for the attention modules.

Run from the repo root:   python -m Module.test_attention      (or: pytest Module/test_attention.py)

Every linear-attention path is checked against an explicit O(N^2) reference that builds
the full N x N kernel matrix phi(Q) phi(K)^T, so the tests verify the paper's claim that
the convolutional (factorised) form computes exactly kernelised linear attention.
"""

import itertools

import torch
import torch.nn.functional as F

from Module import (
    CLA1d,
    CLA2d,
    CLA3d,
    ConvLinearAttention,
    ConvMultiHeadAttention,
    MultiHeadAttention,
    MultiHeadConvNNAttention,
    MultiHeadConvNNAttention_Sampled,
    MultiHeadKvtAttention,
    MultiHeadLinearAttention,
)

torch.manual_seed(0)
DT = torch.float64  # exact comparisons; modules are built with attn_fp32=False to keep fp64
TOL = dict(atol=1e-9, rtol=1e-7)
SHAPES = {1: (37,), 2: (8, 12), 3: (4, 6, 6)}


# ---------------------------------------------------------------- reference implementation

def naive_kernel_attention(qf, kf, v, weight=None, eps=1e-6):
    """qf: (B,h,dk,Nq), kf: (B,h,dk,Nk), v: (B,h,dv,Nk); weight: optional (Nq, Nk) multiplier."""
    W = torch.einsum("bhdi,bhdj->bhij", qf, kf)
    if weight is not None:
        W = W * weight
    return torch.einsum("bhij,bhvj->bhvi", W, v) / (W.sum(-1)[:, :, None, :] + eps)


def block_ids(spatial, grid):
    """Row-major block index of every position of a grid of shape `spatial`."""
    coords = torch.stack(torch.meshgrid(*[torch.arange(s) for s in spatial], indexing="ij"), -1).reshape(-1, len(spatial))
    block = torch.tensor([s // g for s, g in zip(spatial, grid)])
    bc = coords // block
    ids = torch.zeros(len(coords), dtype=torch.long)
    for i, g in enumerate(grid):
        ids = ids * g + bc[:, i]
    return ids


def reference_cla(m: ConvLinearAttention, x, context=None):
    """Recompute a CLA module's output with the explicit N x N kernel matrix."""
    src = x if context is None else context
    q = m.q_proj(x)
    k, v = m.kv_proj(src if m.kv_down is None else m.kv_down(src)).split([m.qk_dim, m.v_dim], dim=1)
    qh, kh, vh = (t.unflatten(1, (m.num_heads, -1)) for t in (q, k, v))
    sp_q, sp_k = tuple(range(3, qh.dim())), tuple(range(3, kh.dim()))
    qf = m.phi(qh, "q", channel_dim=2, token_dims=sp_q).flatten(3)
    kf = m.phi(kh, "k", channel_dim=2, token_dims=sp_k).flatten(3)
    weight = None
    if m.causal:
        weight = torch.ones(qf.shape[-1], kf.shape[-1], dtype=x.dtype).tril()
    elif m.block_grid is not None:
        mix = m.mixing.clamp(0, 1)
        weight = mix[block_ids(qh.shape[3:], m.block_grid)][:, block_ids(kh.shape[3:], m.block_grid)]
    out = naive_kernel_attention(qf, kf, vh.flatten(3), weight, m.eps)
    out = out.reshape(x.shape[0], m.v_dim, *x.shape[2:])
    if m.local is not None:
        out = out + m.local(v)
    return m.out_proj(out)


def make(cls, *args, **kwargs):
    return cls(*args, attn_fp32=False, **kwargs).to(DT).eval()


def close(a, b):
    assert a.shape == b.shape, (a.shape, b.shape)
    err = (a - b).abs().max().item()
    assert torch.allclose(a, b, **TOL), f"max abs err {err:.3e}"
    return err


# ---------------------------------------------------------------- tests

def test_cla_matches_quadratic_reference():
    """CLA (1D/2D/3D x feature maps x backends) == explicit kernel attention."""
    phis = ("elu", "relu", "softmax", "focused", "performer")
    for dims, phi, backend in itertools.product((1, 2, 3), phis, ("einsum", "conv")):
        m = make(ConvLinearAttention, 32, 4, dims, feature_map=phi, backend=backend)
        if phi == "focused":
            torch.nn.init.normal_(m.phi.scale)
        x = torch.randn(2, 32, *SHAPES[dims], dtype=DT)
        close(m(x), reference_cla(m, x))


def test_cla_equals_token_linear_attention():
    """Paper Sec. 4: with the same weights, CLA on (B, C, *S) == standard linear attention on
    the flattened tokens (B, N, C). 1x1 conv == nn.Linear; dynamic PWConv == phi(Q)(phi(K)^T V)."""
    for dims, backend in itertools.product((1, 2, 3), ("einsum", "conv")):
        C, h = 48, 6
        cla = make(ConvLinearAttention, C, h, dims, qkv_bias=True, backend=backend)
        mhla = make(MultiHeadLinearAttention, C, h, qkv_bias=True)
        with torch.no_grad():
            pw = lambda w: w.view(*w.shape, *([1] * dims))  # Linear weight -> 1x1 conv weight
            cla.q_proj.weight.copy_(pw(mhla.qkv.weight[:C]))
            cla.kv_proj.weight.copy_(pw(mhla.qkv.weight[C:]))
            cla.q_proj.bias.copy_(mhla.qkv.bias[:C])
            cla.kv_proj.bias.copy_(mhla.qkv.bias[C:])
            cla.out_proj.weight.copy_(pw(mhla.proj.weight))
            cla.out_proj.bias.copy_(mhla.proj.bias)
        x = torch.randn(3, C, *SHAPES[dims], dtype=DT)
        tokens = x.flatten(2).transpose(1, 2)                          # (B, N, C)
        expected = mhla(tokens).transpose(1, 2).reshape(x.shape)
        close(cla(x), expected)


def test_kernel_reduction_stride_kernel_and_local_branch():
    """Reduced C_k / C_v, wider projection kernels, strided K/V and the DW local branch."""
    cases = [
        dict(qk_dim=16, v_dim=32),
        dict(qkv_kernel_size=3),
        dict(kv_stride=2),
        dict(kv_stride=2, kv_stride_type="depthwise"),
        dict(local_kernel_size=3, qk_dim=16),
    ]
    for kw, backend in itertools.product(cases, ("einsum", "conv")):
        m = make(CLA2d, 32, 4, backend=backend, **kw)
        x = torch.randn(2, 32, 8, 12, dtype=DT)
        close(m(x), reference_cla(m, x))


def test_dynamic_kernel_matches_quadratic_reference():
    """K x K dynamic kernel == explicit attention with weights sum_delta phi(q_{i+delta})^T phi(k_{j+delta})."""
    for dims, K, backend in itertools.product((1, 2, 3), (1, 2, 3), ("einsum", "conv")):
        spatial = SHAPES[dims]
        m = make(ConvLinearAttention, 32, 4, dims, dynamic_kernel_size=K, backend=backend, qkv_bias=True)
        x = torch.randn(2, 32, *spatial, dtype=DT)
        k, v = m.kv_proj(x).chunk(2, dim=1)
        q, k, v = (t.unflatten(1, (4, -1)).flatten(3) for t in (m.q_proj(x), k, v))
        q, k = F.elu(q) + 1, F.elu(k) + 1
        coords = list(itertools.product(*map(range, spatial)))
        index = {c: i for i, c in enumerate(coords)}
        W = 0
        for delta in itertools.product(range(-((K - 1) // 2), K // 2 + 1), repeat=dims):
            to = [index.get(tuple(a + d for a, d in zip(c, delta)), -1) for c in coords]     # -1: outside the map
            inside = torch.tensor([t >= 0 for t in to], dtype=DT)
            W = W + torch.einsum("bhdi,bhdj->bhij", q[..., to] * inside, k[..., to] * inside)
        out = torch.einsum("bhij,bhvj->bhvi", W, v) / (W.sum(-1)[:, :, None] + m.eps)
        close(m(x), m.out_proj(out.reshape(x.shape)))


def test_performer_approximates_softmax():
    """FAVOR+ features converge to softmax attention as their number grows."""
    from Module.feature_maps import PerformerFeatureMap
    q, k, v = (torch.randn(2, 4, 16, 50, dtype=DT) for _ in range(3))
    q, k = q / 2, k / 2  # the estimator's variance grows exponentially with ||q + k||^2
    exact = F.scaled_dot_product_attention(*(t.transpose(-1, -2) for t in (q, k, v))).transpose(-1, -2)
    errors = []
    for m in (16, 16384):
        phi = PerformerFeatureMap(4, 16, num_features=m).to(DT)
        qf, kf = (phi(t, role, channel_dim=2, token_dims=(3,)) for t, role in ((q, "q"), (k, "k")))
        errors.append(((naive_kernel_attention(qf, kf, v) - exact).norm() / exact.norm()).item())
    assert errors[1] < 0.1 and errors[1] < errors[0] / 5, errors


def test_cross_attention_context():
    """K/V from a context map of a different resolution (e.g. U-Net skip, conditioning)."""
    for backend in ("einsum", "conv"):
        m = make(CLA2d, 32, 4, backend=backend)
        x, ctx = torch.randn(2, 32, 8, 8, dtype=DT), torch.randn(2, 32, 5, 7, dtype=DT)
        close(m(x, context=ctx), reference_cla(m, x, ctx))


def test_block_mixing():
    """Block-mixed context == kernel attention with weight mix[block(i), block(j)];
    a 1-block grid reduces to global CLA."""
    for dims, backend, kv_stride in itertools.product((1, 2, 3), ("einsum", "conv"), (1, 2)):
        spatial = {1: (32,), 2: (8, 12), 3: (4, 8, 8)}[dims]
        grid = {1: (4,), 2: (2, 3), 3: (2, 2, 2)}[dims]
        m = make(ConvLinearAttention, 32, 4, dims, num_blocks=grid, backend=backend, kv_stride=kv_stride)
        with torch.no_grad():
            m.mixing.copy_(torch.rand_like(m.mixing))
        x = torch.randn(2, 32, *spatial, dtype=DT)
        close(m(x), reference_cla(m, x))

    m1 = make(CLA2d, 32, 4, num_blocks=1)
    m0 = make(CLA2d, 32, 4)
    m0.load_state_dict({k: v for k, v in m1.state_dict().items() if k != "mixing"})
    x = torch.randn(2, 32, 8, 8, dtype=DT)
    close(m1(x), m0(x))


def test_causal():
    """Causal CLA1d / MHLA == masked kernel attention, for N not a multiple of the chunk,
    and outputs never depend on future positions."""
    for N, chunk in ((37, 8), (64, 16), (5, 64)):
        m = make(CLA1d, 32, 4, causal=True, chunk_size=chunk)
        x = torch.randn(2, 32, N, dtype=DT)
        close(m(x), reference_cla(m, x))

        t = N // 2
        x2 = x.clone()
        x2[:, :, t:] += torch.randn_like(x2[:, :, t:])
        close(m(x2)[:, :, :t], m(x)[:, :, :t])

    C, h = 32, 4
    mhla = make(MultiHeadLinearAttention, C, h, causal=True, chunk_size=8)
    cla = make(CLA1d, C, h, causal=True, chunk_size=16)
    with torch.no_grad():
        cla.q_proj.weight.copy_(mhla.qkv.weight[:C, :, None])
        cla.kv_proj.weight.copy_(mhla.qkv.weight[C:, :, None])
        cla.out_proj.weight.copy_(mhla.proj.weight[:, :, None])
        cla.out_proj.bias.copy_(mhla.proj.bias)
    x = torch.randn(2, C, 50, dtype=DT)
    close(cla(x), mhla(x.transpose(1, 2)).transpose(1, 2))


def test_key_padding_mask():
    """Padded tokens are invisible: masked output on real tokens == output on the unpadded sequence."""
    m = make(MultiHeadLinearAttention, 32, 4)
    x = torch.randn(1, 20, 32, dtype=DT)
    padded = torch.cat([x, torch.randn(1, 7, 32, dtype=DT)], dim=1)
    mask = torch.zeros(1, 27, dtype=torch.bool)
    mask[:, :20] = True
    close(m(padded, key_padding_mask=mask)[:, :20], m(x))


def test_conv_mha_equals_token_mha():
    """The softmax baselines agree with each other the same way CLA and MHLA do."""
    C, h = 32, 4
    conv = ConvMultiHeadAttention(C, h, 2, qkv_bias=True).to(DT)
    tok = MultiHeadAttention(C, h, qkv_bias=True).to(DT)
    with torch.no_grad():
        conv.q_proj.weight.copy_(tok.q.weight[..., None, None])
        conv.q_proj.bias.copy_(tok.q.bias)
        conv.kv_proj.weight.copy_(tok.kv.weight[..., None, None])
        conv.kv_proj.bias.copy_(tok.kv.bias)
        conv.out_proj.weight.copy_(tok.proj.weight[..., None, None])
        conv.out_proj.bias.copy_(tok.proj.bias)
    x = torch.randn(2, C, 6, 10, dtype=DT)
    close(conv(x), tok(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(x.shape))

    causal = MultiHeadAttention(C, h, causal=True).to(DT)
    x = torch.randn(2, 12, C, dtype=DT)
    q = causal.q(x).view(2, 12, h, -1).transpose(1, 2)
    k, v = causal.kv(x).view(2, 12, 2, h, -1).permute(2, 0, 3, 1, 4)
    s = (q @ k.transpose(-1, -2)) / (C // h) ** 0.5
    s = s.masked_fill(~torch.ones(12, 12, dtype=torch.bool).tril(), float("-inf"))
    ref = causal.proj((s.softmax(-1) @ v).transpose(1, 2).reshape(2, 12, C))
    close(causal(x), ref)


def test_explicit_softmax_matches_fused():
    """fused=False (explicit N x N softmax) computes the same layer as SDPA, with masks and in 1D/2D/3D."""
    C, h = 32, 4
    for causal in (False, True):
        fused = MultiHeadAttention(C, h, qkv_bias=True, causal=causal).to(DT)
        explicit = MultiHeadAttention(C, h, qkv_bias=True, causal=causal, fused=False).to(DT)
        explicit.load_state_dict(fused.state_dict())
        x = torch.randn(2, 12, C, dtype=DT)
        close(explicit(x), fused(x))
    mask = torch.rand(2, 1, 12, 12) > 0.3
    mask[..., 0] = True                                   # every query keeps at least one key
    close(explicit(x, attn_mask=mask), fused(x, attn_mask=mask))
    bias = torch.randn(2, h, 12, 12, dtype=DT)              # additive float mask
    close(explicit(x, attn_mask=bias), fused(x, attn_mask=bias))
    for dims, shape in ((1, (10,)), (2, (6, 10)), (3, (3, 4, 5))):
        fused = ConvMultiHeadAttention(C, h, dims, qkv_bias=True).to(DT)
        explicit = ConvMultiHeadAttention(C, h, dims, qkv_bias=True, fused=False).to(DT)
        explicit.load_state_dict(fused.state_dict())
        x = torch.randn(2, C, *shape, dtype=DT)
        close(explicit(x), fused(x))


def test_resolution_agnostic():
    """One CLA2d module runs at any resolution: no positional table, context is always C_k x C_v."""
    m = CLA2d(64, 8, qkv_kernel_size=3)
    for hw in ((16, 16), (24, 40), (7, 9)):
        x = torch.randn(2, 64, *hw)
        assert m(x).shape == x.shape
    assert CLA3d(32, 4)(torch.randn(1, 32, 3, 5, 7)).shape == (1, 32, 3, 5, 7)


def test_mixed_precision_and_backward():
    """Under bf16 autocast the attention math stays in fp32: finite, close to the fp32 output,
    and gradients reach every parameter."""
    for cls, shape in ((CLA2d, (2, 64, 16, 16)), (CLA1d, (2, 64, 100))):
        m = cls(64, 8, local_kernel_size=3 if cls is CLA2d else 0)
        x = torch.randn(*shape, requires_grad=True)
        ref = m(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(x)
        assert torch.isfinite(out).all()
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        assert rel < 2e-2, rel
        out.float().square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_mps_if_available():
    if not torch.backends.mps.is_available():
        return
    for backend in ("einsum", "conv"):
        m = CLA2d(64, 8, backend=backend).to("mps")
        x = torch.randn(2, 64, 16, 16, device="mps")
        torch.testing.assert_close(m(x).cpu(), m.cpu()(x.cpu()), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------- top-k attentions (KVT, ConvNN)

def _token_mha_like(C, h, q_w, k_w, v_w, o_w):
    """Softmax MultiHeadAttention with the given projection weights and zero biases."""
    tok = MultiHeadAttention(C, h, qkv_bias=True).to(DT).eval()
    with torch.no_grad():
        tok.q.weight.copy_(q_w); tok.q.bias.zero_()
        tok.kv.weight.copy_(torch.cat([k_w, v_w])); tok.kv.bias.zero_()
        tok.proj.weight.copy_(o_w); tok.proj.bias.zero_()
    return tok


def _convnn(C, h, K, **kw):
    return MultiHeadConvNNAttention(C, h, 0.0, K, **kw).to(DT).eval()


def _kvt_from_convnn(cn, topk):
    """KVT with ConvNN's projection weights (both are bias-free)."""
    C = cn.d_hidden
    kvt = MultiHeadKvtAttention(C, cn.num_heads, topk=topk).to(DT).eval()
    with torch.no_grad():
        kvt.qkv.weight.copy_(torch.cat([cn.W_q.weight, cn.W_k.weight, cn.W_v.weight]))
        kvt.proj.weight.copy_(cn.W_o.weight)
    return kvt


def test_topk_attentions_reduce_to_softmax():
    """With every key kept (topk / K >= N), KVT and depthwise ConvNN (ones kernel) are softmax attention."""
    C, h, N = 32, 4, 20
    x = torch.randn(2, N, C, dtype=DT)
    cn = _convnn(C, h, N)
    ref = _token_mha_like(C, h, cn.W_q.weight, cn.W_k.weight, cn.W_v.weight, cn.W_o.weight)
    close(cn(x), ref(x))
    close(_kvt_from_convnn(cn, topk=100)(x), ref(x))  # topk > N keeps all N keys


def test_convnn_equals_kvt_topk():
    """Depthwise ConvNN with its initial ones kernel == KVT with topk = K (softmax over the K best keys)."""
    C, h, K = 32, 4, 5
    for N in (16, 37):  # also checks one layer runs at several sequence lengths
        cn = _convnn(C, h, K)
        x = torch.randn(2, N, C, dtype=DT)
        close(cn(x), _kvt_from_convnn(cn, topk=K)(x))


def test_convnn_sampled():
    """Sampled ConvNN: right shape at any length (also fewer tokens than samples); spatial sampling is deterministic."""
    C, h = 32, 4
    for conv in ("standard", "depthwise"):
        m = MultiHeadConvNNAttention_Sampled(C, h, 0.0, 5, 16, sampling_type="spatial", convolution_type=conv).to(DT).eval()
        for N in (40, 12):
            x = torch.randn(2, N, C, dtype=DT)
            assert m(x).shape == x.shape
            close(m(x), m(x))


def test_fast_convnn_matches_convnn():
    """Fused Triton ConvNN == ConvNN, forward and gradients (skipped without triton and a CUDA GPU)."""
    try:
        from Module import FastMultiHeadConvNNAttention
    except ImportError:
        return "skip"
    if not torch.cuda.is_available():
        return "skip"
    C, h, K, N = 64, 4, 7, 50
    for conv in ("depthwise", "standard"):
        ref = MultiHeadConvNNAttention(C, h, 0.0, K, convolution_type=conv).cuda().eval()
        fast = FastMultiHeadConvNNAttention(C, h, 0.0, K, convolution_type=conv).cuda().eval()
        fast.load_state_dict({k.replace("conv.weight", "conv_weight"): v for k, v in ref.state_dict().items()})
        x = torch.randn(2, N, C, device="cuda", requires_grad=True)
        x2 = x.detach().clone().requires_grad_(True)
        torch.testing.assert_close(fast(x2), ref(x), atol=1e-4, rtol=1e-4)
        ref(x).square().sum().backward()
        fast(x2).square().sum().backward()
        torch.testing.assert_close(x2.grad, x.grad, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(fast.conv_weight.grad, ref.conv.weight.grad, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    skipped = 0
    for name, fn in tests:
        if fn() == "skip":
            skipped += 1
            print(f"SKIP  {name}")
        else:
            print(f"PASS  {name}")
    print(f"\nall {len(tests) - skipped} tests passed, {skipped} skipped")
