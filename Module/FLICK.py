"""FLICK: Fully convolutional Linear attention with Input-Conditioned Kernels.

Self-contained copy of the FLICK layers from flick-experiments/flick.py (code
unchanged), plus usage examples. Needs only PyTorch:  python flick_examples.py

Contents
  * helpers            conv-parameter search, sector gather, magnitude stats
  * PHI_FNS            the six linear-attention feature maps
  * FLICKAttention     the attention layer (sector and conv readouts)
  * FLICK_TransformerBlock   pre-norm block with a convolutional FFN
  * ExactLinearAttention     token-layout reference used to check the identity
  * examples           five configurations and the identity check (bottom)

Omitted from flick.py: FLICKTransformer (the ViT classifier), SoftmaxAttention,
the LinearAttn/ViT blocks, and the positional-encoding import they use.
"""
import torch


# ----------------------------------------------------------------------------------
# From utils.py
# ----------------------------------------------------------------------------------
def same_padding(kernel_size, format="full"):
    if kernel_size % 2 == 1:
        top = left = right = bottom = (kernel_size - 1) // 2
    else:
        top = left = (kernel_size - 1) // 2
        bottom = right = (kernel_size - 1) // 2 + 1
    if format == "full":
        return left, right, top, bottom
    elif format == "single" and top == bottom and left == right and top == left:
        return top
    else:
        ValueError("Padding is not symmetric and cannot be represented as a single value")


# ----------------------------------------------------------------------------------
# From flick.py: helpers and feature maps
# ----------------------------------------------------------------------------------
def _local_conv_params(in_size, out_size):
    """kernel_size/stride (dilation=1, padding=0) so a Conv2d maps in_size -> out_size
    exactly, via compact/local (non-dilated) windows -- the tap count is the minimum
    needed to tile in_size into out_size windows."""
    stride = max(1, in_size // out_size)
    kernel_size = in_size - (out_size - 1) * stride
    assert kernel_size >= 1, f"cannot map {in_size} -> {out_size} with a local conv"
    return kernel_size, stride


def _dilated_conv_params(in_size, out_size):
    """Same (kernel_size, stride) tap budget as _local_conv_params, but with
    the taps spread (dilated) across the input instead of packed into a
    compact local patch -- each output landmark then sees a global,
    subsampled view rather than one local window.

    Requiring an *exact* output size with dilation>1 and no padding is
    usually infeasible for small in_size (e.g. in_size=8: every k in
    {1,3,5,7} only admits dilation=1, i.e. degenerates to the local case) --
    there just aren't enough integer solutions. So this allows modest
    "same"-style padding (capped at one input-width total, i.e. the conv
    never sees more padding than real signal) to open up a genuine spread;
    it searches for the largest dilation admitting a symmetric padding within
    that cap that lands on out_size exactly, falling back to dilation=1 if
    even that finds nothing (shouldn't happen: dilation=1 always has a
    padding=0 solution by construction of kernel_size/stride)."""
    kernel_size, stride = _local_conv_params(in_size, out_size)
    if kernel_size <= 1:
        return kernel_size, stride, 1, 0
    pad_cap = in_size
    for dilation in range(in_size, 0, -1):
        eff_kernel = dilation * (kernel_size - 1) + 1
        pad_total = (out_size - 1) * stride + eff_kernel - in_size
        if pad_total < 0 or pad_total > pad_cap or pad_total % 2 != 0:
            continue
        return kernel_size, stride, dilation, pad_total // 2
    return kernel_size, stride, 1, 0


_SECTOR_CACHE = {}


def _sector_ids(size, d):
    """Assign each of `size` grid indices to one of `d` contiguous sectors.
    Sector widths differ by at most one when d does not divide size."""
    return (torch.arange(size) * d) // size


def _sector_gather(h, w, d, device):
    """Index table grouping the h*w positions of a grid into d x d rectangular
    sectors, padded to a common length so that "sum/mean over each sector" is a
    single gather + einsum rather than a Python loop over d^2 sectors.

    Returns (idx, counts). `idx` is (d*d, n_max) into a *padded* position axis
    of length h*w+1 whose last slot is required to hold zeros -- padded entries
    then contribute nothing to a sum over the gathered axis. `counts` is
    (d*d,), the true number of positions in each sector, for mean-normalising.

    Note this never materialises the (d_q, d_v, h, w) per-position outer-product
    field: peak memory is that of the gathered K/V themselves, ~ (d*d*n_max)/(h*w)
    times the size of K, which is 1.0 when d divides h and w and small otherwise.
    """
    key = (h, w, d, str(device))
    hit = _SECTOR_CACHE.get(key)
    if hit is not None:
        return hit
    n = h * w
    sec = (_sector_ids(h, d).unsqueeze(1) * d + _sector_ids(w, d).unsqueeze(0)).reshape(-1)
    counts = torch.bincount(sec, minlength=d * d)
    n_max = int(counts.max())
    order = torch.argsort(sec, stable=True)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(n) - starts[sec[order]]
    idx = torch.full((d * d, n_max), n, dtype=torch.long)
    idx[sec[order], rank] = order
    out = (idx.to(device), counts.to(device))
    _SECTOR_CACHE[key] = out
    return out


def _pad_positions(x):
    """(B, C, H, W) -> (B, C, H*W+1) with a trailing zero slot, the padded
    position axis `_sector_gather`'s index table addresses."""
    B, C, H, W = x.shape
    return torch.cat([x.reshape(B, C, H * W), x.new_zeros(B, C, 1)], dim=2)


def _phi_relu_pow_norm(x, channel_dim=1, p=2):
    """Original/default feature map: relu(x)**p, rescaled by the ratio of the
    L2 norms of relu(x) and relu(x)**p. This is the "focused function" from
    FLatten Transformer (Han et al., ICCV 2023, arXiv:2308.00442) -- see
    flick-report/related_work_notes.md -- which is also why this module's
    KV-summary method is named spatial_flick_attention. One real deviation
    from that paper worth resolving: FLatten's norm is per-token (preserves
    each token's own magnitude); torch.norm(x) below has no `dim`, so it
    reduces over the *whole* tensor (one global scalar), not per-token --
    not quite the same transform. FLatten also defaults to p=3 (found robust
    for p in [2, 32]); this codebase defaults to p=2."""
    x = torch.nn.functional.relu(x)
    xp = x**p
    numerator = torch.norm(x) * xp
    denominator = torch.norm(xp)
    return numerator / denominator


def _phi_relu_l2(x, channel_dim=1, eps=1e-6):
    """Bounded feature map (added 2026-08-31): relu(x), L2-normalised *per
    token* over `channel_dim`, so ||phi(x)_token||_2 == 1 and every component
    lies in [0, 1] regardless of the input scale or the spatial size.

    Motivation: the synthesised KV summary M is a mean of outer products
    phi(K) (x) V, so its scale is set by |phi(K)|. Every other feature map here
    is unbounded above, and the default `relu_pow_norm` is worse than unbounded
    -- its `torch.norm(x)` has no `dim`, so it reduces over the whole tensor and
    its output grows like sqrt(spatial size). That is why the 128px U-Net drove
    the sector readout to ~3e4-4e4 (within ~1.5x of fp16's 65504 ceiling) while
    the 8x8 CIFAR grid never came close. Bounding phi(K) per token caps |M|
    independently of resolution, which is the overflow fix at its source rather
    than downstream.

    Note this is also what FLatten Transformer (Han et al., ICCV 2023) actually
    does -- a *per-token* norm -- so this is closer to the cited method than the
    `relu_pow_norm` default is.
    """
    x = torch.nn.functional.relu(x)
    return x / (x.norm(dim=channel_dim, keepdim=True) + eps)


# NOTE: every phi takes (x, channel_dim). Pointwise maps ignore channel_dim;
# only the norm-based ones use it. It is required because the two callers pass
# different layouts: FLICKAttention applies phi to (B, C, H, W) (channels at
# dim 1), ExactLinearAttention to (B, h, N, d/h) (channels at dim -1). Both are
# 4-D, so the axis cannot be inferred from the shape.
PHI_FNS = {
    # Default above, kept as the literal original implementation.
    "relu_pow_norm": _phi_relu_pow_norm,
    # Bounded, per-token L2-normalised -- see _phi_relu_l2.
    "relu_l2": _phi_relu_l2,
    # Katharopoulos et al. 2020 ("Transformers are RNNs") -- the canonical
    # linear-attention feature map: elu(x)+1, smooth and strictly positive.
    "elu1": lambda x, channel_dim=1: torch.nn.functional.elu(x) + 1,
    # Simplest positive feature map (used e.g. in early linear-attention
    # ablations); can zero out a token's contribution entirely if all
    # channels are negative.
    "relu": lambda x, channel_dim=1: torch.nn.functional.relu(x),
    # Squared ReLU, no normalization -- sharper than plain ReLU, in the
    # spirit of the squared-ReLU attention in Hua et al. 2022 ("Transformer
    # Quality in Linear Time" / FLASH), though that work uses it in a
    # different (chunked, gated) attention mechanism.
    "relu2": lambda x, channel_dim=1: torch.nn.functional.relu(x) ** 2,
    # No feature map at all: phi(x) = x. Degenerate control -- drops the
    # positivity/kernelization constraint entirely, testing whether it
    # matters vs. a raw bilinear (Q·K) form.
    "identity": lambda x, channel_dim=1: x,
}


FP16_MAX = 65504.0


def _stat_update(module, name, value):
    """Running max of |value| plus non-finite / fp16-overflow counters, kept as
    0-dim GPU tensors so the hot path never syncs to host. Added 2026-08-31
    after an fp16 validation overflow in the unclamped sector readout silently
    corrupted the whole CUB U-Net leg -- the magnitudes that caused it were
    never recorded, so the failure was invisible until it produced NaN."""
    with torch.no_grad():
        finite = torch.isfinite(value)
        n_bad = (~finite).sum()
        safe = torch.where(finite, value.detach().abs(), torch.zeros_like(value))
        cur = safe.max()
        prev_max = getattr(module, "_stat_max_" + name, None)
        if prev_max is None or prev_max.device != cur.device:
            setattr(module, "_stat_max_" + name, cur.clone())
            setattr(module, "_stat_bad_" + name, n_bad.clone())
            setattr(module, "_stat_ovf_" + name, (cur > FP16_MAX).long())
        else:
            setattr(module, "_stat_max_" + name, torch.maximum(prev_max, cur))
            setattr(module, "_stat_bad_" + name, getattr(module, "_stat_bad_" + name) + n_bad)
            setattr(module, "_stat_ovf_" + name, getattr(module, "_stat_ovf_" + name) + (cur > FP16_MAX).long())


def collect_attention_stats(model, reset=True):
    """Aggregate the per-module magnitude stats over every attention module in
    `model`. Returns plain floats/ints (one host sync per call, not per step).

    Keys: max_M / max_QKV (largest |value| seen since the last reset),
    nonfinite_M / nonfinite_QKV (element counts), fp16_overflow_M /
    fp16_overflow_QKV (forward passes whose max exceeded fp16's 65504 --
    i.e. how close this configuration is running to the cliff that broke the
    pre-2026-08-31 U-Net runs)."""
    out = {"max_M": 0.0, "max_QKV": 0.0, "nonfinite_M": 0, "nonfinite_QKV": 0,
           "fp16_overflow_M": 0, "fp16_overflow_QKV": 0}
    for m in model.modules():
        for name in ("M", "QKV"):
            v = getattr(m, "_stat_max_" + name, None)
            if v is None:
                continue
            out["max_" + name] = max(out["max_" + name], float(v))
            out["nonfinite_" + name] += int(getattr(m, "_stat_bad_" + name))
            out["fp16_overflow_" + name] += int(getattr(m, "_stat_ovf_" + name))
            if reset:
                setattr(m, "_stat_max_" + name, None)
                setattr(m, "_stat_bad_" + name, None)
                setattr(m, "_stat_ovf_" + name, None)
    return out


class FLICKAttention(torch.nn.Module):
    def __init__(
        self,
        embed_dim=256,
        hidden_dim=512,
        q_dim=512,
        v_dim=256,
        num_heads=8,
        dropout=0.0,
        block_index=0,
        internal_resolution=(32, 32),
        query_projection_kernel_size=1,
        key_projection_kernel_size=3,
        value_projection_kernel_size=3,
        kv_kernel_size=3,
        head_unification_kernel_size=3,
        query_projection_stride=1,
        key_projection_stride=1,
        value_projection_stride=1,
        kv_stride=1,
        head_unification_stride=1,
        query_projection_padding=0,
        key_projection_padding=1,
        value_projection_padding=1,
        kv_padding=1,
        head_unification_padding=1,
        query_projection_dilation_factor=1,
        key_projection_dilation_factor=1,
        value_projection_dilation_factor=1,
        kv_dilation_factor=1,
        head_unification_dilation_factor=1,
        use_attention_bias=True,
        use_adaptive_kv_kernel=True,
        use_conv_bias=True,
        kv_projection_mode="pool",
        kv_readout="conv",
        kv_reduction=None,
        kv_clamp=None,
        phi_type="relu_pow_norm",
    ):
        """
        use_adaptive_kv_kernel: if False, replaces the data-dependent KV
        kernel (synthesized per-sample/head from K and V, as in linear
        attention) with an ordinary learned nn.Conv2d of matching shape,
        groups and receptive field. This is the "static kernel" control used
        to isolate how much of the adaptive module's benefit comes from
        data-dependence vs. from simply being a wider convolution.

        use_conv_bias: bias term on q_net/k_net/v_net/head_unification/
        static_kv_conv (ordinary conv bias -- independent of
        use_attention_bias, which only gates the separate squeeze-excite
        bias added to the synthesized KV kernel's output).

        kv_projection_mode: how K/V reach the kv_kernel_size x kv_kernel_size
        landmark resolution the KV outer product is computed at. Only
        affects the adaptive (use_adaptive_kv_kernel=True) path.
          - "pool": k_net/v_net project at full internal_resolution, then
            phi(K)/V are separately pooled down to kv_kernel_size before the
            outer product (see spatial_flick_attention). This is the fixed
            version of the original formulation -- previously the full
            per-pixel outer-product field was built *before* pooling, costing
            O(embed_dim^2 * H * W) regardless of kv_kernel_size.
          - "stride": k_net/v_net are themselves strided convs that project
            directly down to (kv_kernel_size, kv_kernel_size), each landmark
            pooling a compact local patch of the input -- no separate pooling
            step, and K/V are never computed at full resolution.
          - "dilate": same tap budget as "stride", but the taps are spread
            (dilated) across the whole feature map instead of a local patch,
            so each landmark sees a global, subsampled view of the input.

        kv_readout: how the d x d field of synthesised KV matrices M(s,t) is
        applied to phi(Q). kv_kernel_size plays the role of d in both cases.
          - "conv" (mode A, the original): M is used as the *weight* of a
            grouped d x d conv, so the sector index (s,t) acts as a spatial
            *offset* relative to each query -- the summary of the image's
            top-left region is applied to the top-left neighbour of every
            query, wherever that query is.
          - "sector" (mode B): each query reads out from the summary of the
            region it is *in*, O_p = phi(Q)_p^T M(sector(p)). This is regional
            linear attention, and it is the mode that makes FLICK a strict
            generalisation of linear attention: at kv_kernel_size=1 with
            kv_reduction=None it reproduces flick.py:ExactLinearAttention to
            float32 precision (see tests/test_flick_generalizes_linear_attention.py),
            and at d = (H, W) it degenerates to a per-pixel gate.

        kv_reduction: the intermediate resolution h=w that K/V are reduced to
        *before* the sector aggregation, decoupling "how much K/V is
        subsampled" from "how many sectors the summary is split into". This is
        the degree of freedom the original code lacked: it always reduced K/V
        to exactly kv_kernel_size, so every sector held a single landmark and
        M(s,t) = pooled_phiK(s,t) (x) pooled_V(s,t) was rank-1 -- dropping the
        within-sector Cov(phi(K), V) that does the content routing (see
        flick-report/flick_vs_linear_attention.pdf). With kv_reduction > d each
        sector sums (kv_reduction/d)^2 genuine per-position outer products and
        M(s,t) regains rank up to min(d_q, d_v, positions-per-sector).
          - None: readout-specific default -- kv_kernel_size for "conv"
            (i.e. exactly the legacy behaviour), and *no reduction at all*
            (K/V stay at internal_resolution, so the sector sums are exact) for
            "sector". Note "conv" accepts kv_reduction > kv_kernel_size as
            well: that gives mode A with the within-sector covariance kept,
            which is the fair comparison point against mode B (readout
            isolated from rank), and is what P0.14 group E runs.
          - int: reduce to that resolution. Under "pool" this is an area pool
            of phi(K)/V; under "stride"/"dilate" it is where k_net/v_net
            themselves project to. Must be >= kv_kernel_size.

        kv_clamp: whether to apply the legacy abs_max = 32/kv_kernel_size^2
        clamp to the synthesised KV kernel. None (default) means "on for
        kv_readout='conv', off for 'sector'": the clamp is a numerical guard
        for the grouped-conv path, its O(k^-2) schedule is a suspect in the
        large-k degradation documented in P0.12, and leaving it on would break
        the exact linear-attention correspondence of the sector path.
        """
        super().__init__()
        self.use_adaptive_kv_kernel = use_adaptive_kv_kernel
        self.kv_projection_mode = kv_projection_mode
        assert kv_readout in ("conv", "sector"), f"unknown kv_readout: {kv_readout!r}"
        self.kv_readout = kv_readout
        if kv_reduction is None:
            # "conv" needs a finite d x d landmark grid to use as a conv weight;
            # "sector" defaults to no reduction, which is the exact regime.
            kv_reduction = kv_kernel_size if kv_readout == "conv" else None
        if kv_reduction is not None:
            assert kv_reduction >= kv_kernel_size, (
                f"kv_reduction={kv_reduction} must be >= kv_kernel_size={kv_kernel_size}"
            )
        if kv_readout == "conv":
            assert kv_reduction is not None, (
                "kv_readout='conv' uses M as a d x d conv weight, so K/V must be "
                "reduced to a finite grid; set kv_reduction (>= kv_kernel_size)"
            )
            # kv_reduction > kv_kernel_size is allowed and meaningful under "conv"
            # too: the sectors are still aggregated down to a d x d field of
            # matrices, they just stop being rank-1 first. Only kv_reduction ==
            # kv_kernel_size reproduces the legacy path.
        self.kv_reduction = kv_reduction
        self.kv_clamp = (kv_readout == "conv") if kv_clamp is None else kv_clamp
        assert phi_type in PHI_FNS, f"unknown phi_type: {phi_type!r} (options: {list(PHI_FNS)})"
        self.phi_type = phi_type
        if not use_adaptive_kv_kernel:
            kv_dilation = int(internal_resolution[0] * kv_dilation_factor) if kv_dilation_factor else 1
            self.static_kv_conv = torch.nn.Conv2d(
                q_dim,
                v_dim,
                kernel_size=kv_kernel_size,
                stride=kv_stride,
                padding=kv_padding,
                dilation=kv_dilation,
                groups=num_heads,
                bias=use_attention_bias and use_conv_bias,
            )
        self.q_net = torch.nn.Conv2d(
            embed_dim,
            q_dim,
            kernel_size=query_projection_kernel_size,
            padding=query_projection_padding,
            stride=query_projection_stride,
            dilation=int(internal_resolution[0] * query_projection_dilation_factor) if query_projection_dilation_factor else 1,
            bias=use_conv_bias,
        )
        if use_adaptive_kv_kernel:
            if kv_projection_mode == "pool":
                key_dilation = int(internal_resolution[0] * key_projection_dilation_factor) if key_projection_dilation_factor else 1
                value_dilation = (
                    int(internal_resolution[0] * value_projection_dilation_factor) if value_projection_dilation_factor else 1
                )
            elif kv_projection_mode in ("stride", "dilate"):
                in_size = internal_resolution[0]
                assert internal_resolution[0] == internal_resolution[1], "kv_projection_mode requires a square grid"
                # k_net/v_net project straight to the *reduction* resolution
                # (== kv_kernel_size under the legacy "conv" defaults, but
                # independent of it whenever kv_reduction is set explicitly).
                out_size = self.kv_reduction if self.kv_reduction is not None else in_size
                if kv_projection_mode == "stride":
                    key_projection_kernel_size, key_projection_stride = _local_conv_params(in_size, out_size)
                    key_dilation, key_projection_padding = 1, 0
                else:
                    key_projection_kernel_size, key_projection_stride, key_dilation, key_projection_padding = (
                        _dilated_conv_params(in_size, out_size)
                    )
                value_projection_kernel_size, value_projection_stride, value_dilation, value_projection_padding = (
                    key_projection_kernel_size,
                    key_projection_stride,
                    key_dilation,
                    key_projection_padding,
                )
            else:
                raise ValueError(f"unknown kv_projection_mode: {kv_projection_mode!r}")
            self.k_net = torch.nn.Conv2d(
                embed_dim,
                q_dim,
                kernel_size=key_projection_kernel_size,
                stride=key_projection_stride,
                padding=key_projection_padding,
                dilation=key_dilation,
                bias=use_conv_bias,
            )
            self.v_net = torch.nn.Conv2d(
                embed_dim,
                v_dim,
                kernel_size=value_projection_kernel_size,
                stride=value_projection_stride,
                padding=value_projection_padding,
                dilation=value_dilation,
                bias=use_conv_bias,
            )
        if use_attention_bias and use_adaptive_kv_kernel:
            self.bias_net = torch.nn.Linear(embed_dim, v_dim)
        if num_heads > 1:
            self.head_unification = torch.nn.Conv2d(
                v_dim,
                embed_dim,
                kernel_size=head_unification_kernel_size,
                padding=head_unification_padding,
                stride=head_unification_stride,
                dilation=(
                    int(internal_resolution[0] * head_unification_dilation_factor) if head_unification_dilation_factor else 1
                ),
                bias=use_conv_bias,
            )
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.q_dim = q_dim
        self.v_dim = v_dim
        self.embed_dim = embed_dim
        self.block_index = block_index
        self.internal_resolution = internal_resolution
        self.use_attention_bias = use_attention_bias
        self.kv_kernel_size = kv_kernel_size
        self.kv_stride = kv_stride
        self.kv_padding = kv_padding
        self.kv_dilation_factor = kv_dilation_factor

    def break_into_heads(self, M):
        B, D, H, W = M.shape
        h = self.num_heads
        return M.reshape(B, h, D // h, H, W).reshape(B * h, D // h, H, W)

    def sum_pool_to_resolution(self, x, output_resolution=3):
        # NOTE: mode="area" (not "bilinear"). Plain bilinear downsampling
        # (antialias=False, PyTorch's default) is a sparse few-tap point-sample,
        # not an area/box average -- verified empirically to diverge sharply
        # from the true mean (e.g. 0.57 vs. true mean 0.09 on a test tensor),
        # despite this method's name. "area" is verified to exactly match
        # channel-wise mean at output_resolution=1 and adaptive_avg_pool2d at
        # every output_resolution -- i.e. an actual sum/area pool, matching
        # what "pooling K/V to a landmark" is supposed to mean. Found 2026-08-26
        # while building the ExactLinearAttention sanity check below -- see
        # EXPERIMENT_PLAN.md P0.12 for the full writeup and affected-run list.
        a = torch.nn.functional.interpolate(x, size=(output_resolution, output_resolution), mode="area")
        return a

    def phi(self, x):
        # FLICKAttention layout is (B, C, H, W): channels at dim 1.
        return PHI_FNS[self.phi_type](x, 1)

    def sector_kv_summary(self, phi_K, V, d):
        """Mean of the per-position outer products within each of d x d sectors:

            M(s,t) = mean_{(u,v) in sector (s,t)} phi(K)_{u,v} (x) V_{u,v}

        i.e. exactly the "pool the outer-product field" operation the report
        describes, computed without ever materialising that field. At d=1 this
        is the linear-attention KV summary mean_n[phi(K)_n (x) V_n]; when the
        input is already at resolution d x d (one position per sector) it
        reduces to the elementwise outer product the legacy code computed.

        phi_K: (B*h, d_q/h, hk, wk), V: (B*h, d_v/h, hk, wk)
        returns: (B*h, d*d, d_q/h, d_v/h)
        """
        Bh, cq, hk, wk = phi_K.shape
        cv = V.shape[1]
        idx, counts = _sector_gather(hk, wk, d, phi_K.device)
        flat = idx.reshape(-1)
        Kg = _pad_positions(phi_K)[:, :, flat].reshape(Bh, cq, d * d, -1)
        Vg = _pad_positions(V)[:, :, flat].reshape(Bh, cv, d * d, -1)
        M = torch.einsum("bisn,bjsn->bsij", Kg, Vg)
        return M / counts.to(M.dtype).clamp(min=1).view(1, d * d, 1, 1)

    def sector_readout(self, phi_Q, M, d):
        """Mode-B readout: each query reads out from the summary of the sector
        it lies in, O_p = phi(Q)_p^T M(sector(p)). The query grid is cut into
        the same d x d sectors as the K/V grid was (by fraction of the grid, so
        the two grids need not have the same resolution).

        phi_Q: (B*h, d_q/h, H, W), M: (B*h, d*d, d_q/h, d_v/h)
        returns: (B*h, d_v/h, H, W)
        """
        Bh, cq, H, W = phi_Q.shape
        cv = M.shape[-1]
        n = H * W
        idx, _ = _sector_gather(H, W, d, phi_Q.device)
        flat = idx.reshape(-1)
        Qg = _pad_positions(phi_Q)[:, :, flat].reshape(Bh, cq, d * d, -1)
        Og = torch.einsum("bsij,bisn->bjsn", M, Qg)
        # Og's dtype, not phi_Q's: under autocast the einsum returns bfloat16.
        out = torch.zeros(Bh, cv, n + 1, dtype=Og.dtype, device=Og.device)
        # every real position appears exactly once in `flat`; the pad slot n
        # appears many times and is sliced off, so the duplicate writes are
        # harmless.
        out.index_copy_(2, flat, Og.reshape(Bh, cv, -1))
        return out[:, :, :n].reshape(Bh, cv, H, W)

    def spatial_flick_attention(self, x):
        Q = self.q_net(x)

        if not self.use_adaptive_kv_kernel:
            phi_Q_full = self.phi(Q)
            # Static-kernel control: same shape/groups/receptive field as the
            # adaptive path, but a single ordinary learned Conv2d instead of
            # a per-sample/head data-dependent kernel.
            QKV = self.static_kv_conv(phi_Q_full)
            B, Dv, H, W = QKV.shape
            h = self.num_heads
            if h > 1:
                QKV = self.head_unification(QKV)
            QKV = torch.nn.functional.layer_norm(QKV, QKV.shape[1:])
            return QKV

        K = self.k_net(x)
        V = self.v_net(x)

        B, Dq, H, W = Q.shape
        _, Dv, _, _ = V.shape
        _, Dm, _, _ = x.shape
        h = self.num_heads

        # phi is applied AFTER the head split, so any phi that reduces over the
        # channel axis reduces within one head -- matching ExactLinearAttention,
        # which applies phi to (B, h, N, d/h) over dim -1. This ordering was the
        # other way round until 2026-09-08, which was invisible for five of the
        # six phi (the four pointwise ones are unaffected by a reshape, and
        # relu_pow_norm's torch.norm has no `dim`, so it reduces over the whole
        # tensor either way) but broke the identity for the per-token relu_l2 at
        # num_heads > 1: rel_err 2.5e-1 instead of 1e-16. Caught by extending
        # tests/test_flick_generalizes_linear_attention.py to all six phi.
        phi_Q = self.phi(self.break_into_heads(Q))
        phi_K = self.phi(self.break_into_heads(K))
        V = self.break_into_heads(V)

        # Reduce phi(K)/V to the intermediate landmark resolution, if any.
        # Under "pool" this is an explicit area pool of phi(K) and V; under
        # "stride"/"dilate" k_net/v_net already emitted that resolution, and
        # under kv_reduction=None nothing is reduced at all.
        if self.kv_projection_mode == "pool" and self.kv_reduction is not None:
            phi_K = self.sum_pool_to_resolution(phi_K, output_resolution=self.kv_reduction)
            V = self.sum_pool_to_resolution(V, output_resolution=self.kv_reduction)

        d = self.kv_kernel_size
        # (B*h, d*d, Dq/h, Dv/h). When the K/V grid is already d x d this is the
        # elementwise outer product the legacy code computed (counts == 1), so
        # kv_readout="conv" with kv_reduction=kv_kernel_size is bit-for-bit the
        # old path; when it is coarser, each sector sums several genuine
        # per-position outer products and keeps the within-sector covariance.
        KV = self.sector_kv_summary(phi_K, V, d)
        _stat_update(self, "M", KV)

        if self.kv_clamp:
            abs_max = 32 / (d**2)
            KV = KV.clamp(min=-abs_max, max=abs_max)

        excited = None
        if self.use_attention_bias:
            # Squeeze and excite bias
            squeezed = x.mean(dim=(2, 3))
            excited = self.bias_net(squeezed)

        if self.kv_readout == "sector":
            QKV = self.sector_readout(phi_Q, KV, d)
            QKV = QKV.reshape(B, Dv, H, W)
            if excited is not None:
                QKV = QKV + excited.view(B, Dv, 1, 1)
        else:
            # (B*h, d*d, Dq/h, Dv/h) -> grouped conv weight (B*h*Dv/h, Dq/h, d, d)
            KV = KV.permute(0, 3, 2, 1).reshape(B * h, Dv // h, Dq // h, d, d)
            KV = KV.reshape(-1, *KV.shape[2:])

            # Reshape Q into a single B * Dq channel image
            phi_Q = phi_Q.reshape(-1, *phi_Q.shape[2:]).unsqueeze(0)

            # QKV is grouped (B*h groups) convolution of Q with KV
            QKV = torch.nn.functional.conv2d(
                phi_Q,
                KV,
                bias=None if excited is None else excited.reshape(-1),
                groups=B * h,
                padding=self.kv_padding,
                stride=self.kv_stride,
                dilation=int(self.internal_resolution[0] * self.kv_dilation_factor) if self.kv_dilation_factor else 1,
            )
            QKV = QKV.view(B, Dv, H, W)

        _stat_update(self, "QKV", QKV)

        # Unify heads
        if h > 1:
            QKV = self.head_unification(QKV)

        QKV = torch.nn.functional.layer_norm(QKV, QKV.shape[1:])

        return QKV

    def forward(self, x):
        B, D, H, W = x.shape
        attn = self.spatial_flick_attention(x)
        return attn


class FLICK_TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        embed_dim=256,
        hidden_dim=512,
        q_dim=512,
        v_dim=256,
        num_heads=8,
        dropout=0.0,
        internal_resolution=(32, 32),
        block_index=0,
        kernel_size=1,
        **flick_attention_kwargs,
    ):
        """Attention Block.

        Args:
            embed_dim: Dimensionality of input and attention feature vectors
            hidden_dim: Dimensionality of hidden layer in feed-forward network
                         (usually 2-4x larger than embed_dim)
            num_heads: Number of heads to use in the Multi-Head Attention block
            dropout: Amount of dropout to apply in the feed-forward network
            kernel_size: default kernel size applied to every FLICKAttention projection
                         (query/key/value/kv/head-unification) unless overridden via
                         flick_attention_kwargs (e.g. kv_kernel_size=5).
        """
        super().__init__()

        same_pad = same_padding(kernel_size, format="single")
        attention_kwargs = dict(
            query_projection_kernel_size=kernel_size,
            key_projection_kernel_size=kernel_size,
            value_projection_kernel_size=kernel_size,
            kv_kernel_size=kernel_size,
            head_unification_kernel_size=kernel_size,
            query_projection_padding=same_pad,
            key_projection_padding=same_pad,
            value_projection_padding=same_pad,
            kv_padding=same_pad,
            head_unification_padding=same_pad,
        )
        attention_kwargs.update(flick_attention_kwargs)

        self.layer_norm_1 = torch.nn.LayerNorm((embed_dim, *internal_resolution))
        self.attention = FLICKAttention(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            q_dim=q_dim,
            v_dim=v_dim,
            num_heads=num_heads,
            dropout=dropout,
            internal_resolution=internal_resolution,
            block_index=block_index,
            **attention_kwargs,
        )
        self.layer_norm_2 = torch.nn.LayerNorm((embed_dim, *internal_resolution))
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Conv2d(embed_dim, hidden_dim, kernel_size=kernel_size, padding=same_padding(kernel_size, format="single")),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Conv2d(hidden_dim, embed_dim, kernel_size=kernel_size, padding=same_padding(kernel_size, format="single")),
            torch.nn.Dropout(dropout),
        )
        self.num_heads = num_heads
        self.block_index = block_index
        self.q_dim = q_dim
        self.v_dim = v_dim
        self.embed_dim = embed_dim
        self.kernel_size = kernel_size

    def forward(self, x):
        B, D, H, W = x.shape
        Dq = self.q_dim
        Dv = self.v_dim
        after_norm_1 = self.layer_norm_1(x)

        attn = self.attention(after_norm_1)
        # assert_shape(attn, (B, D, H, W))

        x = x + attn
        # assert_shape(x, (B, D, H, W))

        x = self.layer_norm_2(x)
        # assert_shape(x, (B, D, H, W))

        x = x + self.feed_forward(x)
        # assert_shape(x, (B, D, H, W))
        return x


class ExactLinearAttention(torch.nn.Module):
    """Independently-implemented, provably-exact global linear attention:
    phi(Q) @ mean_n[phi(K)_n (x) V_n] computed directly on flattened
    (B, N, D) tokens via plain nn.Linear + einsum -- no conv/grouped-conv
    machinery, no pooling.

    Built 2026-08-26 as a sanity-check control (see EXPERIMENT_PLAN.md P0.12):
    the assumption that FLICKAttention's kv_kernel_size=1 (any kv_projection_mode)
    already *is* this quantity turns out NOT to hold under the current code.
    FLICKAttention pools phi(K) and V to a landmark *before* the outer product
    (mean(phi(K)) (x) mean(V), a rank-1 approximation); this module computes
    the outer product per-token *first*, then averages (mean(phi(K) (x) V),
    the actual sum/mean the textbook linear-attention formula requires). The
    two are mathematically different quantities in general (mean(A) (x) mean(B)
    != mean(A (x) B) unless A/B don't covary across tokens) -- verified
    numerically to diverge substantially, not just by float noise. This module
    matches FLICKAttention's old, pre-2026-08-25 "build full field then pool"
    code path to float32 precision (~1e-7) instead.
    """

    def __init__(self, embed_dim, num_heads, q_dim=None, v_dim=None, dropout=0.0, phi_type="relu_pow_norm", bias=True, use_attention_bias=True):
        super().__init__()
        q_dim = q_dim or embed_dim
        v_dim = v_dim or embed_dim
        assert q_dim % num_heads == 0 and v_dim % num_heads == 0
        self.num_heads = num_heads
        self.q_dim = q_dim
        self.v_dim = v_dim
        self.phi_type = phi_type
        self.use_attention_bias = use_attention_bias
        self.q_net = torch.nn.Linear(embed_dim, q_dim, bias=bias)
        self.k_net = torch.nn.Linear(embed_dim, q_dim, bias=bias)
        self.v_net = torch.nn.Linear(embed_dim, v_dim, bias=bias)
        self.head_unification = torch.nn.Linear(v_dim, embed_dim, bias=bias) if num_heads > 1 else None
        self.bias_net = torch.nn.Linear(embed_dim, v_dim) if use_attention_bias else None
        self.dropout = torch.nn.Dropout(dropout)

    def phi(self, x):
        # ExactLinearAttention layout is (B, h, N, d/h): channels at dim -1.
        return PHI_FNS[self.phi_type](x, -1)

    def forward(self, x):
        B, D, H, W = x.shape
        N = H * W
        h = self.num_heads
        x_tok = x.flatten(2).transpose(1, 2)  # (B, N, D)

        Q, K, V = self.q_net(x_tok), self.k_net(x_tok), self.v_net(x_tok)

        def split_heads(t, dim):
            return t.view(B, N, h, dim // h).permute(0, 2, 1, 3)  # (B, h, N, dim/h)

        phi_Q = self.phi(split_heads(Q, self.q_dim))
        phi_K = self.phi(split_heads(K, self.q_dim))
        Vh = split_heads(V, self.v_dim)

        KV = torch.einsum("bhnk,bhnv->bhkv", phi_K, Vh) / N  # exact mean_n[phi(K)_n (x) V_n]
        _stat_update(self, "M", KV)
        out = torch.einsum("bhnk,bhkv->bhnv", phi_Q, KV)  # phi(Q) @ KV, per token
        _stat_update(self, "QKV", out)
        out = out.permute(0, 2, 1, 3).reshape(B, N, self.v_dim)

        if self.use_attention_bias:
            squeezed = x_tok.mean(dim=1)  # == x.mean(dim=(2,3)), matches FLICKAttention's squeeze-excite bias
            out = out + self.bias_net(squeezed).unsqueeze(1)

        out = self.dropout(out)
        if self.head_unification is not None:
            out = self.head_unification(out)

        out_spatial = out.transpose(1, 2).reshape(B, -1, H, W)
        out_spatial = torch.nn.functional.layer_norm(out_spatial, out_spatial.shape[1:])
        return out_spatial


# ----------------------------------------------------------------------------------
# Examples
# ----------------------------------------------------------------------------------

if __name__ == "__main__":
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