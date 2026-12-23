"""Kernel feature maps phi(.) for linear attention: sim(q, k) = phi(q)^T phi(k).

The feature map is the main thing that distinguishes published linear-attention variants:

    "elu"      phi(x) = elu(x) + 1                      Katharopoulos et al. 2020 (arXiv:2006.16236)
    "relu"     phi(x) = relu(x)                         EfficientViT (arXiv:2205.14756), SANA (arXiv:2410.10629)
    "softmax"  q: softmax over channels,                Efficient Attention, Shen et al. 2021 (arXiv:1812.01243)
               k: softmax over positions
    "focused"  ||relu(x)|| * relu(x)^p / ||relu(x)^p||  FLatten, Han et al. 2023 (arXiv:2308.00442)
    "performer"  exp(Wx - ||x||^2 / 2), W random        Performer / FAVOR+, Choromanski et al. 2021 (arXiv:2009.14794)
               and fixed: approximates softmax attention

Every map takes the tensor plus the index of its channel dim and its token/spatial dims,
so the same object works for token layout (B, h, N, d) and channel-first maps
(B, h, d, *spatial).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureMap(nn.Module):
    # True if phi(x_i) depends only on position i. Causal attention needs this:
    # a map that normalises over positions would leak future tokens.
    pointwise = True

    def forward(self, x, role: str, channel_dim: int, token_dims: tuple):
        raise NotImplementedError


class EluFeatureMap(FeatureMap):
    def forward(self, x, role, channel_dim, token_dims):
        return F.elu(x) + 1.0


class ReLUFeatureMap(FeatureMap):
    def forward(self, x, role, channel_dim, token_dims):
        return F.relu(x)


class SoftmaxFeatureMap(FeatureMap):
    """Shen et al.: rows of phi(Q) and columns of phi(K) are distributions, so the
    normaliser phi(q)^T sum_j phi(k_j) is exactly 1 (dividing by it is then a no-op)."""

    pointwise = False

    def forward(self, x, role, channel_dim, token_dims):
        if role == "q":
            return x.softmax(dim=channel_dim)
        x = x - x.amax(dim=token_dims, keepdim=True)
        x = x.exp()
        return x / x.sum(dim=token_dims, keepdim=True)


class FocusedFeatureMap(FeatureMap):
    """FLatten's focused map: raises relu(x) to the power p (sharpening which channels
    dominate) while keeping the vector norm, with a learnable per-channel scale.
    Applied per head here (the reference implementation normalises over all heads)."""

    def __init__(self, num_heads: int, head_dim: int, p: float = 3.0):
        super().__init__()
        self.p = p
        self.scale = nn.Parameter(torch.zeros(num_heads, head_dim))

    def forward(self, x, role, channel_dim, token_dims):
        shape = [1] * x.ndim
        shape[1], shape[channel_dim] = self.scale.shape
        x = (F.relu(x) + 1e-6) / F.softplus(self.scale).view(shape)
        norm = x.norm(dim=channel_dim, keepdim=True)
        x = x ** self.p
        return x * (norm / x.norm(dim=channel_dim, keepdim=True))


class PerformerFeatureMap(FeatureMap):
    """FAVOR+: positive random features whose inner product is an unbiased estimate of softmax attention's kernel,
    E[phi(q)^T phi(k)] = exp(q^T k / sqrt(d)). More features (default: head_dim) give a better estimate.

    W has orthogonal rows with Gaussian norms, one matrix per head. It is a fixed buffer, saved with the model, and
    comes from its own generator, so building the layer does not shift the random numbers of the other weights.
    The exponent is shifted by its maximum to avoid overflow; the attention normaliser cancels that factor. For keys
    the maximum runs over positions, hence pointwise = False."""

    pointwise = False

    def __init__(self, num_heads: int, head_dim: int, num_features: int | None = None, seed: int = 0):
        super().__init__()
        m = num_features or head_dim
        g = torch.Generator().manual_seed(seed)
        heads = []
        for _ in range(num_heads):
            rows = []
            for _ in range(-(-m // head_dim)):
                q, r = torch.linalg.qr(torch.randn(head_dim, head_dim, generator=g))
                rows.append(q * r.diagonal().sign())  # QR's sign convention alone would bias the directions
            norms = torch.randn(m, head_dim, generator=g).norm(dim=1, keepdim=True)
            heads.append(torch.cat(rows)[:m] * norms)
        self.register_buffer("W", torch.stack(heads))  # (h, m, d)
        self.scale = head_dim ** -0.25

    def forward(self, x, role, channel_dim, token_dims):
        x = x.movedim(channel_dim, -1) * self.scale                       # (B, h, *tokens, d)
        y = torch.einsum("bh...d,hmd->bh...m", x, self.W.to(x.dtype)) - x.square().sum(-1, keepdim=True) / 2
        y = y.movedim(-1, channel_dim)
        dims = (channel_dim,) if role == "q" else (channel_dim, *token_dims)
        return (y - y.detach().amax(dim=dims, keepdim=True)).exp()


FEATURE_MAPS = {
    "elu": EluFeatureMap,
    "relu": ReLUFeatureMap,
    "softmax": SoftmaxFeatureMap,
    "focused": FocusedFeatureMap,
    "performer": PerformerFeatureMap,
}


def build_feature_map(name, num_heads: int, head_dim: int, **kwargs) -> FeatureMap:
    """Build by name, or pass an already-constructed FeatureMap through."""
    if isinstance(name, FeatureMap):
        return name
    if name not in FEATURE_MAPS:
        raise ValueError(f"unknown feature map {name!r}; choose from {sorted(FEATURE_MAPS)}")
    if name in ("focused", "performer"):
        return FEATURE_MAPS[name](num_heads, head_dim, **kwargs)
    return FEATURE_MAPS[name](**kwargs)
