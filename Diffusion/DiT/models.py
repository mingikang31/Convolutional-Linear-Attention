# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp

# The attention layers live in <repo>/Module; set CLA_REPO if this folder was copied elsewhere.
_REPO = os.environ.get("CLA_REPO", str(Path(__file__).resolve().parents[2]))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from Module import CLA2d  # noqa: E402
from Module.FLICK import FLICKAttention  # noqa: E402
from Module.factory import TOKEN_ATTENTIONS, build_token_attention  # noqa: E402


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#                         Interchangeable Attention Layers                      #
#################################################################################

def match_fused_qkv_init(blocks, dim):
    """Give separate Q/K/V projections the weight scale of one Xavier-initialized nn.Linear(dim, 3 * dim).

    Xavier's range depends on fan-out, so CLA's q_proj / kv_proj and ConvNN's W_q / W_k / W_v start 1.15-1.41x
    larger than the fused qkv layer of mha, mhla and kvt (see fixed_errors.md, section 8). Call this after the
    model's Xavier init: it rescales those weights and draws no random numbers, so with the same seed only the
    scale differs from the legacy init. Fused qkv layers and output projections are left alone.
    Wider projections (--attn-kv-stride-type full, --attn-qkv-kernel) keep PyTorch's default init in the legacy setting. Here
    they get zero bias and the fused layer's std / sqrt(number of kernel positions), i.e. the same output variance.
    ConvNN's convolution over the neighbors (depthwise: all ones) and CLA's kv_down (average pooling) are not
    projections and must keep their own init.
    """
    for block in blocks:
        for name, m in block.attn.named_modules():
            if name.split(".")[-1] not in ("q", "kv", "q_proj", "kv_proj", "W_q", "W_k", "W_v",
                                           "q_net", "k_net", "v_net"):
                continue
            fan_out, fan_in = m.weight.shape[:2]
            with torch.no_grad():
                if m.weight[0, 0].numel() == 1:  # Xavier: U(-b, b) with b = sqrt(6 / (fan_in + fan_out))
                    m.weight.mul_(math.sqrt((fan_in + fan_out) / (dim + 3 * dim)))
                else:                            # PyTorch default: b = 1 / sqrt(fan_in * positions)
                    m.weight.mul_(math.sqrt(6 * fan_in / (dim + 3 * dim)))
                    if m.bias is not None:
                        m.bias.zero_()


class TokenCLA(nn.Module):
    """CLA2d on DiT's (N, T, D) tokens: the square token grid is viewed as a (N, D, h, w) map."""
    def __init__(self, dim, num_heads, **cla_kwargs):
        super().__init__()
        self.cla = CLA2d(dim, num_heads, **cla_kwargs)

    def forward(self, x):
        N, T, D = x.shape
        h = int(T ** 0.5)
        assert h * h == T, "TokenCLA needs a square token grid"
        y = self.cla(x.transpose(1, 2).reshape(N, D, h, h))
        return y.flatten(2).transpose(1, 2)


class TokenFLICK(nn.Module):
    """FLICKAttention (Module/FLICK.py, used unchanged) on DiT's (N, T, D) tokens, viewed as a (N, D, h, w) map.

    readout "sector": k x k regions, each query reads the summary of its own region (k = 1: linear attention).
            "conv":   the k x k grid of summaries is the weight of a k x k grouped conv on phi(Q) (k odd).
            "static": control, an ordinary learned k x k grouped conv on phi(Q); no K, V or squeeze-excite bias.
    reduction: area-pool phi(K) and V to this grid first. 0 = FLICK's default: none for "sector"; k for "conv", which
            makes every summary rank-1.
    Q, K, V and the head merging are pointwise. FLICK's defaults (3x3 K/V and head convs, dilation = grid size) are
    overridden here, so internal_resolution, which only sets dilations and strided projections, is not needed.
    """
    def __init__(self, dim, num_heads, readout="sector", k=1, reduction=0, phi="elu1"):
        super().__init__()
        if readout != "sector" and k % 2 == 0:
            raise ValueError(f"FLICK readout {readout!r} needs an odd k to keep the resolution, got {k}")
        if readout == "static" and reduction:
            raise ValueError("FLICK readout 'static' has no K/V to reduce")
        self.flick = FLICKAttention(
            embed_dim=dim, q_dim=dim, v_dim=dim, num_heads=num_heads,
            query_projection_kernel_size=1, key_projection_kernel_size=1, value_projection_kernel_size=1,
            query_projection_padding=0, key_projection_padding=0, value_projection_padding=0,
            head_unification_kernel_size=1, head_unification_padding=0,
            query_projection_dilation_factor=0, key_projection_dilation_factor=0, value_projection_dilation_factor=0,
            kv_dilation_factor=0, head_unification_dilation_factor=0,
            kv_readout="sector" if readout == "sector" else "conv", use_adaptive_kv_kernel=readout != "static",
            kv_kernel_size=k, kv_padding=k // 2, kv_reduction=reduction or None, phi_type=phi,
        )

    def forward(self, x):
        N, T, D = x.shape
        h = int(T ** 0.5)
        assert h * h == T, "TokenFLICK needs a square token grid"
        y = self.flick(x.transpose(1, 2).reshape(N, D, h, h))
        return y.flatten(2).transpose(1, 2)


def build_attention(attention, dim, num_heads, **attn_kwargs):
    """Token-layout attention for DiTBlock. All take and return (N, T, D)."""
    if attention == "mha":    # softmax attention: the original DiT layer (checkpoint-compatible)
        return Attention(dim, num_heads=num_heads, qkv_bias=True, **attn_kwargs)
    if attention == "cla":    # convolutional linear attention on the token grid
        return TokenCLA(dim, num_heads, qkv_bias=True, **attn_kwargs)
    if attention == "flick":  # linear attention with regional or conv-readout summaries
        return TokenFLICK(dim, num_heads, **attn_kwargs)
    if attention in TOKEN_ATTENTIONS:  # mhla, kvt, convnn, convnn-sampled, convnn-fast (Module/factory.py)
        return build_token_attention(attention, dim, num_heads, **attn_kwargs)
    raise ValueError(f"unknown attention {attention!r}; expected 'mha', 'cla', 'flick' or one of {TOKEN_ATTENTIONS}")


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core DiT Model                                #
#################################################################################

class MixMlp(nn.Module):
    """MixFFN (SegFormer; also SANA): the DiT MLP with a 3x3 depthwise conv on its hidden layer.

    Linear -> 3x3 depthwise conv on the token grid -> GELU -> Linear. Takes and returns (N, T, D) with T a square
    number. Parameter names fc1 / fc2 match timm's Mlp; the conv keeps PyTorch's default init (DiT's init only
    touches Linear layers and 1x1 convs), as in Segmentation/models/blocks.py. Adds 10 * hidden parameters per block
    (0.37M for DiT-B/2).
    """
    def __init__(self, in_features, hidden_features, act_layer):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, padding=1, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        n, t, _ = x.shape
        h = math.isqrt(t)
        x = self.fc1(x).transpose(1, 2).reshape(n, -1, h, h)
        x = self.dwconv(x).flatten(2).transpose(1, 2)
        return self.fc2(self.act(x))


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    ffn: "mlp" (original) or "mix" (MixMlp: 3x3 depthwise conv on the hidden layer).
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attention="mha", attn_kwargs=None, ffn="mlp"):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = build_attention(attention, hidden_size, num_heads, **(attn_kwargs or {}))
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        if ffn == "mlp":
            self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        elif ffn == "mix":
            self.mlp = MixMlp(hidden_size, mlp_hidden_dim, approx_gelu)
        else:
            raise ValueError(f"unknown ffn {ffn!r}; expected 'mlp' or 'mix'")
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
        attention="mha",
        attn_kwargs=None,
        attn_init="fused",
        ffn="mlp",
    ):
        super().__init__()
        self.attn_init = attn_init
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, attention=attention, attn_kwargs=attn_kwargs,
                     ffn=ffn)
            for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1):  # CLA's projections
                torch.nn.init.xavier_uniform_(module.weight.view(module.out_channels, -1))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # Same Q/K/V weight scale for every attention type:
        if self.attn_init == "fused":
            match_fused_qkv_init(self.blocks, self.pos_embed.shape[-1])

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(t)                   # (N, D)
        y = self.y_embedder(y, self.training)    # (N, D)
        c = t + y                                # (N, D)
        for block in self.blocks:
            x = block(x, c)                      # (N, T, D)
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                                   DiT Configs                                  #
#################################################################################

def DiT_XL_2(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def DiT_XL_4(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def DiT_XL_8(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)

def DiT_L_2(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def DiT_L_4(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def DiT_L_8(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)

def DiT_B_2(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def DiT_B_4(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def DiT_B_8(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)

def DiT_S_2(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def DiT_S_4(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)

def DiT_S_8(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)


DiT_models = {
    'DiT-XL/2': DiT_XL_2,  'DiT-XL/4': DiT_XL_4,  'DiT-XL/8': DiT_XL_8,
    'DiT-L/2':  DiT_L_2,   'DiT-L/4':  DiT_L_4,   'DiT-L/8':  DiT_L_8,
    'DiT-B/2':  DiT_B_2,   'DiT-B/4':  DiT_B_4,   'DiT-B/8':  DiT_B_8,
    'DiT-S/2':  DiT_S_2,   'DiT-S/4':  DiT_S_4,   'DiT-S/8':  DiT_S_8,
}
