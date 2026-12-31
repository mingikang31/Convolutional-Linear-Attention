"""
FCDiT: a fully convolutional DiT that never flattens to tokens.

Same architecture, conditioning (adaLN-Zero) and initialization as DiT in models.py, but every
tensor stays channel-first (N, D, h, w) from patch embedding to output:

    DiT                                         FCDiT
    PatchEmbed -> (N, T, D) tokens              PatchEmbed(flatten=False) -> (N, D, h, w)
    pos_embed (1, T, D)                         pos_embed (1, D, h, w), same sin-cos values
    LayerNorm over D per token                  ChannelLayerNorm over D per pixel (same math)
    timm Attention (nn.Linear q/k/v/proj)       CLA2d (1x1 conv q/k/v/out)  or ConvMHA (softmax)
    Mlp (nn.Linear)                             1x1 conv -> GELU -> 1x1 conv
    adaLN nn.Linear on c                        1x1 conv on c viewed as (N, D, 1, 1)
    final nn.Linear + unpatchify                1x1 conv + pixel_shuffle

The model contains no nn.Linear. On the conditioning vector c, a 1x1 conv is mathematically a
linear layer; on the image path it is the pointwise convolution of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed

from models import DiT, LabelEmbedder, TimestepEmbedder, get_2d_sincos_pos_embed, match_fused_qkv_init
from Module import CLA2d, ConvMultiHeadAttention


def modulate(x, shift, scale):
    """x: (N, D, h, w); shift, scale: (N, D, 1, 1)."""
    return x * (1 + scale) + shift


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel dim at every pixel, without affine parameters (as in DiT)."""
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x.movedim(1, -1), x.shape[1:2], eps=self.eps).movedim(-1, 1)


class ConvTimestepEmbedder(TimestepEmbedder):
    """TimestepEmbedder with 1x1 convs; returns (N, D, 1, 1)."""
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__(hidden_size, frequency_embedding_size)
        self.mlp = nn.Sequential(
            nn.Conv2d(frequency_embedding_size, hidden_size, 1),
            nn.SiLU(),
            nn.Conv2d(hidden_size, hidden_size, 1),
        )

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq[:, :, None, None])


def build_conv_attention(attention, dim, num_heads, **attn_kwargs):
    """Channel-first attention for FCDiTBlock. All take and return (N, D, h, w)."""
    if attention == "cla":
        return CLA2d(dim, num_heads, qkv_bias=True, **attn_kwargs)
    if attention == "mha":
        return ConvMultiHeadAttention(dim, num_heads, dims=2, qkv_bias=True, **attn_kwargs)
    if attention == "mhla":
        raise ValueError("FCDiT is channel-first: there, multi-head linear attention *is* CLA; use 'cla'")
    raise ValueError(f"FCDiT never flattens to tokens, so it supports 'cla' and 'mha' only; {attention!r} works "
                     f"on tokens: use a DiT-* model")


class FCDiTBlock(nn.Module):
    """DiT block with adaLN-Zero conditioning on a (N, D, h, w) feature map."""
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attention="cla", attn_kwargs=None, ffn="mlp"):
        super().__init__()
        self.norm1 = ChannelLayerNorm()
        self.attn = build_conv_attention(attention, hidden_size, num_heads, **(attn_kwargs or {}))
        self.norm2 = ChannelLayerNorm()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        if ffn not in ("mlp", "mix"):
            raise ValueError(f"unknown ffn {ffn!r}; expected 'mlp' or 'mix'")
        # mix: MixFFN, a 3x3 depthwise conv on the hidden layer (PyTorch's default init; the model's init only
        # touches 1x1 convs). Inserted at index 1, so mlp: [conv, GELU, conv] and mix: [conv, dwconv, GELU, conv].
        dw = [nn.Conv2d(mlp_hidden_dim, mlp_hidden_dim, 3, padding=1, groups=mlp_hidden_dim)] if ffn == "mix" else []
        self.mlp = nn.Sequential(
            nn.Conv2d(hidden_size, mlp_hidden_dim, 1),
            *dw,
            nn.GELU(approximate="tanh"),
            nn.Conv2d(mlp_hidden_dim, hidden_size, 1),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Conv2d(hidden_size, 6 * hidden_size, 1))

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FCFinalLayer(nn.Module):
    """1x1 conv to patch_size**2 * out_channels, then pixel_shuffle back to full resolution."""
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.patch_size = patch_size
        self.norm_final = ChannelLayerNorm()
        self.conv = nn.Conv2d(hidden_size, patch_size * patch_size * out_channels, 1)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Conv2d(hidden_size, 2 * hidden_size, 1))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = self.conv(modulate(self.norm_final(x), shift, scale))
        return F.pixel_shuffle(x, self.patch_size)


class FCDiT(nn.Module):
    """Fully convolutional diffusion transformer. Same constructor and call signature as DiT."""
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
        attention="cla",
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

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True, flatten=False)
        self.t_embedder = ConvTimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        self.grid_size = input_size // patch_size
        self.pos_embed = nn.Parameter(torch.zeros(1, hidden_size, self.grid_size, self.grid_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            FCDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, attention=attention, attn_kwargs=attn_kwargs,
                       ffn=ffn)
            for _ in range(depth)
        ])
        self.final_layer = FCFinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # 1x1 convs play the role of DiT's nn.Linear layers and get the same init.
        def _basic_init(module):
            if isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1):
                torch.nn.init.xavier_uniform_(module.weight.view(module.out_channels, -1))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # (T, D) sin-cos table in row-major token order -> (1, D, h, w)
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[1], self.grid_size)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().T.reshape(self.pos_embed.shape))

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # adaLN-Zero: every block starts as the identity, and the output starts at zero.
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.conv.weight, 0)
        nn.init.constant_(self.final_layer.conv.bias, 0)

        # Same Q/K/V weight scale as DiT's fused qkv layer:
        if self.attn_init == "fused":
            match_fused_qkv_init(self.blocks, self.pos_embed.shape[1])

    def forward(self, x, t, y):
        """
        x: (N, C, H, W) latents, t: (N,) timesteps, y: (N,) class labels.
        Returns (N, out_channels, H, W).
        """
        x = self.x_embedder(x) + self.pos_embed                               # (N, D, h, w)
        c = self.t_embedder(t) + self.y_embedder(y, self.training)[:, :, None, None]  # (N, D, 1, 1)
        for block in self.blocks:
            x = block(x, c)                                                    # (N, D, h, w)
        return self.final_layer(x, c)                                          # (N, out_channels, H, W)

    forward_with_cfg = DiT.forward_with_cfg


#################################################################################
#                                  FCDiT Configs                                #
#################################################################################

def FCDiT_XL_2(**kwargs):
    return FCDiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def FCDiT_XL_4(**kwargs):
    return FCDiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)

def FCDiT_L_2(**kwargs):
    return FCDiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def FCDiT_L_4(**kwargs):
    return FCDiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)

def FCDiT_B_2(**kwargs):
    return FCDiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def FCDiT_B_4(**kwargs):
    return FCDiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)

def FCDiT_S_2(**kwargs):
    return FCDiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)

def FCDiT_S_4(**kwargs):
    return FCDiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)


FCDiT_models = {
    'FCDiT-XL/2': FCDiT_XL_2,  'FCDiT-XL/4': FCDiT_XL_4,
    'FCDiT-L/2':  FCDiT_L_2,   'FCDiT-L/4':  FCDiT_L_4,
    'FCDiT-B/2':  FCDiT_B_2,   'FCDiT-B/4':  FCDiT_B_4,
    'FCDiT-S/2':  FCDiT_S_2,   'FCDiT-S/4':  FCDiT_S_4,
}
