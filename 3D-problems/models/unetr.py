"""UNETR (Hatamizadeh et al. 2022): a ViT encoder on 3D patches with a convolutional decoder.

The original flattens the volume into (D/p)(H/p)(W/p) tokens and runs softmax self-attention over them
(attention "mha" here). The encoder in this file keeps the token grid as a (B, C, D/p, H/p, W/p) map, so:
    mha / mhla / kvt / convnn   flatten to a sequence inside the attention layer (the original UNETR is mha)
    cla                         CLA3d works on the map directly: the encoder never flattens
Everything else (patch embedding, learned position embedding, MLP, decoder) is shared.

Patch size p (a power of 2) sets the token count: a 96^3 crop gives 6^3 = 216 tokens at p = 16 (the paper),
12^3 = 1,728 at p = 8 and 24^3 = 13,824 at p = 4. The decoder generalizes UNETR's to any p = 2^k: the hidden
states after blocks L/k, 2L/k, ..., L feed k skip paths (paper: p = 16, L = 12 -> blocks 3, 6, 9, 12).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import AttentionConfig, ConvNormAct, LayerNormNd, TransformerBlock

SIZES = {  # hidden, layers, heads
    "tiny": (192, 6, 3),
    "small": (384, 8, 6),
    "base": (768, 12, 12),     # the paper's encoder
}


class ResBlock(nn.Module):
    """Two 3x3x3 conv-norm-acts with a residual (UNETR's UnetResBlock)."""
    def __init__(self, cin, cout):
        super().__init__()
        self.convs = nn.Sequential(ConvNormAct(cin, cout), nn.Conv3d(cout, cout, 3, padding=1, bias=False),
                                   nn.InstanceNorm3d(cout, affine=True))
        self.skip = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.skip(x))


class UpProject(nn.Sequential):
    """Hidden state -> feature map at 2**steps times its resolution (UNETR's UnetrPrUpBlock)."""
    def __init__(self, cin, cout, steps):
        layers = [nn.ConvTranspose3d(cin, cout, 2, stride=2)]
        for _ in range(steps - 1):
            layers += [nn.ConvTranspose3d(cout, cout, 2, stride=2), ConvNormAct(cout, cout)]
        super().__init__(*layers)


class UpBlock(nn.Module):
    """x2 transposed conv, concatenate the skip, residual conv block (UNETR's UnetrUpBlock)."""
    def __init__(self, cin, cout):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, stride=2)
        self.block = ResBlock(2 * cout, cout)

    def forward(self, x, skip):
        return self.block(torch.cat([self.up(x), skip], dim=1))


class UNETR(nn.Module):
    def __init__(self, num_classes, in_channels=1, img_size=(96, 96, 96), patch_size=16, size="base",
                 attn: AttentionConfig = AttentionConfig(attention="mha"), feature_size=16, drop_path=0.0):
        super().__init__()
        k = int(math.log2(patch_size))
        if 2 ** k != patch_size or k < 1:
            raise ValueError(f"patch_size must be a power of 2 >= 2, got {patch_size}")
        if attn.attention == "none":
            raise ValueError("UNETR needs an attention (mha for the original model)")
        hidden, layers, heads = SIZES[size]
        if layers % k:
            layers = k * math.ceil(layers / k)        # skip states need evenly spaced blocks
        self.patch_size, self.k = patch_size, k
        self.grid = tuple(s // patch_size for s in img_size)

        self.patch_embed = nn.Conv3d(in_channels, hidden, patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, hidden, *self.grid))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        rates = torch.linspace(0, drop_path, layers).tolist()
        self.blocks = nn.ModuleList(TransformerBlock(hidden, attn, num_heads=heads, drop_path=r) for r in rates)
        self.norm = LayerNormNd(hidden, eps=1e-6)
        self.skip_at = [layers * j // k - 1 for j in range(1, k + 1)]    # block indices whose outputs are kept

        F_ = feature_size
        self.enc0 = ResBlock(in_channels, F_)                                    # full resolution
        self.skips = nn.ModuleList(UpProject(hidden, F_ * 2 ** j, k - j) for j in range(1, k))   # 1/2 .. 1/2^(k-1)
        self.ups = nn.ModuleList(UpBlock(hidden if j == k - 1 else F_ * 2 ** (j + 1), F_ * 2 ** j)
                                 for j in range(k - 1, 0, -1))
        self.up0 = UpBlock(F_ * 2 if k > 1 else hidden, F_)
        self.head = nn.Conv3d(F_, num_classes, 1)

    def forward(self, x):
        z = self.patch_embed(x)
        pos = self.pos_embed
        if pos.shape[2:] != z.shape[2:]:
            pos = F.interpolate(pos, size=z.shape[2:], mode="trilinear", align_corners=False)
        z = z + pos
        states = []
        for i, block in enumerate(self.blocks):
            z = block(z)
            if i in self.skip_at:
                states.append(z)
        states[-1] = self.norm(states[-1])

        y = states[-1]                                            # 1/p
        for j, up in zip(range(self.k - 1, 0, -1), self.ups):     # to 1/2^j, with the skip from states[j - 1]
            y = up(y, self.skips[j - 1](states[j - 1]))
        y = self.up0(y, self.enc0(x))                             # full resolution
        return self.head(y)
