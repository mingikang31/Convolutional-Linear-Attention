"""Space-time transformer for video prediction (MovingMNIST: 10 frames in, 10 frames out).

A ViViT-style encoder used as a predictor, the way VideoGPT / Earthformer-style models are built:
    tubelet embedding  Conv3d with kernel = stride = (pt, ph, pw), + learned space-time position embedding
    depth x TransformerBlock on the (B, C, T/pt, H/ph, W/pw) token grid
    head               LayerNorm, then ConvTranspose3d back to (B, out_channels, T_out, H, W)
The output frames are the next T_out frames (T_out = T_in, so the head simply inverts the tubelet embedding).

Attention (blocks.py): mha flattens all T*H*W tokens (ViViT model 1 / joint space-time attention), pattern
divided uses TimeSformer's divided attention, cla runs CLA3d on the grid without flattening. The tubelet sets
the token count: (2, 4, 4) on 10 x 64 x 64 gives 5 x 16 x 16 = 1,280 tokens, (1, 2, 2) gives 10 x 32 x 32 = 10,240.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import AttentionConfig, LayerNormNd, TransformerBlock


class SpaceTimeTransformer(nn.Module):
    def __init__(self, in_frames=10, out_frames=10, frame_size=(64, 64), channels=1, tubelet=(2, 4, 4), dim=256,
                 depth=8, attn: AttentionConfig = AttentionConfig(attention="mha"), mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        if in_frames != out_frames:
            raise ValueError("this predictor maps T_in frames to T_out = T_in frames")
        self.tubelet = tuple(tubelet)
        self.grid = (in_frames // tubelet[0], frame_size[0] // tubelet[1], frame_size[1] // tubelet[2])
        self.embed = nn.Conv3d(channels, dim, self.tubelet, stride=self.tubelet)
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, *self.grid))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.Sequential(*[TransformerBlock(dim, attn, mlp_ratio=mlp_ratio, drop_path=r) for r in rates])
        self.norm = LayerNormNd(dim, eps=1e-6)
        self.head = nn.ConvTranspose3d(dim, channels, self.tubelet, stride=self.tubelet)

    def forward(self, frames):
        """frames: (B, T, C, H, W) in [0, 1] -> predicted next frames (B, T, C, H, W)."""
        x = self.embed(frames.transpose(1, 2))                     # (B, dim, T', H', W')
        pos = self.pos_embed
        if pos.shape[2:] != x.shape[2:]:
            pos = F.interpolate(pos, size=x.shape[2:], mode="trilinear", align_corners=False)
        x = self.blocks(x + pos)
        return self.head(self.norm(x)).transpose(1, 2)
