import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class OverlapPatchEmbed(nn.Module):
    """Overlapped patch embedding for each stage."""

    def __init__(self, patch_size=7, stride=4, in_channels=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H', W')
        _, _, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = self.norm(x)
        return x, H, W


class EfficientSelfAttention(nn.Module):
    """Efficient Self-Attention with reduction."""

    def __init__(self, dim, num_heads=8, sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape

        # Query
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Key and Value with spatial reduction
        if self.sr_ratio > 1:
            x_ = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
            x_ = self.sr(x_)
            x_ = rearrange(x_, 'b c h w -> b (h w) c')
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)

        return x


class MixFFN(nn.Module):
    """Mix-FFN with depth-wise convolution for positional encoding."""

    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = nn.Conv2d(
            hidden_features,
            hidden_features,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features
        )
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        x = self.dwconv(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = F.gelu(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer block with efficient attention and Mix-FFN."""

    def __init__(self, dim, num_heads, mlp_ratio=4., sr_ratio=1, drop_path=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio)

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MixFFN(in_features=dim, hidden_features=mlp_hidden_dim)

        self.drop_path = nn.Identity()
        if drop_path > 0.:
            self.drop_path = DropPath(drop_path)

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class MixTransformerEncoder(nn.Module):
    """Mix Transformer Encoder - Hierarchical Transformer backbone."""

    def __init__(
        self,
        in_channels=3,
        embed_dims=[64, 128, 256, 512],
        num_heads=[1, 2, 4, 8],
        mlp_ratios=[4, 4, 4, 4],
        depths=[3, 4, 6, 3],
        sr_ratios=[8, 4, 2, 1],
        drop_path_rate=0.1
    ):
        super().__init__()
        self.depths = depths
        self.num_stages = len(depths)

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # Build stages
        cur = 0
        self.stages = nn.ModuleList()

        for i in range(self.num_stages):
            # Patch embedding
            if i == 0:
                patch_embed = OverlapPatchEmbed(
                    patch_size=7,
                    stride=4,
                    in_channels=in_channels,
                    embed_dim=embed_dims[i]
                )
            else:
                patch_embed = OverlapPatchEmbed(
                    patch_size=3,
                    stride=2,
                    in_channels=embed_dims[i-1],
                    embed_dim=embed_dims[i]
                )

            # Transformer blocks
            blocks = nn.ModuleList([
                TransformerBlock(
                    dim=embed_dims[i],
                    num_heads=num_heads[i],
                    mlp_ratio=mlp_ratios[i],
                    sr_ratio=sr_ratios[i],
                    drop_path=dpr[cur + j]
                )
                for j in range(depths[i])
            ])

            norm = nn.LayerNorm(embed_dims[i])
            cur += depths[i]

            self.stages.append(nn.ModuleDict({
                'patch_embed': patch_embed,
                'blocks': blocks,
                'norm': norm
            }))

    def forward(self, x):
        outputs = []

        for i, stage in enumerate(self.stages):
            # Patch embedding
            if i == 0:
                x, H, W = stage['patch_embed'](x)
            else:
                # Reshape back to image format for next patch embedding
                x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
                x, H, W = stage['patch_embed'](x)

            # Transformer blocks
            for block in stage['blocks']:
                x = block(x, H, W)

            x = stage['norm'](x)
            x_out = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
            outputs.append(x_out)

        return outputs


class MLPDecoder(nn.Module):
    """All-MLP decoder for SegFormer."""

    def __init__(self, in_channels=[64, 128, 256, 512], num_classes=150, embed_dim=768):
        super().__init__()
        self.num_classes = num_classes

        # Linear layers to project each stage to embed_dim
        self.linear_c = nn.ModuleList([
            nn.Conv2d(in_ch, embed_dim, kernel_size=1)
            for in_ch in in_channels
        ])

        # Fusion layer
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(in_channels), embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )

        # Final prediction layer
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, features):
        # features: list of [B, C_i, H_i, W_i] from each stage
        _, _, H, W = features[0].shape

        # Upsample all features to the same resolution (1/4 of input)
        upsampled_features = []
        for i, feature in enumerate(features):
            # Project to embed_dim
            feature = self.linear_c[i](feature)
            # Upsample to H x W (size of first feature map)
            if i > 0:
                feature = F.interpolate(feature, size=(H, W), mode='bilinear', align_corners=False)
            upsampled_features.append(feature)

        # Concatenate and fuse
        x = torch.cat(upsampled_features, dim=1)
        x = self.linear_fuse(x)

        # Final prediction
        x = self.linear_pred(x)

        return x


class SegFormer(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers

    Args:
        in_channels: Number of input channels (default: 3)
        num_classes: Number of segmentation classes
        model_size: Model variant ('B0', 'B1', 'B2', 'B3', 'B4', 'B5')
        pretrained: Whether to load pretrained weights
    """

    def __init__(self, in_channels=3, num_classes=150, model_size='B0'):
        super().__init__()

        # Model configurations for different variants
        configs = {
            'B0': {
                'embed_dims': [32, 64, 160, 256],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [4, 4, 4, 4],
                'depths': [2, 2, 2, 2],
                'sr_ratios': [8, 4, 2, 1],
                'decoder_dim': 256
            },
            'B1': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [4, 4, 4, 4],
                'depths': [2, 2, 2, 2],
                'sr_ratios': [8, 4, 2, 1],
                'decoder_dim': 256
            },
            'B2': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [4, 4, 4, 4],
                'depths': [3, 4, 6, 3],
                'sr_ratios': [8, 4, 2, 1],
                'decoder_dim': 768
            },
            'B3': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [4, 4, 4, 4],
                'depths': [3, 4, 18, 3],
                'sr_ratios': [8, 4, 2, 1],
                'decoder_dim': 768
            },
            'B4': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [4, 4, 4, 4],
                'depths': [3, 8, 27, 3],
                'sr_ratios': [8, 4, 2, 1],
                'decoder_dim': 768
            },
            'B5': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [4, 4, 4, 4],
                'depths': [3, 6, 40, 3],
                'sr_ratios': [8, 4, 2, 1],
                'decoder_dim': 768
            }
        }

        assert model_size in configs, f"Model size must be one of {list(configs.keys())}"
        config = configs[model_size]

        # Encoder
        self.encoder = MixTransformerEncoder(
            in_channels=in_channels,
            embed_dims=config['embed_dims'],
            num_heads=config['num_heads'],
            mlp_ratios=config['mlp_ratios'],
            depths=config['depths'],
            sr_ratios=config['sr_ratios']
        )

        # Decoder
        self.decoder = MLPDecoder(
            in_channels=config['embed_dims'],
            num_classes=num_classes,
            embed_dim=config['decoder_dim']
        )

    def forward(self, x):
        # x: (B, 3, H, W)
        input_size = x.shape[2:]

        # Encoder: extract multi-scale features
        features = self.encoder(x)

        # Decoder: fuse features and predict
        out = self.decoder(features)

        # Upsample to input resolution
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=False)

        return out


def segformer_b0(num_classes=150, in_channels=3):
    """SegFormer-B0 model"""
    return SegFormer(in_channels=in_channels, num_classes=num_classes, model_size='B0')


def segformer_b1(num_classes=150, in_channels=3):
    """SegFormer-B1 model"""
    return SegFormer(in_channels=in_channels, num_classes=num_classes, model_size='B1')


def segformer_b2(num_classes=150, in_channels=3):
    """SegFormer-B2 model"""
    return SegFormer(in_channels=in_channels, num_classes=num_classes, model_size='B2')


def segformer_b3(num_classes=150, in_channels=3):
    """SegFormer-B3 model"""
    return SegFormer(in_channels=in_channels, num_classes=num_classes, model_size='B3')


def segformer_b4(num_classes=150, in_channels=3):
    """SegFormer-B4 model"""
    return SegFormer(in_channels=in_channels, num_classes=num_classes, model_size='B4')


def segformer_b5(num_classes=150, in_channels=3):
    """SegFormer-B5 model"""
    return SegFormer(in_channels=in_channels, num_classes=num_classes, model_size='B5')


if __name__ == '__main__':
    # Test the model
    model = segformer_b0(num_classes=19)
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
