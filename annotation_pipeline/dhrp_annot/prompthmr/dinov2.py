# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in https://github.com/facebookresearch/dinov2/blob/main/LICENSE
#
# Reduced to the inference path of DINOv2 ViT-L/14 used by PromptHMR.
"""DINOv2 ViT-L/14 patch features."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.norm1, self.attn, self.ls1 = nn.LayerNorm(dim, eps=1e-6), Attention(dim, num_heads), LayerScale(dim)
        self.norm2, self.mlp, self.ls2 = nn.LayerNorm(dim, eps=1e-6), Mlp(dim, 4 * dim), LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoViTL14(nn.Module):
    embed_dim, patch_size, depth, num_heads, grid = 1024, 14, 24, 16, 37   # grid: position embedding of 518 x 518 px

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(self.embed_dim, self.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, self.embed_dim))
        self.blocks = nn.ModuleList([Block(self.embed_dim, self.num_heads) for _ in range(self.depth)])
        self.norm = nn.LayerNorm(self.embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, n):
        """Position embedding resized to n x n patches."""
        pos = self.pos_embed.float()
        s = (n + 0.1) / self.grid   # DINOv2: the offset avoids a rounding error in the interpolation
        patch = pos[:, 1:].reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        patch = F.interpolate(patch, mode='bicubic', antialias=False, scale_factor=(s, s))
        assert patch.shape[-2:] == (n, n)
        return torch.cat([pos[:, :1], patch.permute(0, 2, 3, 1).reshape(1, n * n, -1)], dim=1)

    def forward(self, x):
        """(B, 3, S, S) normalized RGB -> (B, (S / 14)^2, 1024)."""
        x = self.patch_embed(x)
        n = math.isqrt(x.shape[1])
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1)
        x = x + self.interpolate_pos_encoding(n).to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 1:]
