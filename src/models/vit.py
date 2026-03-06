from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        assert img_size % patch_size == 0
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W) -> (B,N,D)
        x = self.proj(x)  # (B,D,gh,gw)
        x = x.flatten(2).transpose(1, 2)  # (B,N,D)
        return x

class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.last_attn: Optional[torch.Tensor] = None  # (B,H,N,N)

    def forward(self, x: torch.Tensor, store_attn: bool = False) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x)  # (B,N,3C)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B,H,N,hd)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B,H,N,N)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        if store_attn:
            self.last_attn = attn.detach()

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, qkv_bias: bool = True, drop: float = 0.0, attn_drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout=drop)

    def forward(self, x: torch.Tensor, store_attn: bool = False):
        x = x + self.attn(self.norm1(x), store_attn=store_attn)
        x = x + self.mlp(self.norm2(x))
        return x

def build_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int, cls_token: bool = True) -> torch.Tensor:
    """
    2D sin-cos position embedding, return shape: (1, N(+1), D)
    """
    grid_y = torch.arange(grid_h, dtype=torch.float32)
    grid_x = torch.arange(grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    pos = torch.stack([xx, yy], dim=0)  # (2,gh,gw)
    pos = pos.reshape(2, -1).T  # (N,2)

    assert embed_dim % 4 == 0
    omega = torch.arange(embed_dim // 4, dtype=torch.float32)
    omega = 1. / (10000 ** (omega / (embed_dim // 4)))
    out = []
    for i in range(2):
        p = pos[:, i:i+1]  # (N,1)
        ang = p * omega[None, :]  # (N,D/4)
        out.append(torch.sin(ang))
        out.append(torch.cos(ang))
    pe = torch.cat(out, dim=1)  # (N,D)
    pe = pe.unsqueeze(0)  # (1,N,D)
    if cls_token:
        pe = torch.cat([torch.zeros((1,1,embed_dim)), pe], dim=1)
    return pe

class ViTEncoder(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        gh, gw = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(build_2d_sincos_pos_embed(embed_dim, gh, gw, cls_token=True), requires_grad=False)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, store_last_attn: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
          - features: (B, 1+N, D)
          - last_attn: (B, H, 1+N, 1+N) if store_last_attn else None
        """
        B = x.size(0)
        x = self.patch_embed(x)  # (B,N,D)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B,1+N,D)
        x = x + self.pos_embed.to(x.device)

        last_attn = None
        for i, blk in enumerate(self.blocks):
            store = store_last_attn and (i == len(self.blocks) - 1)
            x = blk(x, store_attn=store)
            if store:
                last_attn = blk.attn.last_attn  # (B,H,N,N)
        x = self.norm(x)
        return x, last_attn
