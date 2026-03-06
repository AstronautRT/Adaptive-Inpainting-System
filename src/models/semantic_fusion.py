from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .vit import build_2d_sincos_pos_embed

class SemanticFusion(nn.Module):
    """
    对应论文第四章语义融合模块：
      1) 空间先验嵌入 E_mask = LN(Wp([M,S]) + Pos2D)
      2) 跨模态注意力: Q=F_vis, K/V=E_mask
      3) 动态门控: G = sigmoid(MLP([F_vis || alpha*Hsem || beta*Hatt]))
         Z = (1-G)⊙F_vis + G⊙FFN(F'_vis)

    注意：为保证维度一致，这里按 token 级别实现（逐 patch）。
    """
    def __init__(self, embed_dim: int = 768, num_heads: int = 8, bottleneck_ratio: int = 4, grid_size: int = 14):
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        # embed mask+score -> D
        self.proj = nn.Linear(2, embed_dim)
        self.ln_mask = nn.LayerNorm(embed_dim)
        self.pos_embed = nn.Parameter(build_2d_sincos_pos_embed(embed_dim, grid_size, grid_size, cls_token=False), requires_grad=False)

        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

        hidden = embed_dim // bottleneck_ratio
        self.gate = nn.Sequential(
            nn.Linear(embed_dim + 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, embed_dim),
            nn.Sigmoid(),
        )

    def forward(
        self,
        f_vis: torch.Tensor,   # (B,N,D)
        m: torch.Tensor,       # (B,N) mask (0/1 or soft)
        s: torch.Tensor,       # (B,N) score (0..1)
        hsem: torch.Tensor,    # (B,N)
        hatt: torch.Tensor,    # (B,N)
        alpha: torch.Tensor,   # (B,1)
        beta: torch.Tensor,    # (B,1)
    ) -> torch.Tensor:
        B, N, D = f_vis.shape
        assert N == self.grid_size * self.grid_size, "grid_size mismatch"
        # E_mask: (B,N,2)->(B,N,D)
        ms = torch.stack([m, s], dim=-1)  # (B,N,2)
        e = self.proj(ms)
        e = e + self.pos_embed.to(e.device)  # positional for patches
        e = self.ln_mask(e)

        # cross-attn
        f_mod, _ = self.cross_attn(query=f_vis, key=e, value=e, need_weights=False)
        f_mod = self.ffn(f_mod)

        # gating per token
        # concatenate scalar priors
        pri = torch.stack([(alpha * hsem).squeeze(-1) if alpha.dim()==2 else alpha*hsem,
                           (beta * hatt).squeeze(-1) if beta.dim()==2 else beta*hatt], dim=-1)  # (B,N,2)
        gate_in = torch.cat([f_vis, pri], dim=-1)  # (B,N,D+2)
        g = self.gate(gate_in)  # (B,N,D)

        z = (1 - g) * f_vis + g * f_mod
        return z
