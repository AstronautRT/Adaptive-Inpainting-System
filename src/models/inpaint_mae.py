from __future__ import annotations
import torch
import torch.nn as nn
from typing import Optional, Tuple

from .mae import SoftMaskedMAE
from .semantic_fusion import SemanticFusion

class InpaintMAE(nn.Module):
    """
    第四章遮挡补全网络：在 MAE 编码器与解码器之间插入 SemanticFusion。
    """
    def __init__(self, base: SoftMaskedMAE, grid_size: int = 14, fusion_heads: int = 8):
        super().__init__()
        self.base = base
        self.grid_size = grid_size
        self.fusion = SemanticFusion(embed_dim=base.embed_dim, num_heads=fusion_heads, grid_size=grid_size)

    def forward(self, imgs, m, s, hsem, hatt, alpha, beta):
        # Encode (reuse base encoder forward but stop before decoder)
        B = imgs.size(0)
        x = self.base.encoder.patch_embed(imgs)  # (B,N,D)
        m_expand = m.unsqueeze(-1)
        x = x * (1.0 - m_expand) + self.base.mask_token * m_expand

        cls = self.base.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.base.encoder.pos_embed.to(x.device)

        for blk in self.base.encoder.blocks:
            x = blk(x)
        x = self.base.encoder.norm(x)  # (B,1+N,D)

        # split cls and patches
        cls_tok, patches = x[:, :1, :], x[:, 1:, :]  # (B,1,D), (B,N,D)

        # fuse patches
        patches = self.fusion(patches, m, s, hsem, hatt, alpha, beta)

        x = torch.cat([cls_tok, patches], dim=1)

        # decode (reuse base decoder)
        x = self.base.decoder_embed(x)
        x = x + self.base.decoder_pos_embed.to(x.device)
        for blk in self.base.decoder_blocks:
            x = blk(x)
        x = self.base.decoder_norm(x)
        pred = self.base.decoder_pred(x)[:, 1:, :]  # (B,N,patch_dim)

        # base rec loss (weighted by m)
        target = self.base.patchify(imgs).detach()
        mse = (pred - target) ** 2
        mse = mse.mean(dim=-1)
        loss_rec = (mse * m).sum() / (m.sum() + 1e-6)
        return pred, {"loss_rec": loss_rec}
