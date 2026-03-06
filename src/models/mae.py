from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .vit import ViTEncoder, build_2d_sincos_pos_embed, Block

class SoftMaskedMAE(nn.Module):
    """
    Soft-mask MAE variant to support differentiable mask values m\in[0,1].
    - Encoder sees a convex combination: (1-m)*patch + m*mask_token
    - Decoder predicts all patches; loss is weighted on masked region.

    This design aligns with the idea in your Chapter-3 ASM:
    "soft mask participates in training (meta-gradient) while hard Top-K is used for inference".
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size

        self.encoder = ViTEncoder(img_size, patch_size, 3, embed_dim, depth, num_heads)
        gh, gw = self.encoder.patch_embed.grid_size
        self.num_patches = gh * gw
        self.embed_dim = embed_dim

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # decoder
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.decoder_pos_embed = nn.Parameter(build_2d_sincos_pos_embed(decoder_embed_dim, gh, gw, cls_token=True), requires_grad=False)
        self.decoder_blocks = nn.ModuleList([Block(decoder_embed_dim, decoder_num_heads) for _ in range(decoder_depth)])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        # predict pixel values per patch
        patch_dim = patch_size * patch_size * 3
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_dim, bias=True)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        imgs: (B,3,H,W) -> (B,N,patch_dim)
        """
        p = self.patch_size
        B, C, H, W = imgs.shape
        assert H == W == self.img_size
        assert H % p == 0
        gh = H // p
        x = imgs.reshape(B, C, gh, p, gh, p)
        x = x.permute(0, 2, 4, 3, 5, 1)  # (B,gh,gw,p,p,C)
        x = x.reshape(B, gh*gh, p*p*C)
        return x

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,N,patch_dim) -> (B,3,H,W)
        """
        p = self.patch_size
        B, N, D = x.shape
        gh = int((N) ** 0.5)
        assert gh * gh == N
        x = x.reshape(B, gh, gh, p, p, 3)
        x = x.permute(0, 5, 1, 3, 2, 4)
        imgs = x.reshape(B, 3, gh*p, gh*p)
        return imgs

    def forward(self, imgs: torch.Tensor, mask: torch.Tensor, return_attn: bool = False):
        """
        imgs: (B,3,H,W)
        mask: (B,N) in [0,1], 1=masked
        Returns:
          pred_patches: (B,N,patch_dim)
          loss_dict
          optional last_attn
        """
        B = imgs.size(0)
        assert mask.dim() == 2 and mask.size(1) == self.num_patches
        # patch embed
        x = self.encoder.patch_embed(imgs)  # (B,N,D)
        m = mask.unsqueeze(-1)  # (B,N,1)
        x = x * (1.0 - m) + self.mask_token * m

        # add cls & pos
        cls = self.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.encoder.pos_embed.to(x.device)

        # encoder blocks
        last_attn = None
        for i, blk in enumerate(self.encoder.blocks):
            store = return_attn and (i == len(self.encoder.blocks) - 1)
            x = blk(x, store_attn=store)
            if store:
                last_attn = blk.attn.last_attn
        x = self.encoder.norm(x)  # (B,1+N,D)

        # decoder
        x = self.decoder_embed(x)  # (B,1+N,decD)
        x = x + self.decoder_pos_embed.to(x.device)
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        pred = self.decoder_pred(x)  # (B,1+N,patch_dim)
        pred = pred[:, 1:, :]  # drop cls

        # losses
        target = self.patchify(imgs).detach()
        # MSE over masked region (weight by mask)
        mse = (pred - target) ** 2
        mse = mse.mean(dim=-1)  # (B,N)
        loss_rec = (mse * mask).sum() / (mask.sum() + 1e-6)

        # optional ratio penalty: encourage mean(mask) close to desired, handled outside.
        loss_dict = {"loss_rec": loss_rec}
        return pred, loss_dict, last_attn
