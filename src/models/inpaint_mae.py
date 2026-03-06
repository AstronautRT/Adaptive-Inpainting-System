from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import lpips  # [新增] 语义感知损失库

from .mae import SoftMaskedMAE
from .semantic_fusion import SemanticFusion


class InpaintMAE(nn.Module):
    """
    第四章遮挡补全网络：在 MAE 编码器与解码器之间插入 SemanticFusion。
    包含多尺度结构损失 (L_ms) 与语义一致性感知损失 (LPIPS)。
    """

    def __init__(self, base: SoftMaskedMAE, grid_size: int = 14, fusion_heads: int = 8):
        super().__init__()
        self.base = base
        self.grid_size = grid_size
        self.fusion = SemanticFusion(embed_dim=base.embed_dim, num_heads=fusion_heads, grid_size=grid_size)

        # [新增] 对应论文 4.3.3.2 语义感知损失
        self.lpips_loss = lpips.LPIPS(net='vgg').eval()
        for param in self.lpips_loss.parameters():
            param.requires_grad = False

    def unpatchify(self, x):
        """将 Patch 序列还原为图像 (B, N, D) -> (B, 3, H, W)"""
        p = self.base.patch_embed.patch_size[0]
        h = w = self.grid_size
        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 3, h * p, h * p))
        return imgs

    def forward(self, imgs, m, s, hsem, hatt, alpha, beta):
        B = imgs.size(0)

        # --- 1. Encode ---
        x = self.base.encoder.patch_embed(imgs)  # (B,N,D)
        m_expand = m.unsqueeze(-1)
        x = x * (1.0 - m_expand) + self.base.mask_token * m_expand

        cls = self.base.encoder.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.base.encoder.pos_embed.to(x.device)

        for blk in self.base.encoder.blocks:
            x = blk(x)
        x = self.base.encoder.norm(x)  # (B,1+N,D)

        cls_tok, patches = x[:, :1, :], x[:, 1:, :]  # (B,1,D), (B,N,D)

        # --- 2. 语义融合 (Semantic Fusion) ---
        patches = self.fusion(patches, m, s, hsem, hatt, alpha, beta)
        x = torch.cat([cls_tok, patches], dim=1)

        # --- 3. Decode ---
        x = self.base.decoder_embed(x)
        x = x + self.base.decoder_pos_embed.to(x.device)
        for blk in self.base.decoder_blocks:
            x = blk(x)
        x = self.base.decoder_norm(x)
        pred = self.base.decoder_pred(x)[:, 1:, :]  # (B,N,patch_dim)

        # --- 4. 损失函数计算 (对应论文 4.3.3) ---
        target = self.base.patchify(imgs).detach()

        # (1) 掩码像素区域重建损失 L_rec (对应论文 4.3.3.1)
        mse = (pred - target) ** 2
        mse = mse.mean(dim=-1)
        loss_rec = (mse * m).sum() / (m.sum() + 1e-6)

        # (2) 多尺度结构损失 L_ms (对应论文 4.3.3.1)
        pred_img = self.unpatchify(pred)
        target_img = self.unpatchify(target)
        mask_img = self.unpatchify(m_expand.repeat(1, 1, pred.shape[-1]))[:, 0:1, :, :]  # (B, 1, H, W)

        loss_ms = 0.0
        scales = [1.0, 0.5, 0.25]
        for scale in scales:
            if scale == 1.0:
                p_s, t_s, m_s = pred_img, target_img, mask_img
            else:
                p_s = F.interpolate(pred_img, scale_factor=scale, mode='bilinear', align_corners=False)
                t_s = F.interpolate(target_img, scale_factor=scale, mode='bilinear', align_corners=False)
                m_s = F.interpolate(mask_img, scale_factor=scale, mode='nearest')
            loss_ms += (torch.abs(p_s - t_s) * m_s).sum() / (m_s.sum() + 1e-6)

        # (3) 语义感知损失 L_per / LPIPS (对应论文 4.3.3.2)
        # 组合图像 I_comp = (1-M)*I_gt + M*I_pred
        I_comp = (1 - mask_img) * target_img + mask_img * pred_img
        # LPIPS 需要将像素归一化到 [-1, 1]
        I_comp_norm = I_comp * 2.0 - 1.0
        target_norm = target_img * 2.0 - 1.0
        loss_sem = self.lpips_loss(I_comp_norm, target_norm).mean()

        losses = {
            "loss_rec": loss_rec,
            "loss_ms": loss_ms,
            "loss_sem": loss_sem
        }

        return pred, losses