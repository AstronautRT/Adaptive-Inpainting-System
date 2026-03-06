from __future__ import annotations
import argparse, os
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .utils.config import load_yaml
from .utils.seed import seed_everything
from .utils.logger import SimpleLogger

from .datasets.imagenet_folder import ImageNetFolder
from .models.mae import SoftMaskedMAE
from .models.adaptive_mask import MaskSelectionMLP, AdaptiveSampler, ratio_penalty

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    seed_everything(int(cfg.get("seed", 42)))

    out_dir = Path(cfg["log"]["out_dir"]) / cfg["exp_name"]
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    logger = SimpleLogger(out_dir / "logs")
    logger.info(f"Output: {out_dir}")

    # data
    root = cfg["data"]["root"]
    ds = ImageNetFolder(root=root, split="train", img_size=int(cfg["data"]["img_size"]), augment=True)
    dl = DataLoader(ds, batch_size=int(cfg["data"]["batch_size"]), shuffle=True, num_workers=int(cfg["data"]["num_workers"]), pin_memory=True, drop_last=True)

    # model
    mcfg = cfg["model"]
    model = SoftMaskedMAE(
        img_size=int(cfg["data"]["img_size"]),
        patch_size=int(mcfg["patch_size"]),
        embed_dim=int(mcfg["embed_dim"]),
        depth=int(mcfg["depth"]),
        num_heads=int(mcfg["num_heads"]),
        decoder_embed_dim=int(mcfg["decoder_embed_dim"]),
        decoder_depth=int(mcfg["decoder_depth"]),
        decoder_num_heads=int(mcfg["decoder_num_heads"]),
    )

    msm = MaskSelectionMLP(in_dim=int(mcfg["embed_dim"]), hidden_dim=512)
    asm = AdaptiveSampler(tau=float(cfg["masking"]["tau"]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device); msm.to(device); asm.to(device)

    # [新增] 视觉先验：加载冻结的 ViT 模型提取注意力 (对应论文 3.3.2.2 视觉先验提取)
    logger.info("Loading frozen DINO-ViT for visual prior (H_att)...")
    frozen_vit = torch.hub.load('facebookresearch/dino:main', 'dino_vits16').to(device)
    frozen_vit.eval()
    for param in frozen_vit.parameters():
        param.requires_grad = False

    params = list(model.parameters()) + list(msm.parameters())
    opt = torch.optim.AdamW(params, lr=float(cfg["optim"]["lr"]), weight_decay=float(cfg["optim"]["weight_decay"]), betas=tuple(cfg["optim"]["betas"]))
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    epochs = int(cfg["optim"]["epochs"])
    rho_min = float(cfg["masking"]["rho_min"]); rho_max = float(cfg["masking"]["rho_max"])
    gumbel_tau = float(cfg["masking"]["gumbel_tau"])
    gumbel_tau_min = float(cfg["masking"]["gumbel_tau_min"])
    gumbel_tau_decay = float(cfg["masking"]["gumbel_tau_decay"])
    lambda_ratio = 0.1

    step = 0
    for ep in range(1, epochs + 1):
        model.train(); msm.train()
        # 注意：这里假设 Dataset 返回 (图像张量, 离线语义先验张量)
        for x, hsem_batch in dl:
            x = x.to(device, non_blocking=True)

            # [修改] 正确加载离线语义先验 H_sem (对应论文 3.3.2.1)
            # 如果 Dataset 暂时不支持返回 hsem_batch，兼容退化为 0
            if isinstance(hsem_batch, torch.Tensor) and hsem_batch.dim() == 2:
                hsem = hsem_batch.to(device, non_blocking=True)
            else:
                B, N = x.shape[0], (x.shape[2]//mcfg["patch_size"])**2
                hsem = torch.zeros((B, N), device=device)

            # global feature v_img from patch embeddings (no mask)
            with torch.no_grad():
                patch_tokens = model.encoder.patch_embed(x)  # (B,N,D)
                v_img = patch_tokens.mean(dim=1)             # (B,D)

            alpha, beta, rho = msm(v_img, rho_min=rho_min, rho_max=rho_max)  # (B,1)

            # [修改] 动态计算视觉先验 H_att (替换原有 Sobel，使用预训练的 ViT 注意力)
            with torch.no_grad():
                # 获取注意力图 (B, num_heads, 1+N, 1+N)
                attns = frozen_vit.get_last_selfattention(x)
                # 提取 [CLS] 对 Patch 的注意力均值
                cls_attn = attns[:, :, 0, 1:].mean(dim=1)     # (B, N)
                # Min-Max 归一化到 [0, 1]
                hatt_min = cls_attn.min(dim=1, keepdim=True)[0]
                hatt_max = cls_attn.max(dim=1, keepdim=True)[0]
                hatt = (cls_attn - hatt_min) / (hatt_max - hatt_min + 1e-6)

            S, m_soft, m_hard = asm(hsem, hatt, alpha, beta, rho, gumbel_tau=gumbel_tau, hard_topk=False)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                pred, losses, _ = model(x, mask=m_soft)
                loss_rec = losses["loss_rec"]
                loss_ratio = ratio_penalty(m_soft, rho)
                loss = loss_rec + lambda_ratio * loss_ratio

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if float(cfg["optim"].get("grad_clip", 0)) > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, float(cfg["optim"]["grad_clip"]))
            scaler.step(opt)
            scaler.update()

            if step % 50 == 0:
                logger.log(step, {"epoch": ep, "loss": float(loss.item()), "loss_rec": float(loss_rec.item()), "loss_ratio": float(loss_ratio.item()), "gumbel_tau": gumbel_tau})
            step += 1

            # anneal
            gumbel_tau = max(gumbel_tau_min, gumbel_tau * gumbel_tau_decay)

        # checkpoint
        if ep % int(cfg["log"]["save_every"]) == 0 or ep == epochs:
            ckpt = {
                "epoch": ep,
                "model": model.state_dict(),
                "msm": msm.state_dict(),
                "opt": opt.state_dict(),
            }
            torch.save(ckpt, out_dir / "checkpoints" / f"epoch_{ep:04d}.pt")
            torch.save(ckpt, out_dir / "checkpoints" / "last.pt")

    logger.info("Done.")

if __name__ == "__main__":
    main()