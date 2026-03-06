from __future__ import annotations
import argparse, os
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image

from .utils.config import load_yaml
from .utils.seed import seed_everything
from .utils.logger import SimpleLogger
from .utils.metrics import compute_psnr_np, compute_ssim_np, compute_lpips_torch, compute_fid_from_folders

from .datasets.coco_inpaint import CocoInpaint
from .models.mae import SoftMaskedMAE
from .models.inpaint_mae import InpaintMAE
from .models.adaptive_mask import MaskSelectionMLP, AdaptiveSampler

def to_img01(x_normed: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], device=x_normed.device).view(1,3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=x_normed.device).view(1,3,1,1)
    return (x_normed * std + mean).clamp(0,1)

def patch_mask_to_pixel_mask(m: torch.Tensor, img_size: int = 224, patch_size: int = 16) -> torch.Tensor:
    # m: (B,N) -> (B,1,H,W)
    B, N = m.shape
    gh = gw = img_size // patch_size
    mm = m.view(B, 1, gh, gw)
    mm = mm.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    return mm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed_everything(42)

    out_dir = Path(cfg["log"]["out_dir"]) / cfg["exp_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = SimpleLogger(out_dir / "logs")

    # data
    dcfg = cfg["data"]
    ds = CocoInpaint(
        img_dir=dcfg["img_dir"],
        ann=dcfg["ann"],
        split="val",
        img_size=int(dcfg["img_size"]),
        patch_size=16,
        augment=False,
        semantic_prior="coco_bbox",
        visual_prior="sobel",
        mask_cfg=dcfg.get("mask", {}),
    )
    dl = DataLoader(ds, batch_size=int(dcfg["batch_size"]), shuffle=False, num_workers=int(dcfg["num_workers"]), pin_memory=True)

    # model
    ckpt = torch.load(cfg["model"]["ckpt"], map_location="cpu")
    base = SoftMaskedMAE(img_size=int(dcfg["img_size"]), patch_size=16, embed_dim=768)
    msm = MaskSelectionMLP(in_dim=768, hidden_dim=512)
    asm = AdaptiveSampler(tau=0.3)

    # try fusion model
    model = InpaintMAE(base, grid_size=int(dcfg["img_size"])//16, fusion_heads=8)
    model.load_state_dict(ckpt["model"], strict=False)
    if "msm" in ckpt:
        msm.load_state_dict(ckpt["msm"], strict=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device); msm.to(device); asm.to(device)
    model.eval(); msm.eval()

    # output folders for FID
    real_dir = out_dir / "fid_real"
    fake_dir = out_dir / "fid_fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    mask_type = dcfg.get("mask", {}).get("type", "free_form")
    rho_min, rho_max = 0.40, 0.85

    psnr_list, ssim_list, lpips_list = [], [], []
    img_count = 0
    for batch in dl:
        x, pixel_mask, patch_mask, hsem, hatt = batch
        x = x.to(device)
        patch_mask = patch_mask.to(device)
        hsem = hsem.to(device); hatt = hatt.to(device)

        with torch.no_grad():
            patch_tokens = base.encoder.patch_embed(x)
            v_img = patch_tokens.mean(dim=1)
            alpha, beta, rho = msm(v_img, rho_min=rho_min, rho_max=rho_max)
            S, m_soft, m_hard = asm(hsem, hatt, alpha, beta, rho, gumbel_tau=0.1, hard_topk=True)

            if mask_type == "adaptive":
                m = m_hard
            else:
                m = patch_mask

            pred_patches, _ = model(x, m=m, s=S, hsem=hsem, hatt=hatt, alpha=alpha, beta=beta)
            x_hat = base.unpatchify(pred_patches)

            x01 = to_img01(x)
            xh01 = to_img01(x_hat)

            # pixel mask for metric: use given pixel_mask if free_form, else upsample patch mask
            if mask_type == "adaptive":
                pm = patch_mask_to_pixel_mask(m, img_size=int(dcfg["img_size"]), patch_size=16)  # (B,1,H,W)
            else:
                pm = pixel_mask.to(device).unsqueeze(1)  # (B,1,H,W)

            # compute metrics on masked region only
            for i in range(x.size(0)):
                gt = x01[i].permute(1,2,0).cpu().numpy()
                pr = xh01[i].permute(1,2,0).cpu().numpy()
                mm = pm[i].permute(1,2,0).cpu().numpy()  # (H,W,1)

                gt_m = gt * mm + gt * (1-mm)  # keep full for SSIM stability
                pr_m = pr * mm + gt * (1-mm)  # only masked region replaced

                psnr_list.append(compute_psnr_np(pr_m, gt_m))
                ssim_list.append(compute_ssim_np(pr_m, gt_m))

                # save for FID
                Image.fromarray((gt*255).astype(np.uint8)).save(real_dir / f"{img_count:06d}.png")
                Image.fromarray((pr*255).astype(np.uint8)).save(fake_dir / f"{img_count:06d}.png")

                img_count += 1

            if cfg["metrics"].get("lpips", True):
                try:
                    lp = compute_lpips_torch(xh01, x01)
                    lpips_list.append(lp)
                except Exception:
                    pass

    res = {
        "PSNR": float(np.mean(psnr_list)) if psnr_list else None,
        "SSIM": float(np.mean(ssim_list)) if ssim_list else None,
        "LPIPS": float(np.mean(lpips_list)) if lpips_list else None,
    }

    if cfg["metrics"].get("fid", True):
        try:
            res["FID"] = compute_fid_from_folders(str(real_dir), str(fake_dir))
        except Exception:
            res["FID"] = None

    logger.info(f"Results: {res}")
    (out_dir / "results.json").write_text(__import__("json").dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
