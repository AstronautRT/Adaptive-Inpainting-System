from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .utils.config import load_yaml
from .utils.seed import seed_everything
from .utils.logger import SimpleLogger

from .datasets.coco_inpaint import CocoInpaint
from .models.mae import SoftMaskedMAE
from .models.inpaint_mae import InpaintMAE
from .models.adaptive_mask import MaskSelectionMLP, AdaptiveSampler, ratio_penalty

def multi_scale_l1(x, y, scales=(1.0, 0.5, 0.25)):
    loss = 0.0
    for s in scales:
        if s != 1.0:
            xs = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
            ys = F.interpolate(y, scale_factor=s, mode="bilinear", align_corners=False)
        else:
            xs, ys = x, y
        loss = loss + (xs - ys).abs().mean()
    return loss / len(scales)

class OptionalCLIP:
    def __init__(self, device):
        self.device = device
        try:
            import open_clip
            self.model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
            self.model = self.model.to(device)
            self.model.eval()
            self.ok = True
        except Exception:
            self.ok = False

    @torch.no_grad()
    def image_feat(self, img_normed: torch.Tensor) -> torch.Tensor:
        # img_normed: (B,3,H,W) normalized by ImageNet mean/std (same as our inputs)
        if not self.ok:
            raise RuntimeError("open_clip_torch not available.")
        # open_clip expects 0..1 with its own normalization; we reuse current normalized space by unnormalizing.
        mean = torch.tensor([0.485, 0.456, 0.406], device=img_normed.device).view(1,3,1,1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=img_normed.device).view(1,3,1,1)
        img01 = (img_normed * std + mean).clamp(0,1)
        feat = self.model.encode_image(img01)
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-6)
        return feat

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
    dcfg = cfg["data"]
    ds = CocoInpaint(
        img_dir=dcfg["img_dir"],
        ann=dcfg["ann"],
        split="train",
        img_size=int(dcfg["img_size"]),
        patch_size=16,
        augment=True,
        semantic_prior=cfg["priors"]["semantic_prior"],
        precomputed_path=cfg["priors"].get("precomputed_path",""),
        visual_prior=cfg["priors"]["visual_prior"],
        mask_cfg=dcfg.get("mask", {}),
    )
    dl = DataLoader(ds, batch_size=int(dcfg["batch_size"]), shuffle=True, num_workers=int(dcfg["num_workers"]), pin_memory=True, drop_last=True)

    # base model
    mcfg = cfg["model"]
    base = SoftMaskedMAE(img_size=int(dcfg["img_size"]), patch_size=16, embed_dim=int(mcfg.get("embed_dim", 768)))
    msm = MaskSelectionMLP(in_dim=int(mcfg.get("embed_dim", 768)), hidden_dim=512)
    asm = AdaptiveSampler(tau=0.3)

    # load init (optional)
    init_path = mcfg.get("backbone_init", "")
    if init_path:
        ckpt = torch.load(init_path, map_location="cpu")
        base.load_state_dict(ckpt["model"], strict=False)
        if "msm" in ckpt:
            msm.load_state_dict(ckpt["msm"], strict=False)

    use_fusion = bool(mcfg.get("use_semantic_fusion", True))
    if use_fusion:
        model = InpaintMAE(base, grid_size=int(dcfg["img_size"])//16, fusion_heads=8)
    else:
        model = base

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device); msm.to(device); asm.to(device)

    # losses
    lambda_rec = float(cfg["loss"]["lambda_rec"])
    lambda_ms = float(cfg["loss"]["lambda_ms"])
    lambda_per = float(cfg["loss"]["lambda_per"])
    lambda_sem = float(cfg["loss"]["lambda_sem"])

    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device)
        lpips_fn.eval()
        use_lpips = True
    except Exception:
        use_lpips = False
        lpips_fn = None

    clip = OptionalCLIP(device)

    # optim
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["optim"]["lr"]), weight_decay=float(cfg["optim"]["weight_decay"]), betas=tuple(cfg["optim"]["betas"]))
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    epochs = int(cfg["optim"]["epochs"])
    mask_type = dcfg.get("mask", {}).get("type", "free_form")
    rho_min, rho_max = 0.40, 0.85
    gumbel_tau = 1.0

    step = 0
    for ep in range(1, epochs + 1):
        model.train(); msm.train()
        for x, pixel_mask, patch_mask, hsem, hatt in dl:
            x = x.to(device)
            patch_mask = patch_mask.to(device)
            hsem = hsem.to(device); hatt = hatt.to(device)

            # global feature for MSM
            with torch.no_grad():
                patch_tokens = base.encoder.patch_embed(x)
                v_img = patch_tokens.mean(dim=1)

            alpha, beta, rho = msm(v_img, rho_min=rho_min, rho_max=rho_max)
            S, m_soft, m_hard = asm(hsem, hatt, alpha, beta, rho, gumbel_tau=gumbel_tau, hard_topk=True)

            if mask_type == "adaptive":
                m = m_soft  # differentiable training
            else:
                # use dataset mask (free-form), but also compute a score map S for fusion
                m = patch_mask

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                if use_fusion:
                    pred_patches, loss_dict = model(x, m=m, s=S, hsem=hsem, hatt=hatt, alpha=alpha, beta=beta)
                    loss_rec_patch = loss_dict["loss_rec"]
                else:
                    pred_patches, loss_dict, _ = base(x, mask=m)
                    loss_rec_patch = loss_dict["loss_rec"]

                # reconstruct images in normalized space
                x_hat = base.unpatchify(pred_patches)

                # losses
                loss = lambda_rec * loss_rec_patch

                # multi-scale L1 (normalized space)
                loss_ms = multi_scale_l1(x_hat, x)
                loss = loss + lambda_ms * loss_ms

                # perceptual (LPIPS) on unnormalized [0,1]
                loss_per = torch.tensor(0.0, device=device)
                if use_lpips and lambda_per > 0:
                    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
                    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
                    x01 = (x * std + mean).clamp(0,1)
                    xh01 = (x_hat * std + mean).clamp(0,1)
                    loss_per = lpips_fn(xh01*2-1, x01*2-1).mean()
                    loss = loss + lambda_per * loss_per

                # semantic (CLIP) cosine
                loss_sem = torch.tensor(0.0, device=device)
                if clip.ok and lambda_sem > 0:
                    f1 = clip.image_feat(x_hat)
                    f2 = clip.image_feat(x)
                    loss_sem = 1.0 - (f1 * f2).sum(dim=-1).mean()
                    loss = loss + lambda_sem * loss_sem

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            if step % 50 == 0:
                logger.log(step, {
                    "epoch": ep,
                    "loss": float(loss.item()),
                    "loss_rec": float(loss_rec_patch.item()),
                    "loss_ms": float(loss_ms.item()),
                    "loss_per": float(loss_per.item()),
                    "loss_sem": float(loss_sem.item()),
                    "mask_type": mask_type,
                })
            step += 1

        # save
        if ep % int(cfg["log"]["save_every"]) == 0 or ep == epochs:
            ckpt = {"epoch": ep, "model": model.state_dict(), "msm": msm.state_dict(), "opt": opt.state_dict()}
            torch.save(ckpt, out_dir / "checkpoints" / f"epoch_{ep:04d}.pt")
            torch.save(ckpt, out_dir / "checkpoints" / "last.pt")

    logger.info("Done.")

if __name__ == "__main__":
    main()
