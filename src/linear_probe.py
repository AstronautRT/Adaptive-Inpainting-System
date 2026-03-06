from __future__ import annotations
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils.config import load_yaml
from .utils.seed import seed_everything
from .utils.logger import SimpleLogger

from .datasets.imagenet_folder import ImageNetFolder
from .models.mae import SoftMaskedMAE

class LinearHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)
    def forward(self, x):
        return self.fc(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))

    out_dir = Path(cfg["log"]["out_dir"]) / cfg["exp_name"]
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    logger = SimpleLogger(out_dir / "logs")

    ds_tr = ImageNetFolder(cfg["data"]["root"], split="train", img_size=int(cfg["data"]["img_size"]), augment=True)
    ds_va = ImageNetFolder(cfg["data"]["root"], split="val", img_size=int(cfg["data"]["img_size"]), augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=int(cfg["data"]["batch_size"]), shuffle=True, num_workers=int(cfg["data"]["num_workers"]), pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=int(cfg["data"]["batch_size"]), shuffle=False, num_workers=int(cfg["data"]["num_workers"]), pin_memory=True)

    # backbone
    ckpt_path = Path(cfg["model"]["backbone_ckpt"])
    ckpt = torch.load(ckpt_path, map_location="cpu")

    backbone = SoftMaskedMAE(embed_dim=int(cfg["model"]["embed_dim"]))  # other args use default
    backbone.load_state_dict(ckpt["model"], strict=False)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    head = LinearHead(int(cfg["model"]["embed_dim"]), int(cfg["model"]["num_classes"]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone.to(device); head.to(device)

    opt = torch.optim.SGD(head.parameters(), lr=float(cfg["optim"]["lr"]), momentum=float(cfg["optim"]["momentum"]), weight_decay=float(cfg["optim"]["weight_decay"]))
    ce = nn.CrossEntropyLoss()

    def extract_feat(x):
        # use encoder CLS token after passing all-visible (mask=0)
        B = x.size(0)
        N = backbone.num_patches
        mask0 = torch.zeros((B, N), device=x.device)
        with torch.no_grad():
            # forward returns pred; we want encoder features, so call encoder directly
            feats, _ = backbone.encoder(x, store_last_attn=False)
            cls = feats[:, 0, :]  # (B,D)
        return cls

    best = 0.0
    step = 0
    for ep in range(1, int(cfg["optim"]["epochs"]) + 1):
        head.train()
        for x, y in dl_tr:
            x = x.to(device); y = y.to(device)
            feat = extract_feat(x)
            logits = head(feat)
            loss = ce(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if step % 50 == 0:
                pred = logits.argmax(dim=1)
                acc = (pred == y).float().mean().item()
                logger.log(step, {"epoch": ep, "loss": float(loss.item()), "acc": float(acc)})
            step += 1

        # val
        head.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x = x.to(device); y = y.to(device)
                feat = extract_feat(x)
                logits = head(feat)
                pred = logits.argmax(dim=1)
                correct += int((pred == y).sum().item())
                total += int(y.numel())
        acc = correct / max(total, 1)
        logger.info(f"Epoch {ep}: val acc={acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"head": head.state_dict(), "epoch": ep, "acc": best}, out_dir / "checkpoints" / "best.pt")

    logger.info(f"Done. Best acc={best:.4f}")

if __name__ == "__main__":
    main()
