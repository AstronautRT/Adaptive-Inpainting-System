from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", type=str, required=True)
    ap.add_argument("--hsem_pt", type=str, default="")
    ap.add_argument("--key", type=str, default="")
    ap.add_argument("--grid", type=int, default=14)
    ap.add_argument("--out", type=str, default="vis.png")
    args = ap.parse_args()

    img = Image.open(args.img).convert("RGB").resize((args.grid*16, args.grid*16))
    img_np = np.array(img)

    hsem = None
    if args.hsem_pt:
        d = torch.load(args.hsem_pt, map_location="cpu")
        key = args.key if args.key else list(d.keys())[0]
        hsem = d[key].numpy().reshape(args.grid, args.grid)

    fig, ax = plt.subplots(1,2, figsize=(10,4), dpi=160)
    ax[0].imshow(img_np); ax[0].set_title("Image"); ax[0].axis("off")
    if hsem is not None:
        ax[1].imshow(hsem, cmap="viridis"); ax[1].set_title("H_sem"); ax[1].axis("off")
    else:
        ax[1].text(0.5,0.5,"No prior loaded",ha="center",va="center"); ax[1].axis("off")
    fig.tight_layout()
    fig.savefig(args.out)
    print("Saved:", args.out)

if __name__ == "__main__":
    main()
