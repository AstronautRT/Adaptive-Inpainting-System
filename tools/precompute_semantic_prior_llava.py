from __future__ import annotations
"""
占位脚本：用 LLaVA/任意 VLM 为每张图片生成 bbox + 置信度，然后映射到 patch 网格得到 H_sem。

由于不同 LLaVA 分支的推理接口不同，这里只给出清晰的 I/O 约定：
- 输入：图片目录
- 输出：dict[path_or_id] -> {"bboxes_xywh": [[x,y,w,h],...], "scores": [s1,...]}

你只需要把 `infer_llava_bboxes` 函数替换为你的实际推理代码即可。
"""

import argparse, os, json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import torch

from src.datasets.priors import bbox_to_semantic_prior

def infer_llava_bboxes(img_path: str) -> Dict[str, Any]:
    # TODO: replace by your real LLaVA inference
    return {"bboxes_xywh": [], "scores": []}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--patch_size", type=int, default=16)
    args = ap.parse_args()

    grid_h = args.img_size // args.patch_size
    grid_w = args.img_size // args.patch_size

    priors = {}
    img_dir = Path(args.img_dir)
    imgs = [p for p in img_dir.glob("**/*") if p.suffix.lower() in [".jpg",".jpeg",".png",".webp"]]
    for p in imgs:
        res = infer_llava_bboxes(str(p))
        bboxes = [tuple(bb) for bb in res.get("bboxes_xywh", [])]
        scores = res.get("scores", None)
        hsem = bbox_to_semantic_prior(bboxes, args.img_size, args.img_size, grid_h, grid_w, weights=scores)
        priors[str(p)] = torch.tensor(hsem, dtype=torch.float32)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(priors, out_path)
    print(f"Saved {len(priors)} priors to {out_path}")

if __name__ == "__main__":
    main()
