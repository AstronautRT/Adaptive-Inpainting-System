from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import torch

from src.datasets.priors import bbox_to_semantic_prior

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=str, required=True, help="COCO instances_*.json")
    ap.add_argument("--img_dir", type=str, required=True, help="train2017/val2017")
    ap.add_argument("--out", type=str, required=True, help="output .pt path")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--patch_size", type=int, default=16)
    args = ap.parse_args()

    with open(args.ann, "r", encoding="utf-8") as f:
        coco = json.load(f)

    grid_h = args.img_size // args.patch_size
    grid_w = args.img_size // args.patch_size

    id_to_bboxes: Dict[int, List[Tuple[float,float,float,float]]] = {}
    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        bbox = tuple(ann["bbox"])
        id_to_bboxes.setdefault(img_id, []).append(bbox)

    priors = {}
    for im in coco["images"]:
        img_id = im["id"]
        bboxes = id_to_bboxes.get(img_id, [])
        hsem = bbox_to_semantic_prior(bboxes, args.img_size, args.img_size, grid_h, grid_w)
        priors[img_id] = torch.tensor(hsem, dtype=torch.float32)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(priors, out_path)
    print(f"Saved {len(priors)} priors to {out_path}")

if __name__ == "__main__":
    main()
