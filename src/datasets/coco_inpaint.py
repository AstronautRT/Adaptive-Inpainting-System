from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from PIL import Image
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover
    torch = None
    Dataset = object

from .transforms import Compose, Resize, CenterCrop, RandomHorizontalFlip, ColorJitter, ToTensorAndNormalize
from .masks import generate_free_form_mask, pixel_mask_to_patch_mask
from .priors import bbox_to_semantic_prior, sobel_visual_prior

class CocoInpaint(Dataset):
    """
    COCO 图像补全数据集：
    - 返回：x (tensor), pixel_mask (tensor HxW), patch_mask (tensor N), H_sem (tensor N), H_att (tensor N)
    """
    def __init__(
        self,
        img_dir: str,
        ann: str,
        split: str = "train",
        img_size: int = 224,
        patch_size: int = 16,
        augment: bool = True,
        semantic_prior: str = "coco_bbox",  # [none, coco_bbox, precomputed]
        precomputed_path: str = "",
        visual_prior: str = "sobel",        # [sobel]
        mask_cfg: Optional[Dict[str, Any]] = None
    ):
        self.img_dir = Path(img_dir)
        self.ann_path = Path(ann)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_h = img_size // patch_size
        self.grid_w = img_size // patch_size
        self.semantic_prior = semantic_prior
        self.visual_prior = visual_prior
        self.mask_cfg = mask_cfg or {"type":"free_form", "max_strokes":10, "max_vertices":12, "max_width":40}

        with self.ann_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)
        # image id -> file_name
        self.images: List[Dict[str, Any]] = coco["images"]
        self.id_to_file = {im["id"]: im["file_name"] for im in self.images}
        # image id -> list of bboxes
        self.id_to_bboxes: Dict[int, List[Tuple[float,float,float,float]]] = {}
        for ann in coco.get("annotations", []):
            img_id = ann["image_id"]
            bbox = tuple(ann["bbox"])  # xywh
            self.id_to_bboxes.setdefault(img_id, []).append(bbox)

        if augment and split == "train":
            self.tf = Compose((Resize(img_size), RandomHorizontalFlip(0.5), ColorJitter(), ToTensorAndNormalize()))
        else:
            self.tf = Compose((Resize(img_size), CenterCrop(img_size), ToTensorAndNormalize()))

        # precomputed semantic prior (optional): dict[image_id] -> (N,) float32
        self.precomputed = None
        if semantic_prior == "precomputed" and precomputed_path:
            import torch
            self.precomputed = torch.load(precomputed_path, map_location="cpu")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        im = self.images[idx]
        img_id = im["id"]
        path = self.img_dir / self.id_to_file[img_id]
        img = Image.open(path).convert("RGB")
        # Keep a numpy copy (for priors) BEFORE normalization
        img_resized = img.resize((self.img_size, self.img_size), resample=Image.BICUBIC)
        img_np = np.array(img_resized)  # uint8 (H,W,3)

        x = self.tf(img)

        # pixel mask
        if self.mask_cfg.get("type", "free_form") == "free_form":
            pm = generate_free_form_mask(self.img_size, self.img_size,
                                        max_strokes=int(self.mask_cfg.get("max_strokes", 10)),
                                        max_vertices=int(self.mask_cfg.get("max_vertices", 12)),
                                        max_width=int(self.mask_cfg.get("max_width", 40)))
        else:
            pm = generate_free_form_mask(self.img_size, self.img_size)  # fallback
        patch_mask = pixel_mask_to_patch_mask(pm, patch_size=self.patch_size, threshold=0.5)

        # semantic prior
        if self.semantic_prior == "none":
            hsem = np.zeros((self.grid_h*self.grid_w,), np.float32)
        elif self.semantic_prior == "precomputed" and self.precomputed is not None:
            hsem = np.array(self.precomputed[img_id], dtype=np.float32).reshape(-1)
        else:
            bboxes = self.id_to_bboxes.get(img_id, [])
            hsem = bbox_to_semantic_prior(bboxes, self.img_size, self.img_size, self.grid_h, self.grid_w)

        # visual prior
        if self.visual_prior == "sobel":
            hatt = sobel_visual_prior(img_np, self.grid_h, self.grid_w)
        else:
            hatt = sobel_visual_prior(img_np, self.grid_h, self.grid_w)

        # to torch
        import torch
        pixel_mask = torch.from_numpy(pm.astype("float32"))  # (H,W) 0/1
        patch_mask = torch.from_numpy(patch_mask.astype("float32")) # (N,)
        hsem = torch.from_numpy(hsem.astype("float32"))
        hatt = torch.from_numpy(hatt.astype("float32"))

        return x, pixel_mask, patch_mask, hsem, hatt
