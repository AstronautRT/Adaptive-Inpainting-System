from __future__ import annotations
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover
    torch = None
    Dataset = object

from .transforms import Compose, Resize, CenterCrop, RandomHorizontalFlip, ColorJitter, ToTensorAndNormalize

class ImageNetFolder(Dataset):
    """
    简化版 ImageFolder：目录结构为 root/{train,val}/class_name/*.jpg
    """
    def __init__(self, root: str, split: str = "train", img_size: int = 224, augment: bool = True):
        self.root = Path(root)
        self.split = split
        split_dir = self.root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split dir not found: {split_dir}")
        self.classes = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c:i for i,c in enumerate(self.classes)}
        self.samples: List[Tuple[str,int]] = []
        for c in self.classes:
            for p in (split_dir / c).glob("**/*"):
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                    self.samples.append((str(p), self.class_to_idx[c]))

        if augment and split == "train":
            self.tf = Compose((Resize(img_size), RandomHorizontalFlip(0.5), ColorJitter(), ToTensorAndNormalize()))
        else:
            self.tf = Compose((Resize(img_size), CenterCrop(img_size), ToTensorAndNormalize()))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        x = self.tf(img)
        return x, y
