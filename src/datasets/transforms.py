from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional, Callable
import random
import numpy as np
from PIL import Image, ImageEnhance

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def pil_to_tensor(img: Image.Image):
    # Output: float32 tensor in [0,1], shape (C,H,W)
    if torch is None:
        raise RuntimeError("Torch is required for pil_to_tensor.")
    arr = np.array(img).astype("float32") / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr)

def normalize(t, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    if torch is None:
        raise RuntimeError("Torch is required for normalize.")
    mean = torch.tensor(mean, dtype=t.dtype, device=t.device)[:, None, None]
    std  = torch.tensor(std, dtype=t.dtype, device=t.device)[:, None, None]
    return (t - mean) / std

@dataclass
class Compose:
    ops: Tuple[Callable, ...]

    def __call__(self, img: Image.Image):
        for op in self.ops:
            img = op(img)
        return img

@dataclass
class Resize:
    size: int

    def __call__(self, img: Image.Image):
        return img.resize((self.size, self.size), resample=Image.BICUBIC)

@dataclass
class CenterCrop:
    size: int

    def __call__(self, img: Image.Image):
        w, h = img.size
        th, tw = self.size, self.size
        i = max(0, (h - th) // 2)
        j = max(0, (w - tw) // 2)
        return img.crop((j, i, j + tw, i + th))

@dataclass
class RandomHorizontalFlip:
    p: float = 0.5
    def __call__(self, img: Image.Image):
        if random.random() < self.p:
            return img.transpose(Image.FLIP_LEFT_RIGHT)
        return img

@dataclass
class ColorJitter:
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2

    def __call__(self, img: Image.Image):
        if self.brightness > 0:
            img = ImageEnhance.Brightness(img).enhance(1 + random.uniform(-self.brightness, self.brightness))
        if self.contrast > 0:
            img = ImageEnhance.Contrast(img).enhance(1 + random.uniform(-self.contrast, self.contrast))
        if self.saturation > 0:
            img = ImageEnhance.Color(img).enhance(1 + random.uniform(-self.saturation, self.saturation))
        return img

@dataclass
class ToTensorAndNormalize:
    def __call__(self, img: Image.Image):
        t = pil_to_tensor(img)
        return normalize(t)
