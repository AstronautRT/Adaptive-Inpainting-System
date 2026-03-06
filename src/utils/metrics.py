from __future__ import annotations
import math
from typing import Dict, Any, Optional
import numpy as np

def psnr(mse: float, max_val: float = 1.0) -> float:
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((max_val ** 2) / mse)

def compute_psnr_np(x: np.ndarray, y: np.ndarray, max_val: float = 1.0) -> float:
    # x,y: float32 in [0,1], shape (H,W,3)
    mse = float(np.mean((x - y) ** 2))
    return psnr(mse, max_val=max_val)

def compute_ssim_np(x: np.ndarray, y: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim
    # multichannel / channel_axis depends on version
    try:
        return float(ssim(x, y, channel_axis=-1, data_range=1.0))
    except TypeError:
        return float(ssim(x, y, multichannel=True, data_range=1.0))

def compute_lpips_torch(x, y, net: str = "alex") -> float:
    import torch
    import lpips
    loss_fn = lpips.LPIPS(net=net)
    with torch.no_grad():
        # lpips expects [-1,1]
        x = x * 2 - 1
        y = y * 2 - 1
        d = loss_fn(x, y)
        return float(d.mean().item())

def compute_fid_from_folders(real_dir: str, fake_dir: str) -> float:
    from cleanfid import fid
    return float(fid.compute_fid(real_dir, fake_dir))
