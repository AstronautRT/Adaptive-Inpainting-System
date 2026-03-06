from __future__ import annotations
import numpy as np
from typing import List, Tuple

def bbox_to_semantic_prior(
    bboxes_xywh: List[Tuple[float,float,float,float]],
    img_h: int,
    img_w: int,
    grid_h: int,
    grid_w: int,
    weights: List[float] | None = None,
    gaussian_sigma: float | None = 0.8,
) -> np.ndarray:
    """
    将 bbox 列表映射到 patch 网格，输出 H_sem (N,) in [0,1]。
    - bboxes_xywh: [(x,y,w,h), ...] in pixel coords
    - weights: 对应每个 bbox 的重要性权重 w_j (默认全1)
    """
    if weights is None:
        weights = [1.0] * len(bboxes_xywh)
    sem = np.zeros((grid_h, grid_w), dtype=np.float32)
    for (x, y, bw, bh), wj in zip(bboxes_xywh, weights):
        x1, y1 = x, y
        x2, y2 = x + bw, y + bh
        # convert to grid indices
        gx1 = int(np.floor(x1 / img_w * grid_w))
        gx2 = int(np.ceil (x2 / img_w * grid_w))
        gy1 = int(np.floor(y1 / img_h * grid_h))
        gy2 = int(np.ceil (y2 / img_h * grid_h))
        gx1, gy1 = max(gx1,0), max(gy1,0)
        gx2, gy2 = min(gx2,grid_w), min(gy2,grid_h)
        if gx2 <= gx1 or gy2 <= gy1:
            continue
        sem[gy1:gy2, gx1:gx2] = np.maximum(sem[gy1:gy2, gx1:gx2], float(wj))
    # normalize
    if sem.max() > 0:
        sem = sem / sem.max()

    if gaussian_sigma is not None and gaussian_sigma > 0:
        try:
            from scipy.ndimage import gaussian_filter
            sem = gaussian_filter(sem, sigma=gaussian_sigma)
            if sem.max() > 0:
                sem = sem / sem.max()
        except Exception:
            # scipy may be missing; ignore smoothing
            pass
    return sem.reshape(-1)

def sobel_visual_prior(img_rgb: np.ndarray, grid_h: int, grid_w: int) -> np.ndarray:
    """
    用 Sobel 边缘强度近似视觉复杂度先验 H_att，输出 (N,) in [0,1]。
    img_rgb: uint8 (H,W,3)
    """
    import cv2
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx*gx + gy*gy)
    # downsample to grid
    mag = cv2.resize(mag, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    mag = mag - mag.min()
    if mag.max() > 1e-8:
        mag = mag / mag.max()
    return mag.reshape(-1).astype(np.float32)
