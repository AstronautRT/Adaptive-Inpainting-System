from __future__ import annotations
import random
import numpy as np

def generate_free_form_mask(h: int, w: int, max_strokes: int = 10, max_vertices: int = 12, max_width: int = 40) -> np.ndarray:
    """
    生成 DeepFill 风格的 free-form irregular mask，输出 uint8 (H,W), 1=masked, 0=visible
    """
    import cv2
    mask = np.zeros((h, w), np.uint8)
    num_strokes = random.randint(1, max_strokes)
    for _ in range(num_strokes):
        num_vertices = random.randint(2, max_vertices)
        start_x = random.randint(0, w - 1)
        start_y = random.randint(0, h - 1)
        brush_width = random.randint(10, max_width)
        points = [(start_x, start_y)]
        for _ in range(num_vertices - 1):
            dx = random.randint(-w // 2, w // 2)
            dy = random.randint(-h // 2, h // 2)
            nx = np.clip(points[-1][0] + dx, 0, w - 1)
            ny = np.clip(points[-1][1] + dy, 0, h - 1)
            points.append((int(nx), int(ny)))
        for i in range(len(points) - 1):
            cv2.line(mask, points[i], points[i+1], 1, brush_width)
            cv2.circle(mask, points[i], brush_width // 2, 1, -1)
    return mask

def pixel_mask_to_patch_mask(mask: np.ndarray, patch_size: int = 16, threshold: float = 0.5) -> np.ndarray:
    """
    将像素级 mask (H,W) 转为 patch 级 mask (N,)：如果 patch 内 masked 像素占比超过 threshold，则该 patch 被 mask。
    """
    H, W = mask.shape
    assert H % patch_size == 0 and W % patch_size == 0
    gh, gw = H // patch_size, W // patch_size
    patch_mask = np.zeros((gh, gw), dtype=np.uint8)
    for i in range(gh):
        for j in range(gw):
            patch = mask[i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size]
            if patch.mean() >= threshold:
                patch_mask[i, j] = 1
    return patch_mask.reshape(-1)
