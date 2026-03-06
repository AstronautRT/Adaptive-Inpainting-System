import numpy as np
import cv2

def build_mask_from_boxes(shape_hw, boxes, selected_ids, expand_px=6):
    H, W = int(shape_hw[0]), int(shape_hw[1])
    mask = np.zeros((H, W), dtype=np.uint8)
    sel = set(selected_ids or [])

    for b in boxes:
        if str(b.get("id")) not in sel:
            continue
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        x1 = max(0, x1 - expand_px); y1 = max(0, y1 - expand_px)
        x2 = min(W - 1, x2 + expand_px); y2 = min(H - 1, y2 + expand_px)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 1, thickness=-1)

    # smooth
    if mask.sum() > 0:
        mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=1)
        mask = cv2.erode(mask, np.ones((3,3), np.uint8), iterations=1)
    return mask

def overlay_mask(img_rgb, mask01):
    out = img_rgb.copy()
    m = (mask01.astype(np.uint8) > 0)
    overlay = out.copy()
    overlay[m] = (255, 80, 100)  # 红色遮罩层
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)

    edges = cv2.Canny((m.astype(np.uint8) * 255), 50, 150)
    out[edges > 0] = (255, 255, 255)
    return out