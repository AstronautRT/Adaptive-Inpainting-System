import numpy as np

def extract_boxes(img):
    # 简单启发式生成2个候选框
    H, W, _ = img.shape
    return [
        {"id": 0, "x1": 30, "y1": 30, "x2": 120, "y2": 120},
        {"id": 1, "x1": 100, "y1": 100, "x2": 200, "y2": 200},
    ]