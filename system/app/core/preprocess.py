import cv2
import numpy as np
from PIL import Image
import io

def preprocess_image(raw_bytes, target=224):
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    w, h = img.size

    side = min(w, h)
    img = img.crop(((w - side)//2, (h - side)//2,
                    (w + side)//2, (h + side)//2))

    img = img.resize((target, target))
    return np.array(img)