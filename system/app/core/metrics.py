import numpy as np
from skimage.metrics import structural_similarity as ssim

def compute_metrics(gt, pred, mask):
    gt = gt.astype(np.float32)/255
    pred = pred.astype(np.float32)/255
    mask = mask[...,None]

    diff = (gt - pred) * mask
    mse = np.mean(diff**2)
    psnr = 10 * np.log10(1.0/(mse+1e-8))

    ssim_val = ssim(gt, pred, channel_axis=-1)

    return {"PSNR": float(psnr), "SSIM": float(ssim_val)}