import numpy as np
import cv2

def shadow_mask(rgb: np.ndarray, thresh: float=0.25):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)/255.0
    mask = (gray < thresh).astype(np.uint8)
    return mask
