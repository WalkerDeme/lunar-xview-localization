import numpy as np
import cv2

def bev_warp(rgb: np.ndarray, depth: np.ndarray, cell_m: float=3.0, grid_hw=(167,167)):
    """
    Minimal proxy: downsample to grid and treat as "BEV features" (placeholder).
    Replace with true homography using camera intrinsics + mast height.
    """
    Hg,Wg = grid_hw
    bev = cv2.resize(rgb, (Wg,Hg), interpolation=cv2.INTER_AREA)
    return bev  # (Hg,Wg,3)
