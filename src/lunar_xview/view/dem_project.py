import numpy as np

def dem_project(rgb: np.ndarray, dem_path: str, grid_hw=(167,167)):
    # Placeholder: return resized image; swap with ASP-like mapproject when DEM known.
    import cv2
    Hg,Wg = grid_hw
    return cv2.resize(rgb, (Wg,Hg), interpolation=cv2.INTER_AREA)
