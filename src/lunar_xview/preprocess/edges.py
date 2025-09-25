import numpy as np
import cv2

def edge_map(rgb: np.ndarray, low: int=50, high: int=150):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    return edges
