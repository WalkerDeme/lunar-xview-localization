import numpy as np
from scipy.ndimage import label

def topk_islands(prob, k=5, thresh_ratio=0.3):
    thr = prob.max()*thresh_ratio
    mask = prob >= thr
    lbl, n = label(mask)
    islands=[]
    for L in range(1,n+1):
        m = (lbl==L)
        mass = prob[m].sum()
        ys,xs = np.where(m)
        cy = (ys*prob[m]).sum()/mass; cx=(xs*prob[m]).sum()/mass
        islands.append({"mass": float(mass), "centroid":[float(cx),float(cy)], "mask": m})
    islands.sort(key=lambda d: d["mass"], reverse=True)
    return islands[:k]
