import numpy as np

def fuse_and_calibrate(M_iml, M_edge, M_hor, T=1.0, w=(0.6,0.3,0.1)):
    # inputs: numpy arrays [Hg,Wg] or torch tensors; convert to numpy
    def to_np(x):
        import torch
        if isinstance(x, torch.Tensor): x = x.detach().float().cpu().numpy()
        return x
    A = to_np(M_iml); B = to_np(M_edge); C = to_np(M_hor)
    # temperature on IML
    A = A / max(T,1e-6)
    A = A - A.max()
    A = np.exp(A)
    A /= A.sum() + 1e-12
    # normalize others
    B = B - B.min(); B = B/(B.sum()+1e-12)
    C = C - C.min(); C = C/(C.sum()+1e-12)
    L = (A**w[0]) * (B**w[1]) * (C**w[2])
    L /= L.sum() + 1e-12
    return L
