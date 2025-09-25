import numpy as np

def softmax_T(logits: np.ndarray, T: float) -> np.ndarray:
    z = logits / max(T, 1e-6)
    z -= z.max()
    p = np.exp(z); p /= p.sum()
    return p

def nll_of_T(logits_list, target_idx_list, T: float):
    nll = 0.0
    for z, idx in zip(logits_list, target_idx_list):
        p = softmax_T(z, T).ravel()
        nll -= np.log(max(p[idx], 1e-12))
    return nll / max(1,len(logits_list))
