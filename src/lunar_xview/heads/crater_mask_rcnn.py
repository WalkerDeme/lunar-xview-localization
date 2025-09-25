import torch

def crater_rim_likelihood(bev_rgb, aerial_path, grid_hw=(167,167)):
    # Placeholder: zeros
    Hg,Wg = grid_hw
    return torch.zeros((bev_rgb.shape[0],1,Hg,Wg), device=bev_rgb.device)
