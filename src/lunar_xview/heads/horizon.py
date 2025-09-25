import torch

def horizon_likelihood(bev_rgb, dem_path=None, grid_hw=(167,167)):
    Hg,Wg = grid_hw
    return torch.zeros((bev_rgb.shape[0],1,Hg,Wg), device=bev_rgb.device)
