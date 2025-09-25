import os, csv, json
from typing import List, Tuple
import torch
from torch.utils.data import Dataset
import numpy as np
import cv2

class XViewDataset(Dataset):
    """
    Expects a manifest CSV with columns:
      rgb,depth,aerial,dem,gx_m,gy_m,tile_origin_x_m,tile_origin_y_m,cell_m
    """
    def __init__(self, manifest_csv: str, grid_hw=(167,167), transform=None):
        self.rows = []
        with open(manifest_csv, "r") as f:
            for r in csv.DictReader(f):
                self.rows.append(r)
        self.Hg, self.Wg = grid_hw
        self.transform = transform

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        rgb = cv2.imread(r["rgb"], cv2.IMREAD_COLOR)[:,:,::-1]  # BGR->RGB
        depth = self._read_depth(r["depth"])
        aerial = r["aerial"]  # path string; loaded in head or outside as needed

        # compute target cell from gx, gy
        gx = float(r["gx_m"]); gy = float(r["gy_m"])
        cell = float(r.get("cell_m", 3.0))
        i = int(np.clip(gy/cell, 0, self.Hg-1))
        j = int(np.clip(gx/cell, 0, self.Wg-1))
        target_idx = i*self.Wg + j

        # resize/cast for toy model
        rgb_t = torch.from_numpy(cv2.resize(rgb, (256,256))).permute(2,0,1).float()/255.0
        depth_t = torch.from_numpy(cv2.resize(depth, (256,256))).unsqueeze(0).float()

        return {
            "rgb": rgb_t,
            "depth": depth_t,
            "aerial_path": aerial,
            "target_idx": torch.tensor(target_idx, dtype=torch.long),
        }

    def _read_depth(self, p):
        if p.endswith(".npy"):
            return np.load(p).astype(np.float32)
        if p.endswith(".exr"):
            d = cv2.imread(p, cv2.IMREAD_ANYDEPTH)
            return d.astype(np.float32)
        d = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        return d.astype(np.float32)
