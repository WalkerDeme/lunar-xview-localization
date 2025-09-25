import torch
from torch import nn

class ToyIML(nn.Module):
    """
    Toy model that maps (RGB(3x256x256) + Depth(1x256x256)) to (1xHgxWg) logits.
    Swap later with your transformer/cross-attention IML.
    """
    def __init__(self, grid_hw=(167,167)):
        super().__init__()
        self.grid_hw = grid_hw
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(64,128,3,stride=2,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((grid_hw[0], grid_hw[1])),
            nn.Conv2d(128,1,1)
        )
    def forward(self, rgb, depth):
        x = torch.cat([rgb, depth], dim=1)
        return self.net(x)  # [B,1,Hg,Wg]
