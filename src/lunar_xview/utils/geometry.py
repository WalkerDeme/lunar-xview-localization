import numpy as np

def grid_to_metric(cx, cy, cell_m=3.0):
    x = cx*cell_m; y = cy*cell_m
    return x,y
