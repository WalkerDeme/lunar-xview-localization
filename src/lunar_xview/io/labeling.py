import os, json, csv, glob
from typing import List

def make_manifest_from_boromir(src_dir: str, out_csv: str, cell_m: float=3.0):
    """
    Expects BOROMIR outputs:
      img_XXXX.png, depth_XXXX.exr (or .npy), meta_XXXX.json
    meta_XXXX.json contains:
      { "true_xy_m": [gx, gy], "aerial_path": "...", "tile_origin_m": [0,0], "cell_m": 3.0 }
    """
    imgs = sorted(glob.glob(os.path.join(src_dir, "img_*.png")))
    rows = []
    for ip in imgs:
        base = os.path.splitext(os.path.basename(ip))[0][-4:]
        meta_p = os.path.join(src_dir, f"meta_{base}.json")
        depth_p = os.path.join(src_dir, f"depth_{base}.exr")
        if not os.path.exists(meta_p): continue
        meta = json.load(open(meta_p))
        gx,gy = meta.get("true_xy_m",[0.0,0.0])
        a_path = meta.get("aerial_path","")
        tor = meta.get("tile_origin_m",[0.0,0.0])
        cell = meta.get("cell_m", cell_m)
        rows.append({
          "rgb": ip, "depth": depth_p, "aerial": a_path, "dem": meta.get("dem_path",""),
          "gx_m": gx, "gy_m": gy, "tile_origin_x_m": tor[0], "tile_origin_y_m": tor[1], "cell_m": cell
        })
    if not rows:
        raise RuntimeError("No BOROMIR metas found. Ensure meta_XXXX.json exists.")
    with open(out_csv,"w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return out_csv
