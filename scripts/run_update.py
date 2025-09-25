import argparse, os, json, cv2, torch, numpy as np
from lunar_xview.config import load_cfg, get
from lunar_xview.preprocess.shadows import shadow_mask
from lunar_xview.preprocess.edges import edge_map
from lunar_xview.view.switching import ViewSwitcher
from lunar_xview.view.planar_bev import bev_warp
from lunar_xview.view.dem_project import dem_project
from lunar_xview.heads.iml_transformer import ToyIML
from lunar_xview.heads.crater_mask_rcnn import crater_rim_likelihood
from lunar_xview.heads.horizon import horizon_likelihood
from lunar_xview.fuse.fusion import fuse_and_calibrate
from lunar_xview.estimate.pf import ParticleFilter
from lunar_xview.estimate.ekf import DummyEKF
from lunar_xview.estimate.islands import topk_islands

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--depth", required=True)
    ap.add_argument("--aerial", required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--calib", default=None)
    args = ap.parse_args()

    cfg = load_cfg(args.cfg); cell_m = get(cfg,"tile","cell_m",default=3)
    grid_hw=(int(get(cfg,"tile","size_m",default=500)//cell_m),)*2  # (167,167)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rgb = cv2.imread(args.rgb)[:,:,::-1]
    depth = cv2.imread(args.depth, cv2.IMREAD_ANYDEPTH).astype(np.float32)
    sw = ViewSwitcher(get(cfg,"switch","r_rms_m",default=0.2), get(cfg,"switch","slope_deg",default=8))
    # Fake point cloud for flatness test (placeholder)
    H,W,_ = rgb.shape
    yy,xx = np.mgrid[0:H,0:W]; xyz = np.c_[xx.flatten()*0.01, yy.flatten()*0.01, depth.flatten()]
    flat = sw.assess(xyz[np.random.choice(xyz.shape[0], size=min(20000, xyz.shape[0]), replace=False)])

    if flat.use_bev:
        proj = bev_warp(rgb, depth, cell_m, grid_hw)
    else:
        proj = dem_project(rgb, args.dem, grid_hw)

    # Heads
    rgb_t = torch.from_numpy(cv2.resize(proj,(256,256))).permute(2,0,1).unsqueeze(0).float()/255.0
    depth_t = torch.from_numpy(cv2.resize(depth,(256,256))).unsqueeze(0).unsqueeze(0).float()
    model = ToyIML(grid_hw).to(device).eval()
    if args.weights and os.path.exists(args.weights):
        model.load_state_dict(torch.load(args.weights, map_location=device))
    with torch.no_grad():
        M_iml = model(rgb_t.to(device), depth_t.to(device)).squeeze().cpu().numpy()
    M_edge = crater_rim_likelihood(rgb_t.to(device), args.aerial, grid_hw).squeeze().cpu().numpy()
    M_hor  = horizon_likelihood(rgb_t.to(device), args.dem if args.dem else None, grid_hw).squeeze().cpu().numpy()

    # Calibration T
    T = get(cfg,"fusion","temperature_T",default=1.0)
    if args.calib and os.path.exists(args.calib):
        T = float(json.load(open(args.calib))["T"])

    L = fuse_and_calibrate(M_iml, M_edge, M_hor, T=T, w=(
        get(cfg,"fusion","w1_iml",default=0.6),
        get(cfg,"fusion","w2_edge",default=0.3),
        get(cfg,"fusion","w3_hor",default=0.1)
    ))

    # PF (single update demo)
    pf = ParticleFilter(N=get(cfg,"pf","N_nominal",default=5000),
                        ess_thresh=get(cfg,"pf","ess_thresh",default=0.5),
                        cauchy_beta=get(cfg,"pf","yaw_cauchy_beta",default=0.05))
    pf.init_uniform(bounds_xy=(0, grid_hw[1]*cell_m, 0, grid_hw[0]*cell_m))
    pf.propagate(dxy=(0,0), dyaw=0.0)
    pf.update_weights_grid(L, cell_m=cell_m)
    if pf.ess() < get(cfg,"pf","ess_thresh",default=0.5)*pf.N: pf.resample()

    islands = topk_islands(L, k=3)
    top = islands[0]
    cx,cy = top["centroid"]
    mu = np.array([cx*cell_m, cy*cell_m, 0.0])
    Sigma = np.diag([ (cell_m*2)**2, (cell_m*2)**2, (np.deg2rad(10))**2 ])
    ekf = DummyEKF(); ekf.update_from_island(mu, Sigma)

    os.makedirs("outputs",exist_ok=True)
    json.dump({"x_m":float(mu[0]),"y_m":float(mu[1]),"yaw_rad":float(mu[2]),"P":Sigma.tolist()},
              open("outputs/pose_global.json","w"))
    import rasterio
    with rasterio.open(
        "outputs/prob_map.tif", "w",
        driver="GTiff", height=L.shape[0], width=L.shape[1], count=1, dtype=L.dtype
    ) as dst:
        dst.write(L, 1)
    json.dump({"islands": islands}, open("outputs/hypotheses.json","w"))
    print("Wrote outputs/pose_global.json, outputs/prob_map.tif, outputs/hypotheses.json")

if __name__=="__main__":
    main()
