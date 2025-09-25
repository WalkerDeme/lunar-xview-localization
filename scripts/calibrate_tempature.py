import argparse, os, torch, numpy as np
from torch.utils.data import DataLoader
from lunar_xview.config import load_cfg, get
from lunar_xview.io.dataset import XViewDataset
from lunar_xview.heads.iml_transformer import ToyIML
from lunar_xview.fuse.calibrate import nll_of_T

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    proc_root = get(cfg,"data","processed_root")
    manifest = os.path.join(proc_root,"manifest.csv")

    ds = XViewDataset(manifest); dl = DataLoader(ds, batch_size=1, shuffle=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ToyIML().to(device)
    weights_p = os.path.join(get(cfg,"data","artifacts_root"),"iml_weights.pt")
    model.load_state_dict(torch.load(weights_p, map_location=device)); model.eval()

    logits_list=[]; idx_list=[]
    with torch.no_grad():
        for b in dl:
            rgb=b["rgb"].to(device); depth=b["depth"].to(device)
            z = model(rgb,depth).squeeze(0).squeeze(0).cpu().numpy()
            logits_list.append(z); idx_list.append(int(b["target_idx"][0]))

    Ts = np.linspace(0.5,3.0,26)
    scores = [nll_of_T(logits_list, idx_list, float(T)) for T in Ts]
    T_best = float(Ts[int(np.argmin(scores))])
    os.makedirs(get(cfg,"data","artifacts_root"), exist_ok=True)
    out = os.path.join(get(cfg,"data","artifacts_root"),"calib_T.json")
    import json; json.dump({"T": T_best}, open(out,"w"))
    print("Calibrated T =", T_best, "→", out)

if __name__=="__main__":
    main()
