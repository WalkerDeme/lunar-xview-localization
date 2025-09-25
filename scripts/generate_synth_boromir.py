import argparse, os
from lunar_xview.config import load_cfg, get
from lunar_xview.io.labeling import make_manifest_from_boromir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="outdir", required=True)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    out_csv = os.path.join(args.outdir, "manifest.csv")
    make_manifest_from_boromir(args.src, out_csv, cell_m=3.0)
    print("Wrote", out_csv)

if __name__=="__main__":
    main()
