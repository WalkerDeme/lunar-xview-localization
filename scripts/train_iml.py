import argparse, os, torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from lunar_xview.config import load_cfg, get
from lunar_xview.io.dataset import XViewDataset
from lunar_xview.heads.iml_transformer import ToyIML

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    proc_root = get(cfg, "data","processed_root")
    manifest = os.path.join(proc_root, "manifest.csv")
    ds = XViewDataset(manifest)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ToyIML().to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_ce = nn.CrossEntropyLoss(label_smoothing=get(cfg,"iml","label_smoothing",default=0.05))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    Hg,Wg = 167,167
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(dl, desc=f"epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            rgb = batch["rgb"].to(device)
            depth = batch["depth"].to(device)
            target_idx = batch["target_idx"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(rgb, depth).flatten(1)  # [B, Hg*Wg]
                loss = loss_ce(logits, target_idx)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            pbar.set_postfix(loss=loss.item())

    os.makedirs(get(cfg,"data","artifacts_root"), exist_ok=True)
    out_p = os.path.join(get(cfg,"data","artifacts_root"), "iml_weights.pt")
    torch.save(model.state_dict(), out_p)
    print("Saved", out_p)

if __name__=="__main__":
    main()
