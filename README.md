# lunar-xview-localization

Camera-only lunar cross-view localization: align rover RGB-D views to orbital products to estimate absolute pose with calibrated probability over 3 m cells in a 500×500 m tile. This repo provides runnable stubs for data prep, training, calibration, and inference + PF→EKF fusion.

## Quickstart (local / Colab)
- Put BOROMIR renders and orbital tiles under `data/` (see config paths).
- Create a manifest from BOROMIR outputs:
```bash
python scripts/generate_synth_boromir.py --cfg configs/south_pole_daylight.yaml \
  --in data/synth/pole_day --out data/processed/synth
