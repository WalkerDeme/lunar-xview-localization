import numpy as np
from dataclasses import dataclass

@dataclass
class FlatnessResult:
    r_rms_m: float
    slope_deg: float
    use_bev: bool

class ViewSwitcher:
    def __init__(self, r_thresh=0.20, slope_thresh_deg=8.0, hysteresis_frames=2):
        self.r_thresh = r_thresh; self.slope_thresh_deg = slope_thresh_deg
        self.hyst = hysteresis_frames; self._viol = 0

    def assess(self, xyz: np.ndarray) -> FlatnessResult:
        # xyz: (N,3) points in meters (local patch ~15 m radius)
        X = np.c_[xyz[:,0], xyz[:,1], np.ones(len(xyz))]
        y = xyz[:,2]; a,b,c = np.linalg.lstsq(X, y, rcond=None)[0]
        z_hat = X @ np.array([a,b,c])
        r_rms = np.sqrt(np.mean((y - z_hat)**2))
        slope_deg = np.degrees(np.arctan(np.sqrt(a*a + b*b)))
        ok = (r_rms < self.r_thresh) and (slope_deg < self.slope_thresh_deg)
        self._viol = self._viol+1 if not ok else 0
        use_bev = ok and (self._viol < self.hyst)
        return FlatnessResult(r_rms, slope_deg, use_bev)
