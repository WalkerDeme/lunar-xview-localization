import numpy as np

class ParticleFilter:
    def __init__(self, N=5000, ess_thresh=0.5, cauchy_beta=0.05):
        self.N=N; self.ess_thresh=ess_thresh; self.cauchy_beta=cauchy_beta
        self.p = None; self.w = None

    def init_uniform(self, bounds_xy, yaw_range=(-np.pi,np.pi)):
        xmin,xmax,ymin,ymax = bounds_xy
        self.p = np.stack([
            np.random.uniform(xmin,xmax,self.N),
            np.random.uniform(ymin,ymax,self.N),
            np.random.uniform(*yaw_range,self.N)
        ], axis=1)
        self.w = np.full(self.N, 1.0/self.N)

    def propagate(self, dxy=(0,0), dyaw=0.0, Qxy=(0.2,0.2)):
        self.p[:,0] += dxy[0] + np.random.normal(0,Qxy[0], self.N)
        self.p[:,1] += dxy[1] + np.random.normal(0,Qxy[1], self.N)
        self.p[:,2] += dyaw + np.random.standard_cauchy(self.N)*self.cauchy_beta

    def update_weights_grid(self, L, cell_m=3.0):
        H,W = L.shape
        def sample(x,y):
            u = np.clip(x/cell_m, 0, W-1)
            v = np.clip(y/cell_m, 0, H-1)
            return L[int(v), int(u)]
        for i in range(self.N):
            self.w[i] *= max(sample(self.p[i,0], self.p[i,1]), 1e-12)
        self.w /= self.w.sum()

    def ess(self): return 1.0/np.sum(self.w**2)

    def resample(self):
        idx = np.random.choice(self.N, size=self.N, p=self.w)
        self.p = self.p[idx]; self.w[:] = 1.0/self.N
