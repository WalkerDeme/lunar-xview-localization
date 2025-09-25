import numpy as np

class DummyEKF:
    def __init__(self):
        self.mu = np.zeros(3); self.P = np.eye(3)

    def update_from_island(self, mu, Sigma):
        self.mu = mu; self.P = Sigma
