import matplotlib.pyplot as plt
import numpy as np

def plot_prob(L):
    plt.figure(); plt.imshow(L, origin='upper'); plt.colorbar(); plt.title("Probability"); plt.show()
