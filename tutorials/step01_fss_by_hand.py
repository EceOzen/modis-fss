"""
Step 1: FSS by hand on a toy example.

Observation: a 10x10 "burned" square.
Forecast:    the same square, shifted to the right by SHIFT pixels.

Requirements: pip install numpy scipy matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

N = 60       # grid size in pixels
SHIFT = 12    # how many pixels the forecast is displaced
n = 25        # neighbourhood window size (n x n), use odd numbers

# --- 1. Build the two binary (yes/no) maps --------------------------------
obs = np.zeros((N, N))
obs[25:35, 20:30] = 1                  # observed burned area
fcst = np.roll(obs, SHIFT, axis=1)     # forecast: right shape, wrong place

# --- 2. Pixel-by-pixel view: the "double penalty" --------------------------
hits = int(np.sum((fcst == 1) & (obs == 1)))
misses = int(np.sum((fcst == 0) & (obs == 1)))
false_alarms = int(np.sum((fcst == 1) & (obs == 0)))
print(f"Pixel view -> hits: {hits}, misses: {misses}, false alarms: {false_alarms}")

# --- 3. Neighbourhood fractions ---------------------------------------------
# For every pixel: what fraction of the n x n window around it is burned?
# mode="constant" treats everything outside the grid as "not burned".
P_o = uniform_filter(obs, size=n, mode="constant")
P_f = uniform_filter(fcst, size=n, mode="constant")

# --- 4. FSS -----------------------------------------------------------------
mse = np.mean((P_f - P_o) ** 2)               # how different the fraction maps are
mse_ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)  # worst case: zero overlap
fss = 1 - mse / mse_ref
print(f"Window {n}x{n} -> FSS = {fss:.3f}")

# --- 5. Look at it -----------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(8, 8))
panels = [
    (obs, "Observation (yes/no)"),
    (fcst, f"Forecast, shifted {SHIFT} px"),
    (P_o, f"Observation fractions, {n}x{n}"),
    (P_f, f"Forecast fractions, {n}x{n}"),
]
for a, (img, title) in zip(ax.ravel(), panels):
    a.imshow(img, cmap="Reds", vmin=0, vmax=1)
    a.set_title(title)
    a.set_xlim(10, 45)
    a.set_ylim(45, 15)
fig.suptitle(f"FSS = {fss:.3f}")
plt.tight_layout()
plt.show()
