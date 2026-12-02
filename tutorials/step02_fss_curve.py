"""
Step 2: FSS as a function of spatial scale.

Same toy setup as step 1 (a 10x10 burned square), but now we:
  - loop over many window sizes n,
  - repeat it for several displacements (shifts),
  - draw the classic "useful skill" line 0.5 + f0/2.

Requirements: numpy scipy matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

N = 60
SHIFTS = [0, 2, 4, 8, 12]           # displacements to compare (pixels)
WINDOWS = list(range(1, N, 2))      # odd window sizes: 1, 3, 5, ..., 59


def fss(obs, fcst, n):
    """Fractions Skill Score for two binary fields and an n x n window."""
    P_o = uniform_filter(obs, size=n, mode="constant")
    P_f = uniform_filter(fcst, size=n, mode="constant")
    mse = np.mean((P_f - P_o) ** 2)
    mse_ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)
    if mse_ref == 0:          # no event in either field: FSS is undefined
        return np.nan
    return 1 - mse / mse_ref


obs = np.zeros((N, N))
obs[25:35, 20:30] = 1
f0 = obs.mean()               # observed event frequency
useful = 0.5 + f0 / 2         # classic "useful skill" threshold

fig, ax = plt.subplots(figsize=(8, 5))
for shift in SHIFTS:
    fcst = np.roll(obs, shift, axis=1)
    scores = [fss(obs, fcst, n) for n in WINDOWS]
    ax.plot(WINDOWS, scores, marker="o", ms=3, label=f"shift = {shift} px")

    # First window size where the forecast becomes "useful"
    first_useful = next((n for n, s in zip(WINDOWS, scores) if s >= useful), None)
    print(f"shift {shift:>2} px -> first 'useful' window: {first_useful}")

ax.axhline(useful, color="grey", ls="--", lw=1)
ax.text(WINDOWS[-1], useful + 0.02, f"0.5 + f0/2 = {useful:.2f}",
        ha="right", color="grey")
ax.set_xlabel("Window size n (pixels)")
ax.set_ylabel("FSS")
ax.set_ylim(0, 1.02)
ax.set_title("FSS vs spatial scale for a displaced 10x10 square")
ax.legend()
plt.tight_layout()
plt.show()