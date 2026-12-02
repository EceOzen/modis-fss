"""
Step 4a: FSS with a probability forecast.

A real fire baseline (e.g. climatology) does not say "burns / does not burn".
It says "this pixel has a 15 % chance of burning". Three ways to score it:

  A) raw probability : use the probability map directly as the forecast field.
                       The window average of probabilities = expected burned
                       fraction, so FSS works without any threshold.
  B) fixed threshold : call a pixel "fire" if p >= P_FIXED. Simple, but the
                       number of forecast fire pixels depends on P_FIXED (bias).
  C) frequency match : pick the threshold so the forecast has exactly as many
                       fire pixels as the observation. Removes bias, so the
                       curve only measures location.

Requirements: numpy scipy matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter

N = 100
WINDOWS = list(range(1, 2 * N, 4))
P_FIXED = 0.3                      # threshold for option B; try 0.1, 0.3, 0.5


def fss(obs, fcst, n):
    """Fractions Skill Score; fcst may be binary or a probability field."""
    P_o = uniform_filter(obs, size=n, mode="constant")
    P_f = uniform_filter(fcst, size=n, mode="constant")
    mse = np.mean((P_f - P_o) ** 2)
    mse_ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)
    if mse_ref == 0:
        return np.nan
    return 1 - mse / mse_ref


def ellipse(cy, cx, ry, rx):
    """Binary ellipse mask on the N x N grid."""
    y, x = np.mgrid[0:N, 0:N]
    return (((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1).astype(float)


def gaussian(cy, cx, sigma):
    """Smooth bump with peak value 1."""
    y, x = np.mgrid[0:N, 0:N]
    return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


# --- Observation: two burned patches ---------------------------------------
obs = np.clip(ellipse(35, 30, 6, 10) + ellipse(65, 65, 9, 6), 0, 1)

# --- Forecast: a smooth probability map, roughly in the right areas --------
# Peaks are displaced ~6 px from the real fires and spread wider than them,
# like a climatology that "knows the region" but not the exact spot.
prob = 0.6 * gaussian(38, 36, 9) + 0.5 * gaussian(60, 70, 10)
prob = np.clip(prob, 0, 1)

# --- Option B: fixed threshold ------------------------------------------------
fixed = (prob >= P_FIXED).astype(float)

# --- Option C: frequency matching ----------------------------------------------
k = int(obs.sum())                          # number of observed fire pixels
thr = np.sort(prob.ravel())[::-1][k - 1]    # k-th highest probability
matched = (prob >= thr).astype(float)

print(f"Observed fire pixels           : {k}")
print(f"Expected fire pixels (sum of p): {prob.sum():.0f}")
print(f"Fixed threshold p >= {P_FIXED:<4}      : {int(fixed.sum())} pixels")
print(f"Frequency-matched threshold    : p >= {thr:.3f} -> {int(matched.sum())} pixels")

# --- Maps ------------------------------------------------------------------
fig = plt.figure(figsize=(13, 8))
maps = [
    (obs, "Observation (burned)", "Reds"),
    (prob, "Forecast probability", "viridis"),
    (fixed, f"B: fixed p >= {P_FIXED}", "Reds"),
    (matched, f"C: frequency-matched (p >= {thr:.2f})", "Reds"),
]
for i, (img, title, cmap) in enumerate(maps):
    a = fig.add_subplot(2, 4, i + 1)
    a.imshow(img, cmap=cmap, vmin=0, vmax=1)
    a.contour(obs, levels=[0.5], colors="white" if cmap == "viridis" else "k",
              linewidths=0.8)      # outline of the real fires on every panel
    a.set_title(title, fontsize=10)
    a.set_xticks([]); a.set_yticks([])

# --- FSS curves --------------------------------------------------------------
ax = fig.add_subplot(2, 1, 2)
f_o = obs.mean()
for label, fcst in [("A: raw probability", prob),
                    (f"B: fixed p >= {P_FIXED}", fixed),
                    ("C: frequency-matched", matched)]:
    scores = [fss(obs, fcst, n) for n in WINDOWS]
    line, = ax.plot(WINDOWS, scores, marker="o", ms=3, label=label)
    f_f = fcst.mean()
    ceiling = 2 * f_f * f_o / (f_f ** 2 + f_o ** 2)
    ax.axhline(ceiling, color=line.get_color(), ls=":", lw=1)
    print(f"{label:<22} FSS at n=1: {scores[0]:.3f}   ceiling: {ceiling:.3f}")

ax.set_xlabel("Window size n (pixels)")
ax.set_ylabel("FSS")
ax.set_ylim(0, 1.02)
ax.set_title("Three ways to score a probability forecast (dotted = ceiling)")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()