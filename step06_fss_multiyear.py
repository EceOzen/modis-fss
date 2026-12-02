"""
Step 6a: is climatology better than random, year after year?

Reuses the data cached by step 5 for the region set in config.py
(run step 5 first for a new region; it downloads the data).

Years with fewer than MIN_EVENTS burned pixels are skipped: with so few
events FSS is unstable and the comparison would be mostly noise.

For each target year Y:
  - observation : pixels burned in the fire season of Y
  - forecast C  : climatology from all years BEFORE Y (a true forecast,
                  no peeking at the future), smoothed, then frequency-matched
  - forecast R  : same number of fire pixels scattered at random
                  (averaged over several random seeds for stability)
We then compare FSS(C) with FSS(R) at a few spatial scales.
  FSS(C) - FSS(R) > 0  -> climatology places fire better than chance
  FSS(C) - FSS(R) < 0  -> worse than chance

Requirements: numpy scipy matplotlib
"""
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, gaussian_filter

from config import (REGION, CACHE_FILE, SEASON, FIRST_YEAR, LAST_YEAR,
                    RES, SMOOTH_PX, MIN_EVENTS, finish)

TARGET_YEARS = list(range(2013, LAST_YEAR + 1))  # each uses all earlier years
RES_KM = RES / 1000
WINDOWS = [1, 25, 101]                    # scales to report (pixels = km here)
N_RANDOM = 5                              # random seeds to average


# --- Helpers (same logic as step 5) -----------------------------------------
def burned_in_season(burn_date, years, months, year):
    sel = (years == year) & np.isin(months, SEASON)
    bd = burn_date[sel]
    burned = (bd > 0).any(axis=0).astype(float)
    valid = (bd >= 0).all(axis=0)
    return burned, valid, int(sel.sum())


def fss_masked(obs, fcst, valid, n):
    v = valid.astype(float)
    count = uniform_filter(v, size=n, mode="constant")
    ok = valid & (count > 0)
    P_o = uniform_filter(obs * v, size=n, mode="constant")[ok] / count[ok]
    P_f = uniform_filter(fcst * v, size=n, mode="constant")[ok] / count[ok]
    mse = np.mean((P_f - P_o) ** 2)
    mse_ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)
    return np.nan if mse_ref == 0 else 1 - mse / mse_ref


def frequency_match(prob, k, valid):
    p = prob[valid]
    thr = np.sort(p)[::-1][k - 1]
    if thr <= 0:
        thr = np.min(p[p > 0])
    return ((prob >= thr) & valid).astype(float)


def random_forecast(k, valid, seed):
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(valid)
    out = np.zeros(valid.size)
    out[rng.choice(idx, size=k, replace=False)] = 1.0
    return out.reshape(valid.shape)


# --- 1. Data sanity check ------------------------------------------------------
d = np.load(CACHE_FILE)
burn_date, years, months = d["burn_date"], d["years"], d["months"]

print(f"Region '{REGION}', MIN_EVENTS = {MIN_EVENTS}")
print("Year  months  burned_px  note")
per_year = {}
for y in range(FIRST_YEAR, LAST_YEAR + 1):
    have = sorted(set(months[years == y].tolist()) & set(SEASON))
    if not have:
        print(f"{y}  {0:>6}  {'-':>9}  no data")
        continue
    burned, valid, n_months = burned_in_season(burn_date, years, months, y)
    per_year[y] = (burned, valid)
    k = int(burned[valid].sum())
    notes = []
    if n_months < len(SEASON):
        notes.append(f"missing months {[m for m in SEASON if m not in have]}")
    if k < MIN_EVENTS:
        notes.append("too few events")
    print(f"{y}  {n_months:>6}  {k:>9}  {', '.join(notes)}")

# --- 2. Year-by-year comparison -----------------------------------------------
results = []      # (year, k, expected, {n: (fss_C, fss_R)})
skipped = []
for Y in TARGET_YEARS:
    if Y not in per_year:
        continue
    obs, valid = per_year[Y]
    obs = np.where(valid, obs, 0.0)
    k = int(obs[valid].sum())
    if k < MIN_EVENTS:
        skipped.append((Y, k))
        continue

    past = [y for y in per_year if y < Y]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clim = np.nanmean([np.where(per_year[y][1], per_year[y][0], np.nan)
                           for y in past], axis=0)
    clim = gaussian_filter(np.nan_to_num(clim), sigma=SMOOTH_PX)
    C = frequency_match(clim, k, valid)

    scores = {}
    for n in WINDOWS:
        f_c = fss_masked(obs, C, valid, n)
        f_r = np.mean([fss_masked(obs, random_forecast(k, valid, s), valid, n)
                       for s in range(N_RANDOM)])
        scores[n] = (f_c, f_r)
    expected = clim[valid].sum()       # expected burned pixels under climatology
    results.append((Y, k, expected, scores))

# --- 3. Print table -----------------------------------------------------------
if skipped:
    print(f"\nSkipped (< {MIN_EVENTS} burned px): "
          + ", ".join(f"{y} ({k})" for y, k in skipped))
if not results:
    raise SystemExit("No year has enough burned pixels. Try another region "
                     "or lower MIN_EVENTS in config.py.")
print("\nFSS(C) - FSS(R): positive = climatology beats random")
header = "Year  burned_px  " + "  ".join(f"{n * RES_KM:>6.0f}km" for n in WINDOWS)
print(header)
for Y, k, expected, scores in results:
    diffs = "  ".join(f"{scores[n][0] - scores[n][1]:+8.3f}" for n in WINDOWS)
    print(f"{Y}  {k:>9}  {diffs}")

# --- 4. Plot -------------------------------------------------------------------
yrs = [r[0] for r in results]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                               gridspec_kw={"height_ratios": [1, 2]})
ax1.bar(yrs, [r[1] for r in results], color="firebrick")
ax1.set_ylabel("Burned pixels")
ax1.axhline(MIN_EVENTS, color="grey", ls="--", lw=1)
ax1.set_title(f"Region '{REGION}': burned pixels per season "
              f"(dashed = MIN_EVENTS, only scored years shown)")

for n in WINDOWS:
    diff = [r[3][n][0] - r[3][n][1] for r in results]
    ax2.plot(yrs, diff, marker="o", ls="none", label=f"{n * RES_KM:.0f} km window")
ax2.axhline(0, color="k", lw=1)
ax2.set_ylabel("FSS(C) - FSS(R)")
ax2.set_xlabel("Target year")
ax2.set_title("Does climatology place fire better than random? (> 0 = yes)")
ax2.legend()
plt.tight_layout()
finish(fig, "step06_multi_year.png")