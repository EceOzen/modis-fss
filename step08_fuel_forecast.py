"""
Step 8: turn the fuel hypothesis into a forecast, and score it with FSS.

Step 7 showed that fires almost never re-burn land that burned in the last
few years. So a forecast that says "fire can happen anywhere EXCEPT where it
recently burned" should beat chance, while the past-fire climatology does not.

Forecasts for target year Y (all built only from years before Y):
  U  uniform      - every valid pixel gets the same probability.
                    The smooth, deterministic version of "random".
                    This is our no-skill reference.
  C  climatology  - past-fire frequency (smoothed), frequency-matched (step 5/6)
  F  fuel mask    - uniform probability on pixels NOT burned in the last
                    LOOKBACK years, zero on recently burned pixels
  G  fuel age     - probability grows with years since last fire:
                    burned last year -> low, not burned in LOOKBACK years -> high

U, F and G are probability maps scaled so their total equals the observed
number of burned pixels. So none of them has a bias: differences in FSS are
about WHERE fire is placed, not how much.

Main outputs, per spatial scale, median across years:
  difference : FSS(forecast) - FSS(U)
  skill      : (FSS(forecast) - FSS(U)) / (1 - FSS(U)), in %
               = share of the gap between U and a perfect forecast that the
                 forecast closes. 0 % = no better than U, 100 % = perfect,
                 negative = worse than U. Comparable across scales, unlike
                 the raw difference (FSS(U) itself grows with scale).

Reuses the cache from step 5 for the region set in config.py.
Requirements: numpy scipy matplotlib
"""
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, gaussian_filter

from config import (REGION, CACHE_FILE, SEASON, FIRST_YEAR, LAST_YEAR,
                    RES, SMOOTH_PX, MIN_EVENTS, RESULTS_DIR, finish)

# Years of history for F and G; run_all.py sets FSS_LOOKBACK
LOOKBACK = int(os.environ.get("FSS_LOOKBACK", "10"))
WINDOWS = [1, 5, 15, 25, 51, 101, 201]         # pixels
RES_KM = RES / 1000


# --- Helpers ------------------------------------------------------------------
def burned_in_season(burn_date, years, months, year):
    sel = (years == year) & np.isin(months, SEASON)
    bd = burn_date[sel]
    return (bd > 0).any(axis=0), (bd >= 0).all(axis=0)


def fss_masked(obs, fcst, valid, n):
    v = valid.astype(float)
    count = uniform_filter(v, size=n, mode="constant")
    ok = valid & (count > 0)
    P_o = uniform_filter(obs * v, size=n, mode="constant")[ok] / count[ok]
    P_f = uniform_filter(fcst * v, size=n, mode="constant")[ok] / count[ok]
    mse = np.mean((P_f - P_o) ** 2)
    mse_ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)
    return np.nan if mse_ref == 0 else 1 - mse / mse_ref


def scale_to_total(weight, k, valid):
    """Turn non-negative weights into probabilities that sum to k (no bias)."""
    w = np.where(valid, weight, 0.0)
    return np.clip(w * k / w.sum(), 0, 1)


def frequency_match(prob, k, valid):
    p = prob[valid]
    thr = np.sort(p)[::-1][k - 1]
    if thr <= 0:
        thr = np.min(p[p > 0])
    return ((prob >= thr) & valid).astype(float)


# --- Load ---------------------------------------------------------------------
d = np.load(CACHE_FILE)
burn_date, years, months = d["burn_date"], d["years"], d["months"]
per_year = {y: burned_in_season(burn_date, years, months, y)
            for y in range(FIRST_YEAR, LAST_YEAR + 1)
            if np.any((years == y) & np.isin(months, SEASON))}

# --- Score every eligible year ------------------------------------------------
names = ["C climatology", f"F fuel mask ({LOOKBACK} y)", f"G fuel age ({LOOKBACK} y)"]
diffs = {name: [] for name in names}      # list of per-year arrays over WINDOWS
skills = {name: [] for name in names}     # same, as skill relative to U (fraction)
used_years = []

for Y in range(FIRST_YEAR + LOOKBACK, LAST_YEAR + 1):
    past_years = list(range(Y - LOOKBACK, Y))
    if Y not in per_year or any(y not in per_year for y in past_years):
        continue
    obs, valid = per_year[Y]
    valid = valid.copy()
    for y in past_years:
        valid &= per_year[y][1]
    obs = (obs & valid).astype(float)
    k = int(obs.sum())
    if k < MIN_EVENTS:
        continue

    # Years since last fire within the look-back window (LOOKBACK if none)
    tsf = np.full(obs.shape, LOOKBACK, dtype=float)
    for y in past_years:                       # later years overwrite earlier
        tsf[per_year[y][0]] = Y - y
    recently_burned = tsf < LOOKBACK

    U = scale_to_total(np.ones_like(obs), k, valid)
    F = scale_to_total((~recently_burned).astype(float), k, valid)
    G = scale_to_total(tsf / LOOKBACK, k, valid)

    # Climatology from ALL earlier years (as in step 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clim = np.nanmean([np.where(per_year[y][1], per_year[y][0], np.nan)
                           for y in per_year if y < Y], axis=0)
    clim = gaussian_filter(np.nan_to_num(clim), sigma=SMOOTH_PX)
    C = frequency_match(clim, k, valid)

    fss_U = np.array([fss_masked(obs, U, valid, n) for n in WINDOWS])
    for name, fc in zip(names, [C, F, G]):
        fss_x = np.array([fss_masked(obs, fc, valid, n) for n in WINDOWS])
        diffs[name].append(fss_x - fss_U)
        skills[name].append((fss_x - fss_U) / (1 - fss_U))
    used_years.append(Y)
    print(f"{Y}: {k} burned px, {recently_burned[valid].mean():.1%} of land "
          f"burned in previous {LOOKBACK} y")

if not used_years:
    raise SystemExit("No eligible years. Lower LOOKBACK or MIN_EVENTS.")

# --- Table ----------------------------------------------------------------------
print(f"\nRegion '{REGION}', {len(used_years)} years: {used_years}")
print("Median FSS(forecast) - FSS(uniform) by window (km):")
print(" " * 22 + "  ".join(f"{n * RES_KM:>6.0f}" for n in WINDOWS))
summary = {}
skill_summary = {}
for name in names:
    arr = np.array(diffs[name])                # years x windows
    summary[name] = arr
    skill_summary[name] = np.array(skills[name])
    med = np.median(arr, axis=0)
    wins = (arr > 0).sum(axis=0)
    print(f"{name:<22}" + "  ".join(f"{m:+6.3f}" for m in med))
    print(f"{'  years better than U':<22}"
          + "  ".join(f"{w:>3}/{len(arr):<2}" for w in wins))

print("\nMedian skill relative to U, % (0 = no better than uniform, 100 = perfect):")
print(" " * 22 + "  ".join(f"{n * RES_KM:>6.0f}" for n in WINDOWS))
for name in names:
    med = 100 * np.median(skill_summary[name], axis=0)
    print(f"{name:<22}" + "  ".join(f"{m:+6.1f}" for m in med))

# --- Plot -------------------------------------------------------------------
km = [n * RES_KM for n in WINDOWS]
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
panels = [(summary, 1, "FSS(forecast) - FSS(uniform)", "Raw difference"),
          (skill_summary, 100, "Skill relative to uniform (%)",
           "Skill = (FSS - FSS_U) / (1 - FSS_U)")]
for ax, (data, scale, ylabel, title) in zip(axes, panels):
    for name, arr in data.items():
        arr = scale * arr
        line, = ax.plot(km, np.median(arr, axis=0), marker="o", lw=2, label=name)
        ax.fill_between(km, np.percentile(arr, 25, axis=0),
                        np.percentile(arr, 75, axis=0),
                        color=line.get_color(), alpha=0.15)
    ax.axhline(0, color="k", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Window size (km, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=9)
fig.suptitle(f"Region '{REGION}', look-back {LOOKBACK} y, {len(used_years)} years "
             f"(line = median, band = 25-75 % of years)")
plt.tight_layout()
finish(fig, f"step08_fuel_lookback{LOOKBACK}.png")

# Save the numbers so run_all.py can compare look-back windows and regions
os.makedirs(RESULTS_DIR, exist_ok=True)
np.savez(os.path.join(RESULTS_DIR, f"step08_lookback{LOOKBACK}.npz"),
         km=np.array(km), names=np.array(names), years=np.array(used_years),
         **{f"diff_{i}": summary[name] for i, name in enumerate(names)},
         **{f"skill_{i}": skill_summary[name] for i, name in enumerate(names)})