"""
Step 7: do fires avoid recently burned land? (fuel-limitation test)

Hypothesis: in boreal forest, land that burned recently has little fuel left,
so new fires rarely re-burn it. That would explain why a past-fire
climatology places fire WORSE than random (steps 5-6).

Test, for each target year Y and look-back window N years:
  landscape share = fraction of the landscape that burned in [Y-N, Y-1]
  fire share      = fraction of year-Y burned pixels that ALSO burned in [Y-N, Y-1]
  selection ratio = fire share / landscape share

  ratio = 1  -> fires ignore burn history (as if random)
  ratio < 1  -> fires avoid recently burned land  (supports the hypothesis)
  ratio > 1  -> fires prefer previously burned land

If fuel recovers over time, the ratio should be lowest for short N and
creep towards 1 as N grows.

Reuses the cache from step 5 for the region set in config.py.
Requirements: numpy matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt

from config import (REGION, CACHE_FILE, SEASON, FIRST_YEAR, LAST_YEAR,
                    MIN_EVENTS, finish)

Y_MAX = 1.5      # clip the y axis: single years with tiny denominators can hit 20+

LOOKBACKS = [1, 2, 3, 5, 10, 15, 20]     # N, in years


def burned_in_season(burn_date, years, months, year):
    sel = (years == year) & np.isin(months, SEASON)
    bd = burn_date[sel]
    return (bd > 0).any(axis=0), (bd >= 0).all(axis=0)


d = np.load(CACHE_FILE)
burn_date, years, months = d["burn_date"], d["years"], d["months"]
per_year = {y: burned_in_season(burn_date, years, months, y)
            for y in range(FIRST_YEAR, LAST_YEAR + 1)
            if np.any((years == y) & np.isin(months, SEASON))}

results = {}     # year -> {N: ratio}
print(f"Region '{REGION}'. Selection ratio = fire share / landscape share")
print("Year   burned  " + "  ".join(f"N={n:<4}" for n in LOOKBACKS))
for Y, (burned_Y, valid_Y) in per_year.items():
    if burned_Y[valid_Y].sum() < MIN_EVENTS:
        continue
    row = {}
    for N in LOOKBACKS:
        past_years = range(Y - N, Y)
        if Y - N < FIRST_YEAR or any(y not in per_year for y in past_years):
            continue
        past = np.zeros_like(burned_Y)
        valid = valid_Y.copy()
        for y in past_years:
            b, v = per_year[y]
            past |= b
            valid &= v                     # only pixels observed in every year used
        landscape_share = past[valid].mean()
        fire_share = past[valid & burned_Y].mean()
        if landscape_share > 0:
            row[N] = fire_share / landscape_share
    if row:
        results[Y] = row
        k = int(burned_Y[valid_Y].sum())
        cells = "  ".join(f"{row[n]:6.2f}" if n in row else "     -" for n in LOOKBACKS)
        print(f"{Y}  {k:>7}  {cells}")

# Median ratio across years for each N
print("\nMedian across years:")
med = {}
for N in LOOKBACKS:
    vals = [r[N] for r in results.values() if N in r]
    if vals:
        med[N] = np.median(vals)
        print(f"  N={N:>2}: {med[N]:.2f}   (from {len(vals)} years)")

# --- Plot ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
for Y, row in results.items():
    ns = sorted(row)
    ax.plot(ns, [row[n] for n in ns], color="grey", alpha=0.4, lw=1)
ax.plot(sorted(med), [med[n] for n in sorted(med)], color="firebrick",
        marker="o", lw=2.5, label="median across years")
ax.axhline(1, color="k", ls="--", lw=1)
ax.text(LOOKBACKS[-1], 1.02, "no preference (random)", ha="right", va="bottom")
ax.set_xlabel("Look-back window N (years)")
ax.set_ylabel("Selection ratio (fire share / landscape share)")
ax.set_title(f"Region '{REGION}': do fires re-burn recently burned land?\n"
             f"(grey = individual years, < 1 = avoidance, y axis clipped at {Y_MAX})")
ax.set_ylim(0, Y_MAX)
ax.legend()
plt.tight_layout()
finish(fig, "step07_reburn.png")