"""
Step 10: decompose skill into PLACEMENT and FORM.

For a forecast X, uniform reference U and the shifted versions of X (step 9):

  FSS(X) - FSS(U) = [FSS(X) - FSS(X_shifted)]   +   [FSS(X_shifted) - FSS(U)]
      total              placement                        form

  placement : is the map put in the right place? (shifting it to a random
              location would lose this part)
  form      : what does the map's own structure (how concentrated / clumped
              it is) earn or cost, regardless of where it is placed?

FSS(X_shifted) is the median over the random shifts from step 9.
The identity holds for every single year. Across years we plot medians, and
the median of a sum is not exactly the sum of medians, so the three median
lines may not add up perfectly.

Reads every results/<region>/step09_significance_lookback<L>.csv it finds,
so run step 9 first. No new computation on the satellite data.

Requirements: numpy matplotlib
"""
import csv
import glob
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

from config import SHOW_PLOTS

LOOKBACK = int(os.environ.get("FSS_LOOKBACK", "10"))
FORECASTS = ["C climatology", "F fuel mask", "G fuel age"]


def read_region(path):
    """-> {forecast: {window_km: {"total": [...], "placement": [...], "form": [...]}}}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fss = float(r["fss"])
            null_med = float(r["null_median"])
            total = float(r["fss_minus_uniform"])
            fss_u = fss - total
            parts = out[r["forecast"]][float(r["window_km"])]
            parts["total"].append(total)
            parts["placement"].append(fss - null_med)
            parts["form"].append(null_med - fss_u)
    return out


paths = sorted(glob.glob(os.path.join("results", "*",
                                      f"step09_significance_lookback{LOOKBACK}.csv")))
if not paths:
    raise SystemExit("No step 9 results found. Run step 9 first.")
regions = {os.path.basename(os.path.dirname(p)): read_region(p) for p in paths}

# --- Table ------------------------------------------------------------------------
for region, data in regions.items():
    print(f"\nRegion '{region}', look-back {LOOKBACK} y: median across years")
    for fc in FORECASTS:
        if fc not in data:
            continue
        windows = sorted(data[fc])
        print(f"  {fc}")
        print("    window km  " + "  ".join(f"{w:>7.0f}" for w in windows))
        for part in ["total", "placement", "form"]:
            vals = [np.median(data[fc][w][part]) for w in windows]
            print(f"    {part:<10} " + "  ".join(f"{v:+7.3f}" for v in vals))

# --- Figure: rows = regions, columns = forecasts ----------------------------------
colors = {"total": "black", "placement": "tab:blue", "form": "tab:orange"}
labels = {"total": "total  = FSS(X) - FSS(U)",
          "placement": "placement = FSS(X) - FSS(X shifted)",
          "form": "form = FSS(X shifted) - FSS(U)"}
fig, axes = plt.subplots(len(regions), len(FORECASTS),
                         figsize=(5 * len(FORECASTS), 3.8 * len(regions)),
                         squeeze=False, sharex=True)
for i, (region, data) in enumerate(regions.items()):
    for j, fc in enumerate(FORECASTS):
        ax = axes[i][j]
        if fc not in data:
            ax.set_visible(False)
            continue
        windows = sorted(data[fc])
        n_years = len(data[fc][windows[0]]["total"])
        for part in ["total", "placement", "form"]:
            arr = np.array([data[fc][w][part] for w in windows])   # windows x years
            med = np.median(arr, axis=1)
            ax.plot(windows, med, marker="o", color=colors[part],
                    lw=2.5 if part == "total" else 1.8,
                    ls="-" if part == "total" else "--", label=labels[part])
            ax.fill_between(windows, np.percentile(arr, 25, axis=1),
                            np.percentile(arr, 75, axis=1),
                            color=colors[part], alpha=0.12)
        ax.axhline(0, color="grey", lw=1)
        ax.set_xscale("log")
        ax.set_title(f"{region}: {fc} ({n_years} years)", fontsize=10)
        if j == 0:
            ax.set_ylabel("FSS difference (median, band = IQR)")
        if i == len(regions) - 1:
            ax.set_xlabel("Window size (km, log scale)")
axes[0][0].legend(fontsize=8, loc="lower left")
fig.suptitle(f"Where does skill come from? Placement vs. form "
             f"(look-back {LOOKBACK} y; total = placement + form)")
fig.tight_layout()
out = os.path.join("results", f"step10_decomposition_lookback{LOOKBACK}.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nFigure saved: {out}")
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)