"""
Step 11: conditional on ignition - scoring fire SHAPE models, fire by fire.

This mimics the problem discussed on the Nov 17 call: once you know where a
fire started, did the model get its size, extent and placement right? And
can a score tell apart models that are systematically too small or too big?

Fire events (from MODIS MCD64A1):
  - burned pixels of one fire season are grouped into connected patches;
    each patch is one "fire event" (large complexes may merge several fires)
  - ignition = pixel with the earliest burn day (centre of the earliest
    pixels if several share the same day)

Shape models, all simple discs (so differences are about size and placement):
  disc_half    area = 0.5 x observed, centred on the ignition   (too small)
  disc_true    area = observed,       centred on the ignition   (right size)
  disc_double  area = 2 x observed,   centred on the ignition   (too big)
  disc_clim    area = median fire size of OTHER years, at ignition
               (a model that does not know how big this fire will get)
  disc_oracle  area = observed, centred on the fire's centroid
               (best possible disc: right size AND right centre)

Each fire is scored in its own local window. Other fires in that window are
masked out, so they cannot help or hurt.

Fires are skipped if they touch the edge of the region (the observed fire is
cut off) or if their local window would stick out of the region (the discs
would be cut off and lose area). The number skipped is printed.

Outputs (results/<region>/):
  step11_conditional_fires.csv   one row per fire x model x window
  step11_conditional_summary.png median FSS curves + ranking + size test
  step11_examples.png            a few fires with their discs

Reuses the cache from step 5 for the region set in config.py.
Requirements: numpy scipy matplotlib
"""
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, label

from config import (REGION, CACHE_FILE, SEASON, FIRST_YEAR, LAST_YEAR, RES,
                    RESULTS_DIR, finish)

MIN_FIRE_PX = 50                       # ignore fires smaller than this (pixels = km2)
WINDOWS = [1, 3, 5, 9, 15, 25, 51]     # pixels
PAD = 10                               # extra pixels around each fire's local window
MODELS = ["disc_half", "disc_true", "disc_double", "disc_clim", "disc_oracle"]
RES_KM = RES / 1000


# --- Helpers --------------------------------------------------------------------
def fss_masked(obs, fcst, valid, n):
    v = valid.astype(float)
    count = uniform_filter(v, size=n, mode="constant")
    ok = valid & (count > 0)
    P_o = uniform_filter(obs * v, size=n, mode="constant")[ok] / count[ok]
    P_f = uniform_filter(fcst * v, size=n, mode="constant")[ok] / count[ok]
    ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)
    return np.nan if ref == 0 else 1 - np.mean((P_f - P_o) ** 2) / ref


def disc(shape, cy, cx, area):
    """Binary disc of the given area (pixels) centred at (cy, cx)."""
    r = np.sqrt(area / np.pi)
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (((y - cy) ** 2 + (x - cx) ** 2) <= r * r).astype(float)


def season_fires(burn_date, years, months, year):
    """Return (labels, burn_doy, valid) for one fire season."""
    sel = (years == year) & np.isin(months, SEASON)
    bd = burn_date[sel]
    doy = np.where(bd > 0, bd, 9999).min(axis=0)
    burned = doy < 9999
    valid = (bd >= 0).all(axis=0)
    labels, _ = label(burned, structure=np.ones((3, 3)))   # 8-connectivity
    return labels, doy, valid


# --- 1. Collect fire events -----------------------------------------------------
d = np.load(CACHE_FILE)
burn_date, years, months = d["burn_date"], d["years"], d["months"]

events = []        # dicts with geometry per fire
for Y in range(FIRST_YEAR, LAST_YEAR + 1):
    if not np.any((years == Y) & np.isin(months, SEASON)):
        continue
    labels, doy, valid = season_fires(burn_date, years, months, Y)
    sizes = np.bincount(labels.ravel())
    for lab_id in np.flatnonzero(sizes >= MIN_FIRE_PX):
        if lab_id == 0:
            continue
        ys, xs = np.nonzero(labels == lab_id)
        d_fire = doy[ys, xs]
        first = d_fire == d_fire.min()
        # ignition: earliest-day pixel closest to the centre of all earliest pixels
        my, mx = ys[first].mean(), xs[first].mean()
        k = np.argmin((ys[first] - my) ** 2 + (xs[first] - mx) ** 2)
        events.append(dict(year=Y, lab=lab_id, area=len(ys),
                           ign=(ys[first][k], xs[first][k]),
                           centroid=(ys.mean(), xs.mean()),
                           ys=ys, xs=xs, labels=labels, valid=valid))
print(f"Region '{REGION}': {len(events)} fire events >= {MIN_FIRE_PX} px "
      f"in {FIRST_YEAR}-{LAST_YEAR}")
if not events:
    raise SystemExit("No fire events found.")

# Median fire size of OTHER years (for disc_clim, no peeking at the same year)
areas_by_year = {}
for e in events:
    areas_by_year.setdefault(e["year"], []).append(e["area"])

# --- 2. Score every fire ----------------------------------------------------------
rows = []
scores = {m: [] for m in MODELS}        # per fire: array over WINDOWS (NaN if too big)
bias = {m: [] for m in MODELS}          # forecast area / observed area
examples = []
H, W = burn_date.shape[1:]
skipped_edge, skipped_window, scored = 0, 0, []

for e in events:
    if (e["ys"].min() == 0 or e["xs"].min() == 0 or
            e["ys"].max() == H - 1 or e["xs"].max() == W - 1):
        skipped_edge += 1                      # fire cut off by the region edge
        continue
    other = [a for y, a_list in areas_by_year.items() if y != e["year"] for a in a_list]
    clim_area = float(np.median(other)) if other else e["area"]
    A = e["area"]

    # Local window: must hold the fire and the biggest disc around the ignition
    iy, ix = e["ign"]
    reach = max(np.max(np.hypot(e["ys"] - iy, e["xs"] - ix)),
                np.sqrt(max(2 * A, clim_area) / np.pi))
    half = int(np.ceil(reach)) + PAD
    if iy - half < 0 or ix - half < 0 or iy + half + 1 > H or ix + half + 1 > W:
        skipped_window += 1                    # discs would be cut off
        continue
    y0, y1 = iy - half, iy + half + 1
    x0, x1 = ix - half, ix + half + 1
    scored.append(e)
    lab_box = e["labels"][y0:y1, x0:x1]
    obs = (lab_box == e["lab"]).astype(float)
    valid = e["valid"][y0:y1, x0:x1] & ((lab_box == 0) | (lab_box == e["lab"]))
    shape = obs.shape
    ly, lx = iy - y0, ix - x0
    cy, cx = e["centroid"][0] - y0, e["centroid"][1] - x0

    fc = {
        "disc_half":   disc(shape, ly, lx, 0.5 * A),
        "disc_true":   disc(shape, ly, lx, A),
        "disc_double": disc(shape, ly, lx, 2 * A),
        "disc_clim":   disc(shape, ly, lx, clim_area),
        "disc_oracle": disc(shape, cy, cx, A),
    }
    for m, f in fc.items():
        f *= valid
        vals = []
        for n in WINDOWS:
            s = fss_masked(obs, f, valid, n) if n <= min(shape) else np.nan
            vals.append(s)
            rows.append([REGION, e["year"], e["lab"], A, m, n * RES_KM, s,
                         f.sum() / A])
        scores[m].append(vals)
        bias[m].append(f.sum() / A)
    if len(examples) < 6 and A > 300:
        examples.append((e, obs, valid, fc))

scores = {m: np.array(v) for m, v in scores.items()}

# --- 3. Summary table -----------------------------------------------------------------
n_fires = len(scored)
print(f"Scored {n_fires} fires; skipped {skipped_edge} touching the region edge "
      f"and {skipped_window} whose local window would leave the region.")
if n_fires == 0:
    raise SystemExit("No fires left to score.")
print(f"\nMedian FSS across {n_fires} fires (window in km):")
print(" " * 13 + "  ".join(f"{n * RES_KM:>6.0f}" for n in WINDOWS) + "   area ratio")
for m in MODELS:
    med = np.nanmedian(scores[m], axis=0)
    print(f"{m:<13}" + "  ".join(f"{v:6.3f}" for v in med)
          + f"   {np.median(bias[m]):6.2f}")

# Which ignition-based model is best per fire? (oracle excluded: it cheats)
contenders = ["disc_half", "disc_true", "disc_double", "disc_clim"]
print("\nShare of fires where each model scores best (oracle excluded):")
print(" " * 13 + "  ".join(f"{n * RES_KM:>6.0f}" for n in WINDOWS))
stack = np.stack([scores[m] for m in contenders])        # models x fires x windows
filled = np.where(np.isnan(stack), -np.inf, stack)
best = np.argmax(filled, axis=0)                         # fires x windows
has_data = ~np.all(np.isnan(stack), axis=0)
for i, m in enumerate(contenders):
    share = [(best[:, j][has_data[:, j]] == i).mean() for j in range(len(WINDOWS))]
    print(f"{m:<13}" + "  ".join(f"{100 * s:5.0f}%" for s in share))

# The size test: half vs double are equally wrong in size (ratio 2), but in
# opposite directions. FSS at the largest window treats them the same.
j_big = max(j for j in range(len(WINDOWS)) if np.isfinite(np.nanmedian(scores["disc_half"][:, j])))
print(f"\nAt the largest window ({WINDOWS[j_big] * RES_KM:.0f} km): "
      f"median FSS half = {np.nanmedian(scores['disc_half'][:, j_big]):.3f}, "
      f"double = {np.nanmedian(scores['disc_double'][:, j_big]):.3f} "
      f"(theory for a 2x size error with full overlap: 2r/(1+r^2) = 0.800)")
print("FSS measures HOW WRONG the size is, not in which direction: "
      "report the area ratio alongside it.")

# --- 4. Save CSV ------------------------------------------------------------------------
os.makedirs(RESULTS_DIR, exist_ok=True)
csv_path = os.path.join(RESULTS_DIR, "step11_conditional_fires.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["region", "year", "fire_id", "area_px", "model", "window_km",
                "fss", "area_ratio"])
    w.writerows(rows)
print(f"\nTable saved: {csv_path}")

# --- 5. Figure: summary ----------------------------------------------------------------
km = [n * RES_KM for n in WINDOWS]
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
ax = axes[0]
for m in MODELS:
    arr = scores[m]
    ls = ":" if m == "disc_oracle" else "-"
    line, = ax.plot(km, np.nanmedian(arr, axis=0), marker="o", ls=ls, label=m)
    ax.fill_between(km, np.nanpercentile(arr, 25, axis=0),
                    np.nanpercentile(arr, 75, axis=0), color=line.get_color(), alpha=0.1)
ax.set_xscale("log")
ax.set_ylim(0, 1)
ax.set_xlabel("Window size (km, log scale)")
ax.set_ylabel("FSS (median over fires, band = IQR)")
ax.set_title(f"{n_fires} fires, conditional on ignition")
ax.legend(fontsize=8)

ax = axes[1]
bottom = np.zeros(len(WINDOWS))
for i, m in enumerate(contenders):
    share = np.array([(best[:, j][has_data[:, j]] == i).mean() for j in range(len(WINDOWS))])
    ax.bar([str(int(k)) for k in km], share, bottom=bottom, label=m)
    bottom += share
ax.set_xlabel("Window size (km)")
ax.set_ylabel("Share of fires where model is best")
ax.set_title("Model selection by FSS, per window")
ax.legend(fontsize=8)

ax = axes[2]
for m, marker in [("disc_half", "v"), ("disc_double", "^"), ("disc_true", "o")]:
    ax.scatter(np.array(bias[m]), scores[m][:, j_big], s=8, alpha=0.4,
               marker=marker, label=m)
ax.axhline(0.8, color="grey", ls="--", lw=1)
ax.set_xscale("log")
ax.set_xlabel("Area ratio forecast / observed (log)")
ax.set_ylabel(f"FSS at {km[j_big]:.0f} km")
ax.set_title("Size error: FSS is symmetric, area ratio gives the sign")
ax.legend(fontsize=8)
fig.suptitle(f"Region '{REGION}': scoring fire shape models given the ignition point")
plt.tight_layout()
finish(fig, "step11_conditional_summary.png")

# --- 6. Figure: examples -------------------------------------------------------------------
if examples:
    fig, axes = plt.subplots(1, len(examples), figsize=(3.2 * len(examples), 3.4),
                             squeeze=False)
    colors = {"disc_half": "tab:blue", "disc_true": "tab:green",
              "disc_double": "tab:red", "disc_clim": "tab:purple"}
    for ax, (e, obs, valid, fc) in zip(axes[0], examples):
        ax.imshow(np.where(valid, obs, np.nan), cmap="Greys", vmin=0, vmax=1.5)
        for m, c in colors.items():
            ax.contour(fc[m], levels=[0.5], colors=c, linewidths=1)
        iy, ix = e["ign"]
        ax.set_title(f"{e['year']}, {e['area']} km2", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0][0].legend(handles=[plt.Line2D([], [], color=c, label=m)
                               for m, c in colors.items()],
                      fontsize=7, loc="lower left")
    fig.suptitle(f"Region '{REGION}': observed fire (grey) and disc models at the ignition")
    plt.tight_layout()
    finish(fig, "step11_examples.png")