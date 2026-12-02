"""
Step 9: significance testing for the FSS results.

Following Nerozzi & Tomozeiu (2026, EGUsphere preprint), we:
  1. state the null hypothesis explicitly,
  2. build its distribution by Monte Carlo simulation matched to our setting,
  3. control false positives across several window sizes with a joint
     max-statistic test (Westfall & Young 1993),
  4. do NOT use reference values such as 0.5 + f0/2 as significance thresholds.

NULL HYPOTHESIS (per year, per forecast):
  "The forecast map is no better placed than the same map shifted to a
   random location."
  We shift the forecast's underlying weight map by a random offset of at least
  MIN_SHIFT pixels (wrapping around the edges), then rebuild the forecast with
  exactly the same procedure (frequency matching or scaling to the observed
  total). This keeps the spatial structure of both the forecast and the fires
  (their clustering) and only breaks the correspondence between them.
  Unlike scattering single pixels at random, this null is not unfairly easy.

TESTS
  a) per year and window: one-sided Monte Carlo p-values,
       p_better = P(null FSS >= observed FSS)
       p_worse  = P(null FSS <= observed FSS)
  b) per year, joint over all windows (max-statistic): "is there any scale
     at which the forecast is better (or worse) than chance?"
  c) across years: sign test and Wilcoxon signed-rank test on
     FSS(forecast) - FSS(uniform). Years are not fully independent (same
     region, overlapping look-back windows), so read these as indicative.

Reuses the cache from step 5 for the region set in config.py.
Requirements: numpy scipy matplotlib
"""
import os
import csv
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, gaussian_filter
from scipy.stats import binomtest, wilcoxon

from config import (REGION, CACHE_FILE, SEASON, FIRST_YEAR, LAST_YEAR,
                    RES, SMOOTH_PX, MIN_EVENTS, RESULTS_DIR, RNG_SEED, finish)

LOOKBACK = int(os.environ.get("FSS_LOOKBACK", "10"))
N_SHIFTS = int(os.environ.get("FSS_SHIFTS", "99"))   # Monte Carlo samples
MIN_SHIFT = 50                                        # pixels (= km at 1 km)
WINDOWS = [1, 5, 15, 25, 51, 101]
ALPHA = 0.05
RES_KM = RES / 1000


# --- Helpers ------------------------------------------------------------------
def burned_in_season(burn_date, years, months, year):
    sel = (years == year) & np.isin(months, SEASON)
    bd = burn_date[sel]
    return (bd > 0).any(axis=0), (bd >= 0).all(axis=0)


def scale_to_total(weight, k, valid):
    w = np.where(valid, weight, 0.0)
    return np.clip(w * k / w.sum(), 0, 1)


def frequency_match(prob, k, valid):
    p = np.where(valid, prob, -np.inf)[valid]
    thr = np.sort(p)[::-1][k - 1]
    if thr <= 0:
        thr = np.min(p[p > 0])
    return ((prob >= thr) & valid).astype(float)


class FSSScorer:
    """Precomputes everything that depends only on the observation, so each
    forecast costs one filter per window."""

    def __init__(self, obs, valid, windows):
        self.v = valid.astype(float)
        self.windows = windows
        self.parts = []
        for n in windows:
            count = uniform_filter(self.v, size=n, mode="constant")
            ok = valid & (count > 0)
            P_o = uniform_filter(obs * self.v, size=n, mode="constant")[ok] / count[ok]
            self.parts.append((n, count, ok, P_o, np.mean(P_o ** 2)))

    def __call__(self, fcst):
        out = []
        for n, count, ok, P_o, mean_po2 in self.parts:
            P_f = uniform_filter(fcst * self.v, size=n, mode="constant")[ok] / count[ok]
            ref = np.mean(P_f ** 2) + mean_po2
            out.append(np.nan if ref == 0 else 1 - np.mean((P_f - P_o) ** 2) / ref)
        return np.array(out)


def random_offsets(shape, n, rng):
    """Random (dy, dx) offsets with at least MIN_SHIFT pixels in one direction."""
    H, W = shape
    offsets = []
    while len(offsets) < n:
        dy, dx = rng.integers(-H // 2, H // 2), rng.integers(-W // 2, W // 2)
        if max(abs(dy), abs(dx)) >= MIN_SHIFT:
            offsets.append((dy, dx))
    return offsets


def joint_p(obs_vals, null_vals, better=True):
    """Max-statistic joint p-value across windows (Westfall-Young style).
    Each window is standardised by its own null mean and sd, then we take the
    max (better) or min (worse) across windows."""
    mu = null_vals.mean(axis=0)
    sd = null_vals.std(axis=0) + 1e-12
    z_obs = (obs_vals - mu) / sd
    z_null = (null_vals - mu) / sd
    if better:
        t_obs, t_null = np.nanmax(z_obs), np.nanmax(z_null, axis=1)
        return (1 + np.sum(t_null >= t_obs)) / (len(t_null) + 1)
    t_obs, t_null = np.nanmin(z_obs), np.nanmin(z_null, axis=1)
    return (1 + np.sum(t_null <= t_obs)) / (len(t_null) + 1)


# --- Load ---------------------------------------------------------------------
d = np.load(CACHE_FILE)
burn_date, years, months = d["burn_date"], d["years"], d["months"]
per_year = {y: burned_in_season(burn_date, years, months, y)
            for y in range(FIRST_YEAR, LAST_YEAR + 1)
            if np.any((years == y) & np.isin(months, SEASON))}
rng = np.random.default_rng(RNG_SEED)

names = ["C climatology", "F fuel mask", "G fuel age"]
rows = []                      # one row per (year, forecast, window) for the CSV
pb = {nm: [] for nm in names}  # per-year arrays of p_better over windows
pw = {nm: [] for nm in names}  # per-year arrays of p_worse
diff_u = {nm: [] for nm in names}
joint = {nm: [] for nm in names}
used_years = []

print(f"Region '{REGION}', look-back {LOOKBACK} y, {N_SHIFTS} random shifts "
      f"(>= {MIN_SHIFT} px) per year and forecast")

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

    tsf = np.full(obs.shape, LOOKBACK, dtype=float)
    for y in past_years:
        tsf[per_year[y][0]] = Y - y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clim = np.nanmean([np.where(per_year[y][1], per_year[y][0], np.nan)
                           for y in per_year if y < Y], axis=0)
    clim = gaussian_filter(np.nan_to_num(clim), sigma=SMOOTH_PX)

    # Each forecast = (weight map, builder). Shifting acts on the weight map.
    forecasts = {
        "C climatology": (clim, lambda w: frequency_match(w, k, valid)),
        "F fuel mask":   ((tsf >= LOOKBACK).astype(float),
                          lambda w: scale_to_total(w, k, valid)),
        "G fuel age":    (tsf / LOOKBACK, lambda w: scale_to_total(w, k, valid)),
    }

    score = FSSScorer(obs, valid, WINDOWS)
    fss_U = score(scale_to_total(np.ones_like(obs), k, valid))
    offsets = random_offsets(obs.shape, N_SHIFTS, rng)

    for nm, (weight, build) in forecasts.items():
        observed = score(build(weight))
        null = np.array([score(build(np.roll(weight, off, axis=(0, 1))))
                         for off in offsets])
        p_better = (1 + np.sum(null >= observed, axis=0)) / (N_SHIFTS + 1)
        p_worse = (1 + np.sum(null <= observed, axis=0)) / (N_SHIFTS + 1)
        pb[nm].append(p_better)
        pw[nm].append(p_worse)
        diff_u[nm].append(observed - fss_U)
        joint[nm].append((joint_p(observed, null, True), joint_p(observed, null, False)))
        for i, n in enumerate(WINDOWS):
            rows.append([Y, nm, n * RES_KM, observed[i], np.median(null[:, i]),
                         np.percentile(null[:, i], 5), np.percentile(null[:, i], 95),
                         p_better[i], p_worse[i], observed[i] - fss_U[i]])
    used_years.append(Y)
    print(f"  {Y}: done ({k} burned px)")

if not used_years:
    raise SystemExit("No eligible years. Lower LOOKBACK or MIN_EVENTS.")

# --- a) + b) Per-year summary -------------------------------------------------
print(f"\nPer-year shift test, {len(used_years)} years: {used_years}")
print(f"Number of years significant at alpha = {ALPHA} (better / worse than shifted map):")
print(" " * 16 + "  ".join(f"{n * RES_KM:>7.0f}km" for n in WINDOWS) + "    joint (any scale)")
for nm in names:
    b = (np.array(pb[nm]) < ALPHA).sum(axis=0)
    w = (np.array(pw[nm]) < ALPHA).sum(axis=0)
    jb = sum(j[0] < ALPHA for j in joint[nm])
    jw = sum(j[1] < ALPHA for j in joint[nm])
    cells = "  ".join(f"{bi:>3}/{wi:<5}" for bi, wi in zip(b, w))
    print(f"{nm:<16}{cells}    {jb}/{jw}")
print(f"(format: better/worse, out of {len(used_years)} years; "
      f"by chance alone expect ~{ALPHA * len(used_years):.1f} per cell)")

# --- c) Across-year tests vs uniform -------------------------------------------
print("\nAcross years, FSS(forecast) - FSS(uniform): sign test p / Wilcoxon p")
print("(indicative only: years are not independent)")
print(" " * 16 + "  ".join(f"{n * RES_KM:>13.0f}km" for n in WINDOWS))
for nm in names:
    arr = np.array(diff_u[nm])
    cells = []
    for i in range(len(WINDOWS)):
        x = arr[:, i]
        x = x[~np.isnan(x) & (x != 0)]
        n_pos = int((x > 0).sum())
        p_sign = binomtest(n_pos, len(x), 0.5).pvalue if len(x) else np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_wil = wilcoxon(x).pvalue if len(x) >= 6 else np.nan
        cells.append(f"{n_pos:>2}+ {p_sign:.3f}/{p_wil:.3f}")
    print(f"{nm:<16}" + "  ".join(cells))

# --- Save CSV -------------------------------------------------------------------
os.makedirs(RESULTS_DIR, exist_ok=True)
csv_path = os.path.join(RESULTS_DIR, f"step09_significance_lookback{LOOKBACK}.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["year", "forecast", "window_km", "fss", "null_median",
                 "null_p05", "null_p95", "p_better", "p_worse", "fss_minus_uniform"])
    wr.writerows(rows)
print(f"\nTable saved: {csv_path}")

# --- Figure: signed significance heat maps ----------------------------------------
# Colour = -log10(p): positive (blue) if better than chance, negative (red) if worse.
fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 0.45 * len(used_years) + 2),
                         sharey=True)
vmax = -np.log10(1 / (N_SHIFTS + 1))
for ax, nm in zip(axes, names):
    b, w = np.array(pb[nm]), np.array(pw[nm])
    signed = np.where(b < w, -np.log10(b), np.log10(w))
    im = ax.imshow(signed, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for (i, j), val in np.ndenumerate(signed):
        if abs(val) >= -np.log10(ALPHA):
            ax.text(j, i, "*", ha="center", va="center", fontsize=12)
    ax.set_xticks(range(len(WINDOWS)))
    ax.set_xticklabels([f"{n * RES_KM:.0f}" for n in WINDOWS])
    ax.set_yticks(range(len(used_years)))
    ax.set_yticklabels(used_years)
    ax.set_xlabel("Window (km)")
    ax.set_title(nm)
cbar = fig.colorbar(im, ax=axes, shrink=0.8)
cbar.set_label("-log10(p): blue = better than shifted map, red = worse")
fig.suptitle(f"Region '{REGION}', look-back {LOOKBACK} y: shift test "
             f"({N_SHIFTS} shifts, * = p < {ALPHA})")
finish(fig, f"step09_significance_lookback{LOOKBACK}.png")