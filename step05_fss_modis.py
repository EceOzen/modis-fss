"""
Step 5: first real FSS on MODIS burned area (MCD64A1, Collection 6.1).

Question: does a naive "climatology" fire forecast put fire in the right
place, and at what spatial scale?

  Observation : pixels that burned in the TARGET_YEAR fire season
  Forecasts   :
    A1  climatology        - fraction of past years each pixel burned (probability)
    A2  smoothed climatology - same, spatially smoothed (fires rarely hit the
                              exact same pixel twice; smoothing spreads the
                              "fire-prone area" signal)
    C   frequency-matched  - A2 thresholded to the observed number of burned pixels
    P   persistence        - last year's burned area (expected to be poor:
                              burned land rarely burns again next year)
    R   random             - same number of pixels as observed, scattered randomly

Data source: Microsoft Planetary Computer (free, no account needed).

Install (inside your conda env):
  conda install -c conda-forge numpy scipy matplotlib pystac-client planetary-computer odc-stac -y

Settings live in config.py (keep it in the same folder). The first run for a
region downloads data and saves it to a region-specific cache file; later
runs reuse it.
"""
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, gaussian_filter

# ---------------------------------------------------------------------------
# Settings: all in config.py (region, years, season, resolution, MIN_EVENTS)
# ---------------------------------------------------------------------------
from config import (REGION, BBOX, FIRST_YEAR, LAST_YEAR, TARGET_YEAR,
                    TRAIN_YEARS, SEASON, CRS, RES, SMOOTH_PX, MIN_EVENTS,
                    CACHE_FILE, RNG_SEED, finish)


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_burn_date():
    """Return (burn_date[t, y, x], years[t], months[t]) as numpy arrays.

    MCD64A1 Burn_Date encoding:
      1..366 -> day of year the pixel burned
      0      -> not burned
      < 0    -> no valid observation (unmapped or water)
    """
    if os.path.exists(CACHE_FILE):
        print(f"Using cached data: {CACHE_FILE}")
        d = np.load(CACHE_FILE)
        if "bbox" in d and not np.allclose(d["bbox"], BBOX):
            raise RuntimeError(f"{CACHE_FILE} was made for bbox {d['bbox']}, "
                               f"but config says {BBOX}. Delete the file to re-download.")
        return d["burn_date"], d["years"], d["months"]

    import pystac_client
    import planetary_computer
    import odc.stac

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=["modis-64A1-061"],
        bbox=BBOX,
        datetime=f"{FIRST_YEAR}-01-01/{LAST_YEAR}-12-31",
    )
    all_items = list(search.items())
    print(f"Search returned {len(all_items)} STAC items (all months).")

    # Monthly MODIS items often have no single `datetime`, only a
    # start_datetime / end_datetime range. Use the start date as the item's
    # date so that month filtering and odc.stac grouping both work.
    items = []
    for it in all_items:
        dt = it.datetime or it.common_metadata.start_datetime
        if dt is None:
            continue
        it.datetime = dt
        if dt.month in SEASON:
            items.append(it)
    print(f"Kept {len(items)} items in season months {SEASON}.")

    # Which (year, month) combinations does the catalogue have at all?
    found = {(it.datetime.year, it.datetime.month) for it in items}
    expected = {(y, m) for y in range(FIRST_YEAR, LAST_YEAR + 1) for m in SEASON}
    missing = sorted(expected - found)
    if missing:
        print(f"  Not in catalogue for this bbox: {missing}")
    print(f"Downloading region '{REGION}' {BBOX}...")
    if not items:
        raise RuntimeError("No items left after filtering; check BBOX / years.")

    ds = odc.stac.load(
        items,
        bands=["Burn_Date"],
        bbox=BBOX,
        crs=CRS,
        resolution=RES,
        resampling="nearest",      # categorical data: never interpolate
        groupby="solar_day",       # merge MODIS tiles of the same month
        # Mark pixels outside tile coverage as invalid, not as "unburned"
        stac_cfg={"modis-64A1-061": {"assets": {"Burn_Date": {"nodata": -9999}}}},
    )
    burn_date = ds["Burn_Date"].values.astype(np.int16)
    years = ds.time.dt.year.values
    months = ds.time.dt.month.values
    np.savez_compressed(CACHE_FILE, burn_date=burn_date, years=years,
                        months=months, bbox=np.array(BBOX))
    print(f"Saved {burn_date.shape} to {CACHE_FILE}")
    return burn_date, years, months


def check_months(years, months):
    """Print years whose fire season is incomplete. Returns {year: [missing months]}."""
    gaps = {}
    for y in range(FIRST_YEAR, LAST_YEAR + 1):
        have = set(months[years == y].tolist())
        miss = [m for m in SEASON if m not in have]
        if miss:
            gaps[y] = miss
    if gaps:
        print("Incomplete fire seasons (year: missing months):")
        for y, miss in gaps.items():
            print(f"  {y}: {miss}")
    else:
        print("All fire-season months present.")
    return gaps


# ---------------------------------------------------------------------------
# 2. Build observation and forecasts
# ---------------------------------------------------------------------------
def burned_in_season(burn_date, years, months, year):
    """Binary map: did the pixel burn in any season month of `year`?
    Also returns a validity mask: pixel had a valid observation in every month."""
    sel = (years == year) & np.isin(months, SEASON)
    if not sel.any():
        raise ValueError(f"No data for year {year}")
    bd = burn_date[sel]
    burned = (bd > 0).any(axis=0).astype(float)
    valid = (bd >= 0).all(axis=0)
    return burned, valid


def build_fields(burn_date, years, months):
    obs, valid = burned_in_season(burn_date, years, months, TARGET_YEAR)

    # Climatology: fraction of training years in which each pixel burned
    stack = []
    for y in TRAIN_YEARS:
        b, v = burned_in_season(burn_date, years, months, y)
        stack.append(np.where(v, b, np.nan))
    with warnings.catch_warnings():
        # Pixels that are never valid (e.g. water) give an all-NaN mean; fine.
        warnings.simplefilter("ignore", RuntimeWarning)
        clim = np.nanmean(np.array(stack), axis=0)
    clim = np.nan_to_num(clim, nan=0.0)

    clim_smooth = gaussian_filter(clim, sigma=SMOOTH_PX)

    persistence, _ = burned_in_season(burn_date, years, months, TARGET_YEAR - 1)

    # Keep everything inside the valid area only
    for f in (obs, clim, clim_smooth, persistence):
        f[~valid] = 0.0
    return obs, valid, clim, clim_smooth, persistence


def frequency_match(prob, obs, valid):
    """Binary forecast with exactly as many fire pixels as the observation."""
    k = int(obs[valid].sum())
    p = prob[valid]
    if k == 0:
        raise ValueError("No burned pixels observed in the target year.")
    thr = np.sort(p)[::-1][k - 1]
    if thr <= 0:
        print("  Warning: fewer non-zero forecast pixels than observed fire "
              "pixels; frequency matching cannot remove all bias.")
        thr = np.min(p[p > 0])
    out = ((prob >= thr) & valid).astype(float)
    return out, thr


def random_forecast(obs, valid, seed=RNG_SEED):
    """Same number of fire pixels as observed, scattered at random (valid area)."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(valid)
    pick = rng.choice(idx, size=int(obs[valid].sum()), replace=False)
    out = np.zeros(obs.size)
    out[pick] = 1.0
    return out.reshape(obs.shape)


# ---------------------------------------------------------------------------
# 3. Masked FSS
# ---------------------------------------------------------------------------
def fss_masked(obs, fcst, valid, n):
    """FSS that ignores invalid pixels (water, unmapped, outside coverage).

    Instead of treating invalid pixels as "no fire", each window fraction is
    computed only over the valid pixels inside that window:
        fraction = sum(field * valid) / sum(valid)
    """
    v = valid.astype(float)
    count = uniform_filter(v, size=n, mode="constant")
    ok = valid & (count > 0)
    P_o = uniform_filter(obs * v, size=n, mode="constant")[ok] / count[ok]
    P_f = uniform_filter(fcst * v, size=n, mode="constant")[ok] / count[ok]
    mse = np.mean((P_f - P_o) ** 2)
    mse_ref = np.mean(P_f ** 2) + np.mean(P_o ** 2)
    if mse_ref == 0:
        return np.nan
    return 1 - mse / mse_ref


# ---------------------------------------------------------------------------
# 4. Run
# ---------------------------------------------------------------------------
def main():
    burn_date, years, months = load_burn_date()
    gaps = check_months(years, months)
    if TARGET_YEAR in gaps:
        print(f"  Warning: target year {TARGET_YEAR} misses months {gaps[TARGET_YEAR]}; "
              f"its burned area is likely underestimated.")
    obs, valid, clim, clim_smooth, persistence = build_fields(burn_date, years, months)
    matched, thr = frequency_match(clim_smooth, obs, valid)
    rand = random_forecast(obs, valid)

    k = int(obs[valid].sum())
    print(f"\nGrid: {obs.shape[0]} x {obs.shape[1]} px at {RES} m, "
          f"valid pixels: {valid.mean():.1%}")
    print(f"Observed burned pixels ({TARGET_YEAR}): {k}  "
          f"({obs[valid].mean():.2%} of valid area)")
    print(f"Climatology: {(clim[valid] > 0).sum()} pixels ever burned in "
          f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}, expected burned px = {clim[valid].sum():.0f}")
    print(f"Persistence ({TARGET_YEAR - 1}) burned pixels: {int(persistence[valid].sum())}")
    print(f"Frequency-matched threshold on smoothed climatology: {thr:.4f}")
    if k < MIN_EVENTS:
        print(f"  Warning: only {k} burned pixels (< MIN_EVENTS = {MIN_EVENTS}); "
              f"FSS will be unstable for this year.")

    forecasts = {
        "A1 climatology (prob)": clim,
        f"A2 smoothed clim (sigma={SMOOTH_PX}px)": clim_smooth,
        "C  frequency-matched": matched,
        f"P  persistence ({TARGET_YEAR - 1})": persistence,
        "R  random": rand,
    }

    max_n = min(obs.shape)
    windows = [1, 3, 5, 9, 15, 25, 41, 61, 81, 101, 151, 201]
    windows = [n for n in windows if n <= max_n]

    # --- Maps ---
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    show = [(obs, f"Observed burned {TARGET_YEAR}", "Reds", 1),
            (clim, "A1 climatology", "viridis", None),
            (clim_smooth, "A2 smoothed climatology", "viridis", None),
            (matched, "C frequency-matched", "Reds", 1)]
    for i, (img, title, cmap, vmax) in enumerate(show):
        a = fig.add_subplot(2, 4, i + 1)
        img = np.where(valid, img, np.nan)
        a.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
        if i > 0:
            a.contour(obs, levels=[0.5], colors="w" if cmap == "viridis" else "k",
                      linewidths=0.5)
        a.set_title(title, fontsize=10)
        a.set_xticks([]); a.set_yticks([])

    # --- FSS curves ---
    ax = fig.add_subplot(2, 1, 2)
    f0 = obs[valid].mean()
    print("\nFSS by window size (km):")
    print("  " + " ".join(f"{n * RES / 1000:>6.0f}" for n in windows))
    for label, fcst in forecasts.items():
        scores = [fss_masked(obs, fcst, valid, n) for n in windows]
        ax.plot([n * RES / 1000 for n in windows], scores, marker="o", label=label)
        print("  " + " ".join(f"{s:6.3f}" for s in scores) + f"   {label}")
    ax.axhline(0.5 + f0 / 2, color="grey", ls="--", lw=1)
    ax.text(windows[-1] * RES / 1000, 0.5 + f0 / 2 + 0.02, "0.5 + f0/2",
            ha="right", color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("Window size (km, log scale)")
    ax.set_ylabel("FSS")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"MCD64A1, region '{REGION}', fire season {TARGET_YEAR}")
    ax.legend(fontsize=9, loc="upper left")
    finish(fig, f"step05_single_year_{TARGET_YEAR}.png")


if __name__ == "__main__":
    main()