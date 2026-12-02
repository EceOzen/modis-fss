"""
Shared settings for steps 5-8. Change REGION here, nothing else.

Each region gets its own cache file, so switching regions never reuses
another region's data by accident.

run_all.py overrides REGION (and LOOKBACK in step 8) through environment
variables, so you never need to edit this file between runs.
"""
import os

# Candidate regions: [lon_min, lat_min, lon_max, lat_max]
REGIONS = {
    # Episodic: rarely burns, then huge years (2005, 2013, 2023)
    "quebec":      [-79.5, 48.5, -73.5, 51.5],
    # Great Slave Lake, west/north shore (Fort Providence / Behchoko area)
    "nwt":         [-121.0, 60.0, -114.0, 63.0],
    # Northern Alberta: Wood Buffalo, Fort McMurray (2016), Chuckegg Creek (2019)
    "n_alberta":   [-118.5, 56.0, -110.5, 59.5],
    # Northern Saskatchewan: La Ronge area
    "n_sask":      [-109.5, 55.0, -102.0, 58.0],
    # BC interior: Cariboo / Chilcotin / Kamloops
    "bc_interior": [-126.0, 50.0, -119.0, 53.5],
}

# Default region when running a step by hand; run_all.py sets FSS_REGION.
REGION = os.environ.get("FSS_REGION", "n_sask")
BBOX = REGIONS[REGION]

FIRST_YEAR = 2003
LAST_YEAR = 2023
TARGET_YEAR = 2023                     # step 5: single-year analysis
TRAIN_YEARS = list(range(FIRST_YEAR, TARGET_YEAR))
SEASON = [5, 6, 7, 8, 9]               # fire season months (May-September)

CRS = "EPSG:3978"                      # Canada Atlas Lambert (metres)
RES = 1000                             # pixel size in metres (MODIS native: ~500 m)
SMOOTH_PX = 5                          # Gaussian sigma for smoothed climatology

# A year is only scored if at least this many pixels burned.
# With very few events FSS is unstable: a shift of a few pixels flips the result.
MIN_EVENTS = 500

CACHE_FILE = f"mcd64a1_{REGION}_{FIRST_YEAR}_{LAST_YEAR}.npz"
RNG_SEED = 0

# Figures are saved here (one folder per region)
RESULTS_DIR = os.path.join("results", REGION)
# Show figure windows? run_all.py sets FSS_SHOW=0 so runs don't block.
SHOW_PLOTS = os.environ.get("FSS_SHOW", "1") == "1"


def finish(fig, name):
    """Save a figure to RESULTS_DIR/name, then show it (or close it)."""
    import matplotlib.pyplot as plt
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Figure saved: {path}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)