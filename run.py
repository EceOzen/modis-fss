"""
Run the whole MODIS FSS pipeline for several regions and look-back windows.

For each region:
  step 5  single-year FSS (downloads the data the first time; later runs use the cache)
  step 6  climatology vs random, year by year
  step 7  re-burn / fuel-limitation test
  step 8  fuel forecasts, once per look-back window
  step 9  significance tests (shift-based Monte Carlo null), one look-back window
  step 10 placement vs. form decomposition, all regions together (at the end)

Outputs (per region, in results/<region>/):
  - every figure as PNG
  - log_<step>.txt with the terminal output of each step
Plus comparison figures in results/:
  - compare_lookback_<region>.png   F and G for each look-back window
  - compare_regions_lookback<L>.png all regions side by side

Usage (inside the conda/venv environment, from this folder):
  python run_all.py
"""
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")                    # no windows: just save files
import matplotlib.pyplot as plt

REGIONS = ["n_sask", "nwt"]              # names from config.REGIONS
LOOKBACKS = [5, 10, 15]
STEPS = [
    ("step05", "step05_fss_modis.py"),
    ("step06", "step06_fss_multiyear.py"),
    ("step07", "step07_reburn.py"),
]
STEP08 = "step08_fuel_forecast.py"
STEP09 = "step09_significance.py"
STEP10 = "step10_decomposition.py"
STEP11 = "step11_conditional_fires.py"
SIGNIF_LOOKBACK = 10                     # step 9 is slower; run it for one look-back


def run(script, region, log_name, extra_env=None):
    """Run one step as a separate process, print and save its output."""
    env = dict(os.environ, FSS_REGION=region, FSS_SHOW="0", MPLBACKEND="Agg",
               PYTHONIOENCODING="utf-8")
    env.update(extra_env or {})
    print(f"\n=== {region}: {log_name} ({script}) ===", flush=True)
    proc = subprocess.run([sys.executable, script], env=env,
                          capture_output=True, text=True, encoding="utf-8")
    output = proc.stdout + (("\n--- errors ---\n" + proc.stderr) if proc.stderr else "")
    print(output)
    out_dir = os.path.join("results", region)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"log_{log_name}.txt"), "w", encoding="utf-8") as f:
        f.write(output)
    if proc.returncode != 0:
        print(f"!!! {log_name} failed for {region}; continuing with the next step.")
    return proc.returncode == 0


def load_step08(region, lookback):
    path = os.path.join("results", region, f"step08_lookback{lookback}.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    names = list(d["names"])
    # Prefer skill relative to U (in %); fall back to raw differences for
    # results produced by an older step 8.
    if "skill_0" in d:
        keys, unit = ["skill_0", "skill_1", "skill_2"], 100
    else:
        keys, unit = ["diff_0", "diff_1", "diff_2"], 1
    return {"km": d["km"], "years": d["years"], "names": names,
            "C": unit * d[keys[0]], "F": unit * d[keys[1]], "G": unit * d[keys[2]],
            "ylabel": ("Median skill relative to uniform (%)" if unit == 100
                       else "Median FSS(forecast) - FSS(uniform)")}


def compare_lookbacks(region):
    """One panel per forecast (F, G), one line per look-back window."""
    data = {L: load_step08(region, L) for L in LOOKBACKS}
    data = {L: v for L, v in data.items() if v is not None}
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, key, title in zip(axes, ["F", "G"], ["F fuel mask", "G fuel age"]):
        for L, v in data.items():
            ax.plot(v["km"], np.median(v[key], axis=0), marker="o",
                    label=f"look-back {L} y ({len(v['years'])} years)")
        ax.axhline(0, color="k", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("Window size (km, log scale)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(next(iter(data.values()))["ylabel"])
    fig.suptitle(f"Region '{region}': sensitivity to look-back window")
    fig.tight_layout()
    path = os.path.join("results", f"compare_lookback_{region}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure saved: {path}")


def compare_regions(lookback):
    """C, F, G medians for every region at one look-back window."""
    data = {r: load_step08(r, lookback) for r in REGIONS}
    data = {r: v for r, v in data.items() if v is not None}
    if not data:
        return
    fig, axes = plt.subplots(1, len(data), figsize=(6 * len(data), 4.5),
                             sharey=True, squeeze=False)
    for ax, (region, v) in zip(axes[0], data.items()):
        for key, label in [("C", "C climatology"), ("F", "F fuel mask"),
                           ("G", "G fuel age")]:
            ax.plot(v["km"], np.median(v[key], axis=0), marker="o", label=label)
        ax.axhline(0, color="k", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("Window size (km, log scale)")
        ax.set_title(f"{region} ({len(v['years'])} years)")
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel(next(iter(data.values()))["ylabel"])
    fig.suptitle(f"Skill vs. uniform reference, look-back {lookback} years")
    fig.tight_layout()
    path = os.path.join("results", f"compare_regions_lookback{lookback}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure saved: {path}")


def main():
    for region in REGIONS:
        ok = True
        for log_name, script in STEPS:
            ok = run(script, region, log_name) and ok
            if log_name == "step05" and not ok:
                print(f"!!! No data for {region}; skipping its other steps.")
                break
        else:
            for L in LOOKBACKS:
                run(STEP08, region, f"step08_lookback{L}",
                    extra_env={"FSS_LOOKBACK": str(L)})
            compare_lookbacks(region)
            run(STEP09, region, f"step09_lookback{SIGNIF_LOOKBACK}",
                extra_env={"FSS_LOOKBACK": str(SIGNIF_LOOKBACK)})
    for L in LOOKBACKS:
        compare_regions(L)
    # Step 10 combines all regions, so it runs once at the end
    print(f"\n=== all regions: step10 ({STEP10}) ===", flush=True)
    env = dict(os.environ, FSS_SHOW="0", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8",
               FSS_LOOKBACK=str(SIGNIF_LOOKBACK))
    proc = subprocess.run([sys.executable, STEP10], env=env, capture_output=True,
                          text=True, encoding="utf-8")
    print(proc.stdout + proc.stderr)
    with open(os.path.join("results", "log_step10.txt"), "w", encoding="utf-8") as f:
        f.write(proc.stdout + proc.stderr)
    print("\nDone. Everything is in the 'results' folder.")


if __name__ == "__main__":
    main()
