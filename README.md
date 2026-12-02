# Scale-aware evaluation of spatial fire forecasts with the Fractions Skill Score

**Status: exploratory, work in progress. Results are preliminary.**

This repository explores the **Fractions Skill Score (FSS)**, a neighbourhood verification method from weather forecasting, as a way to score spatial ecological forecasts. The test case is wildfire burned area in Canada from open MODIS data (MCD64A1). It grew out of discussions in the Ecological Forecasting Initiative (EFI) about scoring spatial forecasts. In those discussions, pixel-by-pixel scores are too strict and aspatial summaries such as total area burned lose the spatial pattern.

FSS sits between the two:
- With a 1-pixel window, FSS is the pixel-overlap test.
- With a domain-sized window, it depends only on the ratio of total areas.
- The curve in between shows the spatial scale at which a forecast becomes trustworthy.

## Repository layout

```
├── config.py             settings: region, years, resolution, MIN_EVENTS
├── run_all.py            runs steps 5-11 for several regions
├── step05 ... step11     analysis scripts (MODIS fire data)
├── tutorials/            step01-04: learning FSS on toy fields
├── figures/              selected result figures
├── environment.yml
├── results/              created when you run the code (not tracked)
└── *.npz                 downloaded data caches (not tracked)
```

## What is in here

| Script | What it does |
| --- | --- |
| `tutorials/step01`–`step04` | Learning FSS on toy fields: displacement, scale, bias ceiling, probability forecasts, frequency matching. Standalone; run in any order |
| `step05_modis_fss.py` | Downloads MCD64A1 for a region and scores one fire season against simple baseline forecasts |
| `step06_multi_year.py` | Year-by-year: does past-fire climatology place fire better than chance? |
| `step07_reburn.py` | Do fires avoid recently burned land? (a known mechanism, used as a sanity check) |
| `step08_fuel_forecast.py` | "Fuel" forecasts vs a uniform reference, with skill relative to uniform |
| `step09_significance.py` | Monte Carlo significance test: the forecast map vs randomly shifted copies of itself |
| `step10_decomposition.py` | Splits skill into **placement** (right location) and **form** (map structure) |
| `step11_conditional_fires.py` | Given the ignition point, scores fire-shape models (too small / right size / too big) fire by fire |
| `run_all.py` | Runs everything for several regions and saves figures to `results/` |
| `config.py` | Region, years, resolution and other settings |

## Quick start

```bash
conda env create -f environment.yml
conda activate modis-fss
python run_all.py          # first run downloads data (a few minutes per region)
```

Single steps can be run on their own. Set the region with an environment variable, for example `FSS_REGION=nwt python step11_conditional_fires.py`, or edit `config.py`.

## Data

- **MODIS MCD64A1 Collection 6.1** burned area (Giglio et al.), read from the Microsoft Planetary Computer STAC catalogue (`modis-64A1-061`, asset `Burn_Date`). No account is needed.
- The data is resampled to 1 km (EPSG:3978). The fire season is May–September, 2003–2023.
- September 2023 is not in the catalogue for the regions used here.

## Preliminary findings (northern Saskatchewan and NWT)

Figures are in `figures/`.

1. **Use a no-skill reference.** The classic "useful skill" threshold 0.5 + f0/2 can call a forecast useful even when it does worse than randomly placed fire. Here, forecasts are compared against a uniform reference with the same total area, and against shifted copies of the forecast itself.
2. **Unconditional, season-ahead fire location is close to unpredictable from fire history alone.**
   - Past-fire climatology scores worse than uniform. Most of the deficit comes from its form (it concentrates fire in clumps), not from its placement.
   - Fuel-based maps beat uniform consistently at about 1–15 km, but only by a tiny margin.
3. **Conditional on ignition, fine-scale scores reward over-prediction.**
   - At 1–3 km windows, a disc twice the observed fire's area is the best of the simple models for about half of the fires.
   - From about 9 km on, the right-size disc wins for 70–90 % of fires.
   - Model selection therefore depends on the scale at which a model is scored.
4. **FSS measures how large a size error is, not its direction.** Report the area ratio alongside it.

Caveats:
- Simple baseline forecasts only; no real model forecasts yet.
- Years are not independent.
- MODIS fire events can merge neighbouring fires, and ignition points come from monthly burn dates.

## Key references

- Roberts, N.M. & Lean, H.W. (2008). Scale-selective verification of rainfall accumulations from high-resolution forecasts of convective events. *Monthly Weather Review* 136, 78–97.
- Mittermaier, M. & Roberts, N. (2010). Intercomparison of spatial forecast verification methods: identifying skillful spatial scales using the fractions skill score. *Weather and Forecasting* 25, 343–354.
- Antonio, B. & Aitchison, L. (2025). How to derive skill from the Fractions Skill Score. *Monthly Weather Review* 153, 1021–1033.
- Nerozzi, F. & Tomozeiu, R. (2026). Fractions Skill Score across spatial scales: statistical significance and discrimination. *EGUsphere preprint*.

## Author

Ece Özen İldem, Independent Researcher