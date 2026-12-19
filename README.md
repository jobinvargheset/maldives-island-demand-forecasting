# Simple statistical forecasts versus gradient boosting for monthly electricity demand on small island grids: a rolling-origin test on 32 Maldivian grids

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25430628.svg)](https://doi.org/10.5281/zenodo.25430628)

Code, processed data and results. Author: Jobin Varghese (Villa College). Manuscript submitted to *Energy for Sustainable Development*.

The study compares per-island exponential smoothing (ETS) and SARIMA with a global LightGBM model that also uses tourism and weather data. It uses monthly electricity production of 32 Maldivian island grids from the Statistical Yearbook of Maldives. Forecasts are made at every month-end from December 2022 to November 2025 for 1, 3, 6 and 12 months ahead, and every model is re-estimated at each forecast date. The paper also covers island growth against tourist beds, the 2020 border closure as a natural experiment, a cross-section of about 170 islands, conformal forecast ranges, and an outlook for 2026.

## Main results
| Question | Result |
|---|---|
| Accuracy, 1-6 months ahead | ETS and SARIMA had lower errors than LightGBM. The direction holds in every version of the analysis, but three of the six Holm-adjusted p values lie just above 0.05, so the evidence is moderate. |
| Accuracy, 12 months ahead | Neither simple method was reliably better than LightGBM. |
| Tourism and weather inputs | They did not make LightGBM forecasts more accurate. |
| 2020 border closure | Demand slowed most on islands with many tourist beds. |
| Growth | Outer-island demand grew 10.6% a year, against 8.5% for Greater Malé. |

The manuscript is the reference for the exact numbers; the tables in `Paper 87_Explainable island demand forecasting/results/v3`, `results/v4` and `solar_check` hold them.

## Contents
| Path | What it is |
|---|---|
| `scripts/01, 02, 04, 11` | Build the panels from the Yearbook tables and NASA POWER: catalogue of tables, island-by-month output, harmonised STELCO panel, forecasting panel with beds, arrivals, population and weather |
| `scripts/25` | Corrects the repeated Yearbook figures (see `data/SOURCES.md`) |
| `scripts/12, 16, 27` | Forecasting analysis. Script 27 is the version in the paper: it runs the analysis code of script 12 with the changes listed in its header, on the corrected panel. It writes `results/v3` (`python 27_analysis_v3_paper87.py v3`) or the sensitivity run `results/alt` (`... alt`). Script 16 is the previous version, kept because scripts 27, 27b and 27c reuse parts of it. |
| `scripts/27b, 27c` | Extra tests on the saved v3 forecasts (test variants, temperature lead placebo) |
| `scripts/28, 38` | Cross-section of electricity per resident on tourist beds; script 38 (results/v4) is the version in the paper |
| `scripts/31` | Figures 1-6 (`figures/v3`) |
| `scripts/45` | Check of the solar content of Yearbook output from data year 2023 (`solar_check/`). It also holds the matching check for a separate paper on heat and demand, whose data are not included, so it stops after writing the Paper 87 files. |
| `data/processed/` | Processed panels used by all analysis scripts |
| `data/raw/` | Cached NASA POWER weather; the Yearbook spreadsheets must be downloaded (see `data/SOURCES.md`) |
| `Paper 87_Explainable island demand forecasting/results/` | Result tables. `v3` and `v4` are the versions in the paper; the top level and `v2` are earlier versions, kept for the record; `alt` is the sensitivity run; `review_checks` holds checks made for an internal review of the first draft |
| `Paper 87_Explainable island demand forecasting/figures/` | Figures (`v3` in the paper) |

The folder name `Paper 87_…` and the script numbers come from the author's series of studies on Maldivian public statistics; the scripts expect this layout, so it is kept.

## Reproduce
```
pip install -r requirements.txt
cd scripts
python 38_cross_section_v4_paper87.py      # cross-section (results/v4), seconds
python 31_figures_v3_paper87.py            # figures from the saved v3 results
python 45_solar_check_paper87_88.py        # solar check; stops after the Paper 87 part (see above)
python 27_analysis_v3_paper87.py v3        # full forecasting analysis: LightGBM tuning with 10 parallel jobs, hours of CPU and several GB of memory
```
Checked on 20 December 2026: scripts 38 and 45 run from this repository reproduce the saved `results/v4` and `solar_check` files exactly, and script 31 runs without error. Script 27 was not re-run for the release because of its memory and time needs; its outputs are the saved `results/v3` files.

## Notes
1. "Referee review" in some script headers means an internal, AI-assisted check of the first draft, not journal peer review.
2. The script headers mention files that are not part of this release (manuscripts, notes) and other papers in the series.

## Licence
Code: MIT (see `LICENSE`). Data: the processed files are derived from public data of Statistics Maldives and NASA POWER; cite those sources when reusing them.
