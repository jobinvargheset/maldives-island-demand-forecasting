# Simple statistical forecasts versus gradient boosting for monthly electricity demand on small island grids: a rolling-origin test in the Maldives

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25430627.svg)](https://doi.org/10.5281/zenodo.25430627)

Code, processed data and results. Author: Jobin Varghese (Villa College). Version 1.2.0.

> **Version 1.2.0 corrects an error in the data.** In versions 1.0.0 and 1.1.0, the tourist beds of seven outer islands at the end of 2024 were wrongly set to zero. Please use the `v6` files below; see "Changes in version 1.2.0".

The study compares per-island exponential smoothing (ETS) and SARIMA with a global LightGBM model that also uses tourism and weather data. It uses monthly electricity production of 32 Maldivian island grids from the Statistical Yearbook of Maldives. Forecasts are made at every month-end from December 2022 to November 2025 for 1, 3, 6 and 12 months ahead, and every model is re-estimated at each forecast date. The paper also covers island growth against tourist beds, the 2020 border closure as a natural experiment, a cross-section of about 170 islands, conformal forecast ranges, and an outlook for 2026.

## Main results
| Question | Result |
|---|---|
| Accuracy, 1-6 months ahead | ETS and SARIMA had lower errors than LightGBM in every check that used the full records. After Holm adjustment, three of the six differences are significant (p = 0.002 to 0.042) and three are not (p = 0.054). Under other reasonable choices, between one and six are significant, so the evidence is modest. |
| Accuracy, 12 months ahead | The evidence is too weak to separate the methods (p = 0.775 against ETS, 0.054 against SARIMA). |
| Tourism and weather inputs | They did not make the LightGBM forecasts more accurate in the versions tested. |
| 2020 border closure | Demand grew least on islands with many tourist beds, which is consistent with an effect of tourism. |
| Growth | Outer-island demand grew by a median of 10.6% a year from 2019 to 2025, against 8.5% for Greater Malé. A link with new tourist beds is possible but not established. |

The manuscript is the reference for the exact numbers; the tables in `Paper 87_Explainable island demand forecasting/results/v6` (forecasts, tests, growth against beds), `results/v3` (ranges, 2026 outlook, border closure), `results/v4` (cross-section) and `solar_check` hold them.

## Contents
| Path | What it is |
|---|---|
| `scripts/01, 02, 04, 11` | Build the panels from the Yearbook tables and NASA POWER: catalogue of tables, island-by-month output, harmonised STELCO panel, forecasting panel with beds, arrivals, population and weather |
| `scripts/25` | Corrects the repeated Yearbook figures (see `data/SOURCES.md`) |
| `scripts/12, 16, 27` | Forecasting analysis. Script 27 gives the parts of the paper that do not use the corrected bed counts (ETS and SARIMA forecasts, ranges, 2026 outlook, border closure): it runs the analysis code of script 12 with the changes listed in its header, on the corrected panel. It writes `results/v3` (`python 27_analysis_v3_paper87.py v3`) or the sensitivity run `results/alt` (`... alt`). Script 16 is the previous version, kept because scripts 27, 27b and 27c reuse parts of it. |
| `scripts/27b, 27c` | Extra tests on the saved v3 forecasts (test variants, temperature lead placebo) |
| `scripts/28, 38` | Cross-section of electricity per resident on tourist beds; script 38 (results/v4) is the version in the paper |
| `scripts/31` | Earlier figures (`figures/v3`) |
| `scripts/45` | Check of the solar content of Yearbook output from data year 2023 (`solar_check/`). It also holds the matching check for a separate paper on heat and demand, whose data are not included, so it stops after writing the Paper 87 files. |
| `scripts/88` | Accuracy tests of version 1.1.0, from the earlier forecasts (superseded by script 102, which reuses parts of it): one variance estimator with Bartlett weights in every test (`results/v5/T_dm_bartlett.csv`), and the same tests under other choices (`T_dm_other_choices.csv`). It first reproduces the saved `T_dm.csv` statistics |
| `scripts/94` | Growth of output and diesel use for other periods, version 1.1.0 (`results/v5/T_growth_other_periods.csv`); the diesel figure in the paper comes from script 107 |
| `scripts/100` | Corrects the tourist beds and writes the `v6` panels |
| `scripts/101` | Refits every model that uses tourist beds on a `v6` panel. This is the code that was run for the paper. Usage: `python 101_refit_models_v6_paper87.py <version>`, with `v6` (main), `v6alt` (Omadhoo 2021 removed, not 2022), `v6both` (both years kept), `v6roll` (one common setting for all LightGBM versions) or `v6fuel` (months above 5 kWh per litre left out) |
| `scripts/102` | Errors and Diebold-Mariano tests of the paper, under all choices (`results/v6`) |
| `scripts/103` | ETS and SARIMA refits for the short-record test (`short 0 3`, `short 1 3`, `short 2 3`) and for the `v6fuel` check (`fuel`) |
| `scripts/104` | Growth against new beds, subsets for the solar question, short-record comparison |
| `scripts/105` | Temperature and arrivals model on the corrected panel |
| `scripts/107` | Growth of output and diesel use with the growth rule of the paper |
| `scripts/108` | The eight figures of the paper (`figures/v6`) |
| `scripts/95` | The figures of version 1.1.0 (`figures/v5`, superseded by script 108) and the error difference for each grid (`results/v5/T_error_difference_by_grid.csv`) |
| `data/processed/` | Processed panels used by all analysis scripts |
| `data/raw/` | Cached NASA POWER weather; the Yearbook spreadsheets must be downloaded (see `data/SOURCES.md`) |
| `Paper 87_Explainable island demand forecasting/results/` | Result tables. `v6` (forecasts, accuracy, tests, growth against beds) with its checks `v6alt`, `v6both`, `v6roll` and `v6fuel`, `v3` (ranges, 2026 outlook, border closure; ETS and SARIMA forecasts) and `v4` (cross-section) are used in the paper. **In `v2`, `v3`, `v5`, `alt` and at the top level, every LightGBM and ridge result that uses tourism inputs and every relation with new beds rests on the wrong bed counts;** these files are kept for the record; `review_checks` holds checks made for an internal review of the first draft |
| `Paper 87_Explainable island demand forecasting/figures/` | Figures (`v6` in the paper) |

The folder name `Paper 87_…` and the script numbers come from the author's series of studies on Maldivian public statistics; the scripts expect this layout, so it is kept.

## Reproduce
```
pip install -r requirements.txt
cd scripts
python 38_cross_section_v4_paper87.py      # cross-section (results/v4), seconds
python 45_solar_check_paper87_88.py        # solar check; stops after the Paper 87 part (see above)
python 100_correct_beds_paper87.py         # corrected beds and v6 panels, seconds
python 102_tests_v6_paper87.py              # errors and accuracy tests of the paper, seconds
python 104_growth_subsets_v6_paper87.py     # growth against beds, subsets, short records
python 107_diesel_growth_v6_paper87.py      # growth of output and diesel use
python 105_temperature_v6_paper87.py        # temperature and arrivals model
python 108_figures_v6_paper87.py            # the eight figures of the paper
python 101_refit_models_v6_paper87.py v6    # refit of the machine-learning models, hours of CPU
python 27_analysis_v3_paper87.py v3        # full forecasting analysis: LightGBM tuning with 10 parallel jobs, hours of CPU and several GB of memory
```
Checked on 20 December 2026: scripts 38 and 45 run from this repository reproduce the saved `results/v4` and `solar_check` files exactly, and script 31 runs without error. Checked on 29 December 2026: scripts 88, 94 and 95 run from this repository and give the test results, growth figures and eight figures of version 1.1.0. Script 27 was not re-run for the release because of its memory and time needs; its outputs are the saved `results/v3` files. Checked on 31 December 2026: scripts 100, 102, 104, 105, 107 and 108 run from this repository and reproduce the saved `v6` values and the eight figures. Scripts 101 and 103 were not run again for the release; their outputs are the saved `v6` files.

## Changes in version 1.2.0
- **Tourist beds corrected.** In the 2025 Yearbook (Table 10.15, end of 2024), the hotel cells of some islands are empty. The earlier code read them as missing and set the total beds of seven outer islands to zero for 2025. An empty cell of a printed row now counts as zero hotel beds, and the guesthouse beds are kept.
- **Refitted.** All LightGBM and ridge models were refitted on the corrected panel. ETS and SARIMA do not use beds, so their forecasts are the same.
- **Tests.** The Diebold-Mariano variance uses Bartlett weights as in 1.1.0, now with autocovariances divided by n. This rule was fixed before the corrected forecasts were seen, but its effect on the earlier forecasts was known. Results with the other divisor are in the `_nk` columns.
- **Effect.** The direction of the accuracy results is unchanged, but the evidence is weaker: three of the six main tests up to six months ahead are significant after adjustment, not six. Version 1.1.0 values should not be used.
- **Added checks.** One common LightGBM setting (`v6roll`) and a screen for implausible fuel use (`v6fuel`).

## Changes in version 1.1.0
- **Accuracy tests.** Version 1.0.0 used equal weights for the variance in the Diebold-Mariano tests, and Bartlett weights only where the equal-weight variance was not positive. Every main test now uses Bartlett weights. The change was made after the results were known. The earlier values stay in `results/v3/T_dm.csv` and in the `_old_formula` columns of `results/v5/T_dm_bartlett.csv`.
- **Not changed.** No model was refitted, and the forecasts, errors and ranges are the same. The tests on short records (`results/v3/T_coldstart_dm.csv`) keep the earlier weights, because the monthly forecasts behind them were not saved.
- **Added.** Scripts 88, 94 and 95, `results/v5` and `figures/v5`.

## Notes
1. "Referee review" in some script headers means an internal, AI-assisted check of the first draft, not journal peer review.
2. The script headers mention files that are not part of this release (manuscripts, notes) and other papers in the series.

## Licence
Code: MIT (see `LICENSE`). Data: the processed files are derived from public data of Statistics Maldives and NASA POWER; cite those sources when reusing them.
