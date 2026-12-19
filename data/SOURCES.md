# Data sources

All inputs are public.

| Source | Used for | Where |
|---|---|---|
| Statistics Maldives, *Statistical Yearbook of Maldives* (editions 2019-2026) | Monthly electricity production by island (Tables 12.2/12.3); tourist establishments and beds by island (Table 10.15); monthly tourist arrivals (Table 10.8); population (Table 1.5) | statisticsmaldives.gov.mv |
| NASA POWER, monthly point data | Temperature, maximum temperature and relative humidity for four atolls | power.larc.nasa.gov (API); cached copies are in `data/raw/nasa_power_monthly_wx_*.json` |

The Yearbook spreadsheets are **not** stored here. To rebuild from scratch, download the editions from Statistics Maldives into `data/raw/statistical_yearbook/<edition year>/` with the original table file names (for example `2026/10.15.xlsx`). Then run scripts 01, 02, 04 and 11 (see README).

The processed files in `data/processed/` are what those scripts produce. All analysis scripts start from them.

Repeated Yearbook figures: in Table 12.2, data years 2021 and 2022 are identical for every island outside STELCO and for one STELCO island, Adh. Omadhoo. Script 25 sets Omadhoo 2022 to missing in the forecasting panels (`*_v3.csv`); `*_alt.csv` sets Omadhoo 2021 to missing instead, as a sensitivity check. `T_repeat_audit.csv` lists the affected rows. For the cross-section, script 38 reads the repeated figures outside STELCO as 2022, and the 2021 reading is a sensitivity check.
