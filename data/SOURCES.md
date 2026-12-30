# Data sources

All inputs are public.

| Source | Used for | Where |
|---|---|---|
| Statistics Maldives, *Statistical Yearbook of Maldives* (editions 2019-2026) | Monthly electricity production by island (Tables 12.2/12.3); tourist establishments and beds by island (Table 10.15); monthly tourist arrivals (Table 10.8); population (Table 1.5) | statisticsmaldives.gov.mv |
| NASA POWER, monthly point data | Temperature, maximum temperature and relative humidity for four atolls | power.larc.nasa.gov (API); cached copies are in `data/raw/nasa_power_monthly_wx_*.json` |

The Yearbook spreadsheets are **not** stored here. To rebuild from scratch, download the editions from Statistics Maldives into `data/raw/statistical_yearbook/<edition year>/` with the original table file names (for example `2026/10.15.xlsx`). Then run scripts 01, 02, 04 and 11 (see README).

The processed files in `data/processed/` are what those scripts produce. All analysis scripts start from them.

Tourist beds: `paper87_beds_island_year.csv` and the panels without `v6` in their name hold wrong totals (zero) for seven outer islands at the end of 2024. Script 100 corrects them and writes `paper87_beds_island_year_v6.csv` and the `paper87_panel_v6*.csv` files, which the paper uses. In these, `v6` has Omadhoo 2022 missing, `v6alt` has Omadhoo 2021 missing, `v6both` keeps both years, `v6roll` is a copy of `v6`, and `v6fuel` also flags months above 5 kWh per litre.

Repeated Yearbook figures: in Table 12.2, data years 2021 and 2022 are identical for every island outside STELCO and for one STELCO island, Adh. Omadhoo. Script 25 sets Omadhoo 2022 to missing in the forecasting panels (`*_v3.csv`); `*_alt.csv` sets Omadhoo 2021 to missing instead, as a sensitivity check. `T_repeat_audit.csv` lists the affected rows. For the cross-section, script 38 reads the repeated figures outside STELCO as 2022, and the 2021 reading is a sensitivity check.
