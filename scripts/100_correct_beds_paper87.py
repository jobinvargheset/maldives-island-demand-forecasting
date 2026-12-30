"""Paper 87, 30 Dec 2026: correct the tourist beds. In the 2025 Yearbook (Table 10.15, end of 2024) the hotel cells of some islands are EMPTY
(not '-'); script 11 read them as missing and then set the total beds of seven outer STELCO islands to 0. Here an empty cell of a printed row counts as 0.
In: data/processed/paper87_beds_island_year.csv, paper87_panel.csv. Out (new files, old ones unchanged): paper87_beds_island_year_v6.csv,
paper87_panel_v6.csv (Omadhoo 2022 missing), paper87_panel_v6alt.csv (2021 missing), paper87_panel_v6both.csv (both years kept), paper87_panel_v6roll.csv (copy of v6, for the common-setting check),
paper87_panel_v6fuel.csv (v6, with months above 5 kWh per litre flagged as well)."""
import os, sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
PR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'processed'); f = lambda n: os.path.join(PR, n)
b = pd.read_csv(f('paper87_beds_island_year.csv')); old = b.tourist_beds_local.copy()
b['gh_beds'] = b.gh_beds.fillna(0); b['hotel_beds'] = b.hotel_beds.fillna(0)
m = b.year == 2021; raw = b[b.year.isin([2020, 2022])].groupby('island')[['hotel_beds', 'gh_beds']].mean()      # end of 2021 = average of 2020 and 2022, as before
for c in ('hotel_beds', 'gh_beds'): b.loc[m, c] = b.loc[m, 'island'].map(raw[c])
b['tourist_beds_local'] = b.hotel_beds + b.gh_beds; b.to_csv(f('paper87_beds_island_year_v6.csv'), index=False)
ch = b[(old.isna() & (b.tourist_beds_local > 0)) | (old.notna() & ~np.isclose(old.fillna(0), b.tourist_beds_local))]; print(ch[['year', 'island', 'tourist_beds_local']].to_string())
k = b.assign(year=b.year + 1).drop_duplicates(['island', 'year']).set_index(['island', 'year'])
P = pd.read_csv(f('paper87_panel.csv')); q = P.copy(); ix = pd.MultiIndex.from_arrays([q.island, q.year]); has = ix.isin(k.index)
for c in ('gh_beds', 'hotel_beds', 'tourist_beds_local'): q.loc[has, c] = k[c].reindex(ix[has]).values
d = q[~np.isclose(q.tourist_beds_local, P.tourist_beds_local)].groupby(['island', 'year']).tourist_beds_local.first(); print('\npanel rows changed:\n', d.to_string()); assert set(y for _, y in d.index) == {2025} and len(d) == 7
oth = [c for c in P.columns if c not in ('gh_beds', 'hotel_beds', 'tourist_beds_local')]; pd.testing.assert_frame_equal(P[oth], q[oth])
z = q[q.group == 'Outer_island'].pivot_table(index='island', columns='year', values='tourist_beds_local', aggfunc='first'); assert not ((z.shift(1, axis=1) > 0) & (z == 0)).any().any(), 'fall to zero left'
q.to_csv(f('paper87_panel_v6both.csv'), index=False)
for yr, t in ((2022, 'v6'), (2021, 'v6alt')):
    x = q.copy(); w = (x.island == 'adh.omadhoo') & (x.year == yr); x.loc[w, ['kwh', 'litres', 'sfc', 'mean_kw', 'lube_per_mwh']] = np.nan; x.loc[w, ['flag_any', 'flag_kwh']] = True; x.to_csv(f(f'paper87_panel_{t}.csv'), index=False)
    o = pd.read_csv(f(f"paper87_panel_{'v3' if yr == 2022 else 'alt'}.csv")); y = pd.read_csv(f(f'paper87_panel_{t}.csv')); pd.testing.assert_frame_equal(o[oth], y[oth], check_dtype=False); print(t, 'differs from the earlier panel in the bed columns only')
x = pd.read_csv(f('paper87_panel_v6.csv')); x.to_csv(f('paper87_panel_v6roll.csv'), index=False)
w = (x.litres > 0) & (x.kwh / x.litres > 5) & ~x.island.isin(['k.male', 'k.hulhumale']); x.loc[w, 'flag_kwh'] = True; x.to_csv(f('paper87_panel_v6fuel.csv'), index=False); print('months above 5 kWh per litre:', int(w.sum()))
