"""Correct the repeated Statistical Yearbook figures (found 12 Dec 2026) for Papers 86 and 87.
Table 12.2 (output): data years 2021 and 2022 are identical for every island outside STELCO, and for one STELCO island, Adh. Omadhoo.
Table 12.3 (fuel): Adh. Omadhoo is identical in both years too. The figures were first published as 2021 and 2021 fits Omadhoo's growth better,
so Omadhoo 2022 is set to missing. ALT=1 sets Omadhoo 2021 to missing instead (sensitivity).
Outputs: data/processed/paper86_panel_v3.csv, paper87_panel_v3.csv (and *_alt.csv), T_repeat_audit.csv"""
import os, sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
PR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'processed'); rd = lambda n: pd.read_csv(os.path.join(PR, n))
e = rd('energy_panel_island_month.csv'); st = set(e[e.litres.notna()].island); rows = []
for v in ('kwh', 'litres'):
    w = e.pivot_table(index=['island', 'month'], columns='year', values=v)
    for a in w.columns:
        for b in [c for c in w.columns if c > a]:
            x = w[[a, b]].dropna(); x = x[x[a] > 0]; sc = (1000 if a <= 2023 else 1) / (1000 if b <= 2023 else 1)
            for grp, g in x.groupby(np.where(x.index.get_level_values(0).isin(st), 'STELCO', 'other')):
                s = np.isclose(g[a] * sc, g[b], rtol=1e-6); full = pd.Series(s, g.index).groupby('island').agg(['all', 'size']); full = full[full['all'] & (full['size'] >= 3)]
                rows.append(dict(variable=v, year1=a, year2=b, group=grp, months_compared=len(g), identical=int(s.sum()), islands_compared=g.index.get_level_values(0).nunique(), islands_fully_identical=len(full), names=', '.join(full.index) if grp == 'STELCO' else ''))
t = pd.DataFrame(rows); t.to_csv(os.path.join(PR, 'T_repeat_audit.csv'), index=False); print(t[t.identical > 0].to_string())
for yr, tag in ((2022, 'v3'), (2021, 'alt')):
    for n, fl in (('paper86_panel', ['flag_any']), ('paper87_panel', ['flag_any', 'flag_kwh'])):
        d = rd(n + '.csv'); w = (d.island == 'adh.omadhoo') & (d.year == yr); assert w.sum() == 12
        d.loc[w, ['kwh', 'litres', 'sfc', 'mean_kw', 'lube_per_mwh']] = np.nan; d.loc[w, fl] = True; d.to_csv(os.path.join(PR, f'{n}_{tag}.csv'), index=False)
        print(n, tag, 'flagged', int(d.flag_any.sum()))
