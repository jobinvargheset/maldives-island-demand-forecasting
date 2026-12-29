"""Growth of output and of diesel use, outer islands against Greater Male, for the periods given in the paper.
Same rules as script 12: Male and Hulhumale are one grid; a year counts if at least 11 of its months are not flagged; yearly totals.
The paper's 2018-2025 median (11.7%) is for the same 29 islands as its 2019-2025 figure, that is, without Adh. Dhigurah.
A flagged month is one flagged for output (output series) or for output or fuel (fuel series).
Usage: python 94_growth_other_periods_paper87.py -> results/v5/T_growth_other_periods.csv"""
import os, numpy as np, pandas as pd
from scipy import stats
here = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(here); OUT = os.path.join(B, 'Paper 87_Explainable island demand forecasting', 'results', 'v5'); os.makedirs(OUT, exist_ok=True)
p = pd.read_csv(os.path.join(B, 'data', 'processed', 'paper87_panel_v3.csv')); p = p[p.group != 'Industrial'].copy()
p['island'] = p.island.replace({'k.male': 'k.greatermale', 'k.hulhumale': 'k.greatermale'}); rows = []
for v, fl in (('kwh', 'flag_kwh'), ('litres', 'flag_any')):
    m = p.groupby(['island', 'year', 'month']).agg(x=(v, lambda s: s.sum(skipna=False)), bad=(fl, 'max')).reset_index(); m['ok'] = ~m.bad.astype(bool) & (m.x > 0)
    a = m.groupby(['island', 'year']).agg(x=('x', 'sum'), n=('ok', 'sum')).reset_index(); w = a[a.n >= 11].pivot(index='island', columns='year', values='x')
    for y0, y1 in ((2019, 2025), (2018, 2025), (2019, 2022)):
        c = (((w[y1] / w[y0]) ** (1 / (y1 - y0)) - 1) * 100).dropna(); g = c['k.greatermale']; o = c.drop('k.greatermale'); o = o[~o.index.isin(['k.vilimale'])]
        rows.append(dict(series=v, start=y0, end=y1, outer_median=o.median(), greater_male=g, outer_faster=int((o > g).sum()), outer_islands=len(o), outer_median_without_dhigurah=o.drop('adh.dhigurah', errors='ignore').median(), p_one_sided=stats.wilcoxon(o - g, alternative='greater').pvalue))
t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, 'T_growth_other_periods.csv'), index=False); print(t.round(4).to_string(index=False))
