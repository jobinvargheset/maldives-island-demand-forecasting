"""Paper 87: growth in output and diesel use, 2019-2025, with the growth rule of script 12 (yearly sum, at least 11 valid output months in both years; K. Vilimale is not an outer island), Greater Male = K. Male + K. Hulhumale."""
import os, json, numpy as np, pandas as pd
from scipy import stats
h = os.path.dirname(os.path.abspath(__file__)); p = pd.read_csv(os.path.join(h, '..', 'data', 'processed', 'paper87_panel_v6.csv')); S = {}
gm = p[p.island.isin(['k.male', 'k.hulhumale'])].groupby(['year', 'month']).agg(kwh=('kwh', lambda x: x.sum(min_count=2)), litres=('litres', lambda x: x.sum(min_count=2)), flag_kwh=('flag_kwh', 'max')).reset_index().assign(island='GM')
q = pd.concat([p[~p.island.isin(['k.male', 'k.hulhumale', 'k.vilimale'])], gm])
def growth(c, y0, y1, n):
    v = q.assign(ok=~q.flag_kwh.astype(bool) & (q.kwh > 0)).groupby(['island', 'year']).agg(s=(c, 'sum'), n=('ok', 'sum')); a = v[v.n >= n].s.unstack(); return ((a[y1] / a[y0]) ** (1 / (y1 - y0)) - 1).dropna() * 100
for n in (11, 12):
    for c, y0, y1 in (('kwh', 2019, 2025), ('kwh', 2019, 2022), ('litres', 2019, 2025)):
        g = growth(c, y0, y1, n); o = g.drop('GM'); S[f'{c} {y0}-{y1}, at least {n} months'] = dict(n=len(o), median=o.median(), greater_male=g.GM, faster=int((o > g.GM).sum()), p=stats.wilcoxon(o - g.GM, alternative='greater').pvalue, lowest=o.sort_values().head(3).round(2).to_dict(), missing=sorted(set(q.island) - set(g.index)))
for k, v in S.items(): print(k, v)
json.dump(S, open(os.path.join(h, '..', 'Paper 87_Explainable island demand forecasting', 'results', 'v6', 'summary_diesel_growth.json'), 'w'), indent=1, default=float)
