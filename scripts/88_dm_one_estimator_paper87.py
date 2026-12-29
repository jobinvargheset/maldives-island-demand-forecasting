"""Accuracy tests of the paper (29 Dec 2026): every Diebold-Mariano test with ONE variance estimator that is never negative (Bartlett weights, lags 1..h-1).
Reads saved forecasts only; nothing is refitted. First reproduces the published statistics (rectangular weights), then recomputes.
Writes results/v5/T_dm_bartlett.csv and T_dm_other_choices.csv. Usage: python 88_dm_one_estimator_paper87.py"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
here = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(here); P87 = os.path.join(M, 'Paper 87_Explainable island demand forecasting')
OUT = os.path.join(P87, 'results', 'v5'); os.makedirs(OUT, exist_ok=True)
def scales(panel):
    p = pd.read_csv(os.path.join(M, 'data', 'processed', panel)); p['island'] = p.island.replace({'k.male': 'k.greatermale', 'k.hulhumale': 'k.greatermale'}); p['t'] = (p.year - 2018) * 12 + p.month - 1
    p.loc[p.flag_kwh.astype(bool) | ~(p.kwh > 0), 'kwh'] = np.nan; W = p.groupby(['t', 'island']).kwh.agg(lambda v: v.sum(skipna=False)).unstack(); o = {}
    for i in W:
        v = np.log(W[i].reindex(range(96)).values.astype(float))
        for t in np.where(np.isnan(v))[0]:
            if t >= 13:
                g = [v[t - k] - v[t - k - 12] for k in (1, 2, 3) if t - k - 12 >= 0 and not np.isnan(v[t - k] - v[t - k - 12])]; v[t] = v[t - 12] + (np.mean(g) if g else 0)
        x = np.exp(pd.Series(v).interpolate(limit_direction='both').values); o[i] = np.nanmean(np.abs(x[12:60] - x[:48]))
    return o
def dm(d, h, bart):
    d = np.asarray(d, float); n = len(d); m = d.mean(); g = [np.mean((d[k:] - m) * (d[:n - k] - m)) for k in range(h)]
    v = g[0] + 2 * sum(((1 - k / h) if bart else 1) * g[k] for k in range(1, h))
    if v <= 0: return np.nan, np.nan
    s = m / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n); return s, 2 * stats.t.sf(abs(s), n - 1)
def holm(p): p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))); return q
PAIRS = [('LGB_full', 'ETS'), ('LGB_full', 'SARIMA')]
EXP = [('LGB_full', 'Avg'), ('Ridge_full', 'Avg'), ('Ridge_base', 'Avg'), ('LGB_full', 'LGB_no_tourism'), ('LGB_full', 'LGB_no_weather'), ('LGB_full', 'LGB_base_only'), ('LGB_full', 'LGB_oracle'), ('LGB_oracle', 'ETS'), ('LGB_oracle', 'Avg'), ('ETS', 'Avg'), ('SARIMA', 'Avg'), ('Avg', 'Avg_LGB'), ('Avg', 'Avg_LGBoracle'), ('SNaive', 'Avg'), ('SNaive', 'LGB_full')] + [(a, b) for a in ('LGB_base_only', 'LGB_no_tourism', 'LGB_no_weather') for b in ('ETS', 'SARIMA', 'Avg')]
res = {}
for tag, panel in (('v3', 'paper87_panel_v3.csv'), ('alt', 'paper87_panel_alt.csv'), ('v2', 'paper87_panel.csv')):
    f = pd.read_csv(os.path.join(P87, 'results', tag, 'T_forecasts_test.csv')).dropna(subset=['y']); sc = f.island.map(scales(panel)); E = {m: np.abs(np.exp(f[m]) - np.exp(f.y)) / sc for m in {x for ab in PAIRS + EXP for x in ab}}; rows = []
    for fam, L in (('primary', PAIRS), ('exploratory', EXP if tag == 'v3' else [])):
        for a, b in L:
            for h in (1, 3, 6, 12):
                q = f.h == h; d = (E[a] - E[b])[q].groupby(f.t[q]).mean().sort_index(); s, pv = dm(d, h, True); rs, rp = dm(d, h, False); rows.append(dict(family=fam, a=a, b=b, h=h, diff=d.mean(), stat=s, p=pv, stat_old_formula=rs, p_old_formula=rp, n=len(d)))
    T = pd.DataFrame(rows); pr = T.family == 'primary'; T.loc[pr, 'holm'] = holm(T.p[pr]); o = pd.read_csv(os.path.join(P87, 'results', tag, 'T_dm.csv')); c = T.merge(o, on=['a', 'b', 'h'], suffixes=('', '_pub')); ok = ~c.fallback
    print(tag, 'largest gap to published: diff', float((c['diff'] - c.diff_pub).abs().max()), 'stat', float((c.stat_old_formula - c.stat_pub)[ok].abs().max())); res[tag] = T
    print(T[pr][['a', 'b', 'h', 'diff', 'stat', 'p', 'holm']].round(4).to_string(index=False))
print(res['v3'][res['v3'].family == 'exploratory'][['a', 'b', 'h', 'diff', 'stat', 'p']].round(4).to_string(index=False)); res['v3'].to_csv(os.path.join(OUT, 'T_dm_bartlett.csv'), index=False)
# primary tests under the other choices reported in the paper: Omadhoo handled differently (alt = 2021 removed, v2 = both years kept) and percentage errors
L = [res['alt'].assign(choice='Omadhoo: 2021 removed instead of 2022'), res['v2'].assign(choice='Omadhoo: both years kept')]; f = pd.read_csv(os.path.join(P87, 'results', 'v3', 'T_forecasts_test.csv')).dropna(subset=['y']); r = []
for a, b in PAIRS:
    for h in (1, 3, 6, 12):
        q = f.h == h; e = lambda m: 100 * np.abs(np.exp(f[m] - f.y) - 1); d = (e(a) - e(b))[q].groupby(f.t[q]).mean().sort_index(); s, pv = dm(d, h, True); r.append(dict(a=a, b=b, h=h, diff=d.mean(), stat=s, p=pv, n=len(d), choice='Percentage errors (points) in place of scaled errors'))
r = pd.DataFrame(r); r['holm'] = holm(r.p); pd.concat(L + [r])[['choice', 'a', 'b', 'h', 'diff', 'stat', 'p', 'holm', 'n']].to_csv(os.path.join(OUT, 'T_dm_other_choices.csv'), index=False)
