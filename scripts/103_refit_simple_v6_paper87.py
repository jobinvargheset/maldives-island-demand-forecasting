"""Paper 87: ETS and SARIMA refits needed after the bed correction. 'short K N' = 25-month versions for part K of N of the outer grids; 'fuel' = grids changed by the kWh-per-litre screen (all origins)."""
import os, sys, warnings, numpy as np, pandas as pd
os.environ['OMP_NUM_THREADS'] = '1'; warnings.filterwarnings('ignore')
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
here = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(here); OUT = os.path.join(M, 'Paper 87_Explainable island demand forecasting', 'results', 'v6')
def filled(panel):
    p = pd.read_csv(os.path.join(M, 'data', 'processed', panel)); p['island'] = p.island.replace({'k.male': 'k.greatermale', 'k.hulhumale': 'k.greatermale'}); p['t'] = (p.year - 2018) * 12 + p.month - 1
    p.loc[p.flag_kwh.astype(bool) | ~(p.kwh > 0), 'kwh'] = np.nan; W = p.groupby(['t', 'island']).kwh.agg(lambda v: v.sum(skipna=False)).unstack(); o = {}
    for i in W:
        v = np.log(W[i].reindex(range(96)).values.astype(float))
        for t in np.where(np.isnan(v))[0]:
            if t >= 13:
                g = [v[t - k] - v[t - k - 12] for k in (1, 2, 3) if t - k - 12 >= 0 and not np.isnan(v[t - k] - v[t - k - 12])]; v[t] = v[t - 12] + (np.mean(g) if g else 0)
        o[i] = pd.Series(v).interpolate(limit_direction='both').values
    return o
def two(y, H=12):
    try: e = np.asarray(ExponentialSmoothing(y, trend='add', damped_trend=True, seasonal='add', seasonal_periods=12).fit().forecast(H))
    except Exception: e = np.full(H, np.nan)
    try: s = np.asarray(SARIMAX(y, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend='c').fit(disp=False, maxiter=200).forecast(H))
    except Exception: s = np.full(H, np.nan)
    return e, s
F = pd.read_csv(os.path.join(OUT, 'T_forecasts_v6.csv')); T0 = sorted(F.t.unique()); W = filled('paper87_panel_v6.csv'); r = []
if sys.argv[1] == 'short':
    k, n = int(sys.argv[2]), int(sys.argv[3]); G = [i for i in sorted(W) if i not in ('k.greatermale', 'k.villimale', 'k.vilimale')][k::n]
    for i in G:
        for t in T0:
            e, s = two(W[i][t - 24:t + 1]); r += [dict(island=i, t=t, h=h, ETS25=e[h - 1], SAR25=s[h - 1]) for h in (1, 3, 6, 12)]
    pd.DataFrame(r).to_csv(os.path.join(OUT, f'part_short_{k}.csv'), index=False); print(k, G, len(r))
else:
    V = filled('paper87_panel_v6fuel.csv'); G = [i for i in W if not np.allclose(W[i], V[i])]; print('changed', G)
    e, s = two(W[G[0]][:T0[0] + 1]); c = F[(F.island == G[0]) & (F.t == T0[0])]; print('check', G[0], [(h, round(float(abs(e[h - 1] - x)), 8), round(float(abs(s[h - 1] - z)), 8)) for h, x, z in zip(c.h, c.ETS, c.SARIMA)])
    for i in G:
        for t in T0:
            e, s = two(V[i][:t + 1]); r += [dict(island=i, t=t, h=h, ETS=e[h - 1], SARIMA=s[h - 1]) for h in (1, 3, 6, 12)]
    pd.DataFrame(r).to_csv(os.path.join(OUT, 'T_fuel_stat.csv'), index=False); print(len(r))
