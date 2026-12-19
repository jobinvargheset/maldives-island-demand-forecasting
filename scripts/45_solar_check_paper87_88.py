"""Solar check for Papers 87 (v4) and 88 (v3), 18 Dec 2026. Same question as script 42 for Paper 86:
the 2024 and 2025 Yearbooks say Table 12.2 output from data year 2023 includes solar (STELCO PV, PPA PV, net metering).
Reads existing processed data and saved forecasts only; writes to 'solar_check' folders in each paper folder. No model is refitted.
Paper 88: Driscoll-Kraay fit copied from script 35 (must reproduce its v3 coefficients).
Paper 87: saved v3 test forecasts (the v4 forecasts are the same; v4 changed only the cross-section)."""
import os, json, numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
here = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(here, '..'); P = os.path.join(B, 'data', 'processed')
P87 = os.path.join(B, 'Paper 87_Explainable island demand forecasting'); P88 = os.path.join(B, 'Paper 88_Heat and island electricity demand')
O87, O88 = os.path.join(P87, 'solar_check'), os.path.join(P88, 'solar_check'); [os.makedirs(o, exist_ok=True) for o in (O87, O88)]
lstsq = np.linalg.lstsq; S = {}

# ---------------- 1. Step at the start of 2023: output against fuel, every STELCO grid ----------------
p = pd.read_csv(os.path.join(P, 'paper87_panel_v3.csv')); p = p[~p.flag_any.fillna(False).astype(bool)]
gmg = p[p.island.isin(['k.male', 'k.hulhumale'])].groupby(['year', 'month'])[['kwh', 'litres']].sum(min_count=2).reset_index().assign(island='k.greater_male', group='GreaterMale_grid')
q = pd.concat([p[~p.island.isin(['k.male', 'k.hulhumale'])][['island', 'group', 'year', 'month', 'kwh', 'litres']], gmg]); q = q[q.group != 'Industrial']
st = []
for i, g in q.groupby('island'):
    g = g.set_index(['year', 'month']); r = []
    for m in range(3, 13):
        if (2023, m) in g.index and (2022, m) in g.index: a, b = g.loc[(2023, m)], g.loc[(2022, m)]; r.append((np.log(a.kwh / b.kwh), np.log(a.litres / b.litres)))
    if len(r) >= 6: r = np.array(r); st.append(dict(island=i, group=g.group.iloc[0], months=len(r), output_pct=100 * (np.exp(np.median(r[:, 0])) - 1), fuel_pct=100 * (np.exp(np.median(r[:, 1])) - 1)))
st = pd.DataFrame(st); st['gap_pts'] = st.output_pct - st.fuel_pct; st = st.sort_values('gap_pts', ascending=False); st.to_csv(os.path.join(O87, 'T_step_2023_output_vs_fuel.csv'), index=False)
JUMP = sorted(st[st.gap_pts > 10].island)          # output rose >10 points more than fuel, Mar-Dec 2023 vs 2022
S['step'] = dict(rule='output change minus fuel change > 10 points, Mar-Dec 2023 vs same months 2022 (medians)', islands=JUMP, n=len(JUMP), n_grids=len(st),
                 median_gap_pts=float(st.gap_pts.median()), top=st.head(8).round(1).to_dict('records'))
SOL86 = ['aa.thoddoo', 'v.fulidhoo', 'v.keyodhoo', 'v.rakeedhoo']; EXCL = sorted(set(JUMP) | set(SOL86) | {'adh.omadhoo'})

# ---------------- 2. Paper 87: growth ----------------
a = q.groupby(['island', 'group', 'year']).agg(kwh=('kwh', 'sum'), L=('litres', 'sum'), n=('month', 'size')).reset_index(); a = a[a.n >= 10]
def cagr(v, y0, y1):
    w = a.pivot_table(index=['island', 'group'], columns='year', values=v); return ((w[y1] / w[y0]) ** (1 / (y1 - y0)) - 1) * 100
G = {}
for lab, v, y0, y1 in (('output 2019-2025 (as in paper)', 'kwh', 2019, 2025), ('output 2019-2022 (before note)', 'kwh', 2019, 2022), ('fuel 2019-2025', 'L', 2019, 2025), ('fuel 2019-2022', 'L', 2019, 2022)):
    c = cagr(v, y0, y1).dropna().reset_index(); o = c[c.group == 'Outer_island']; gm = float(c[c.island == 'k.greater_male'][0].iloc[0])
    for sub, oo in (('all outer', o), ('outer, step/solar islands out', o[~o.island.isin(EXCL)])):
        w = stats.wilcoxon(oo[0] - gm, alternative='greater'); G[f'{lab}; {sub}'] = dict(outer_median=float(oo[0].median()), greater_male=gm, n_outer=len(oo), n_faster=int((oo[0] > gm).sum()), p=float(w.pvalue))
S['growth'] = G

# ---------------- 3. Paper 87: forecast comparison without the break ----------------
ev = pd.read_csv(os.path.join(P87, 'results', 'v3', 'T_forecasts_test.csv')); ev = ev[ev.y.notna()]
MODELS = ['ETS', 'SARIMA', 'Avg', 'LGB_full']
def cmp(e, lab):
    o = {}
    for h, g in e.groupby('h'):
        r = {m: float((100 * np.abs(np.exp(g[m] - g.y) - 1)).mean()) for m in MODELS}
        d = g.assign(d=np.abs(g.LGB_full - g.y) - np.abs(g.Avg - g.y)).groupby('t').d.mean()       # per-origin: LightGBM error minus ETS+SARIMA error (log points)
        if len(d) >= 6:
            f = sm.OLS(d.values, np.ones(len(d))).fit(cov_type='HAC', cov_kwds={'maxlags': max(int(h), 1)}); r.update(lgb_minus_avg=float(f.params[0]), p=float(f.pvalues[0]), origins=len(d), avg_better_share=float((d > 0).mean()))
        r['n'] = len(g); o[int(h)] = r
    return o
F = {'all test forecasts (as in paper)': cmp(ev, 'all'), 'step/solar islands out': cmp(ev[~ev.island.isin(EXCL)], 'x'),
     'origins from Jan 2024 (no forecast crosses the break)': cmp(ev[ev.t >= 72], 'post'), 'both': cmp(ev[(ev.t >= 72) & ~ev.island.isin(EXCL)], 'b')}
S['forecast'] = F; S['excluded'] = EXCL
# errors in 2023 targets on step islands
ev['tyear'] = ev.tau // 12 + 2018; S['bias_2023_step_islands'] = {m: float((100 * (np.exp(ev[(ev.tyear == 2023) & ev.island.isin(JUMP)][m] - ev[(ev.tyear == 2023) & ev.island.isin(JUMP)].y) - 1)).mean()) for m in MODELS}

# ---------------- 4. Paper 88: temperature response before and after the note ----------------
D = pd.read_csv(os.path.join(P, 'paper88_D1_v3.csv')); Df = D[D.litres > 0].copy()
def dk(X, e, ts, L, k):
    u = np.arange(ts.min(), ts.max() + 1); s = np.zeros((len(u), X.shape[1])); np.add.at(s, ts - ts.min(), X * e[:, None]); m = s.T @ s
    for l in range(1, L + 1): g = s[l:].T @ s[:-l]; m += (1 - l / (L + 1)) * (g + g.T)
    n = len(np.unique(ts)); Bi = np.linalg.inv(X.T @ X); return Bi @ m @ Bi * n / (n - k), n - k
dm = lambda s, p: pd.get_dummies(s, prefix=p, dtype=float).values
FE = lambda x: np.column_stack([dm(x.month, 'm'), dm(x.year, 'y')])
def fit(d, y, xs, L=4, k=None, coef=0):
    MM, T = [], []
    for _, x in d.dropna(subset=[y] + xs).groupby('island'):
        Z = FE(x); A = x[[y] + xs].values.astype(float); MM.append(A - Z @ lstsq(Z, A, rcond=None)[0]); T.append(x.ts.values)
    M = np.vstack(MM); ts = np.concatenate(T); X = M[:, 1:]; b = np.linalg.solve(X.T @ X, X.T @ M[:, 0]); e = M[:, 0] - X @ b
    k = (12 + d.year.nunique()) if k is None else k; C, df = dk(X, e, ts, L, k + len(xs)); se = C[coef, coef] ** .5; qq = stats.t.ppf(.975, df); bb = b[coef]
    return dict(pct=100 * (np.exp(bb) - 1), lo=100 * (np.exp(bb - qq * se) - 1), hi=100 * (np.exp(bb + qq * se) - 1), p=float(2 * stats.t.sf(abs(bb / se), df)), b=float(bb), n=len(M))
def total(K, v):
    k = K[K.ts.isin(K[K.island == 'k.greater_male'].ts)]; g = k.groupby(['year', 'month', 'ts', 'days', 'T', 'ram'])[v].sum().reset_index(); g['l'] = np.log(g[v] / g.days); g['island'] = 'all'; return g
chk = fit(D, 'y', ['T', 'ram'], k=20); assert abs(chk['b'] - 0.1292) < 5e-4, chk          # script 35, 'avg_kwh'
tk, tf = total(D, 'kwh'), total(Df, 'litres'); assert abs(fit(tk, 'l', ['T', 'ram'], k=20)['b'] - 0.0933) < 5e-4
R = {}; pre, post = (lambda d: d[d.year <= 2022]), (lambda d: d[d.year >= 2023])
for lab, K, v in (('average grid, output', D, 'y'), ('average grid, diesel', Df, 'f'), ('total, output', tk, 'l'), ('total, diesel', tf, 'l')):
    R[lab] = {'2018-2025 (as in paper)': fit(K, v, ['T', 'ram'], k=20), '2018-2022 (before note)': fit(pre(K), v, ['T', 'ram']), '2023-2025': fit(post(K), v, ['T', 'ram'])}
    K = K.copy(); K['Tpost'] = K['T'] * (K.year >= 2023); R[lab]['change from 2023 (interaction)'] = fit(K, v, ['Tpost', 'T', 'ram'], k=20)
    if K.island.nunique() > 1: R[lab]['step/solar islands out'] = fit(K[~K.island.isin(EXCL)], v, ['T', 'ram'], k=20)
# output minus diesel: if counted solar rises in hot sunny months, output responds more than fuel after 2023
for lab, K in (('average grid', D), ('total', None)):
    if K is None: K = tk.merge(tf[['ts', 'l']], on='ts', suffixes=('', '_f')); K['g'] = K.l - K.l_f
    else: K = Df.copy(); K['g'] = K.y - K.f
    R[f'{lab}, output minus diesel'] = {'2018-2022': fit(pre(K), 'g', ['T', 'ram']), '2023-2025': fit(post(K), 'g', ['T', 'ram'])}
S['p88'] = R
json.dump({k: S[k] for k in ('step', 'growth', 'forecast', 'excluded', 'bias_2023_step_islands')}, open(os.path.join(O87, 'summary_solar_check.json'), 'w'), indent=1, default=float)
json.dump({'step': S['step'], 'excluded': EXCL, 'p88': R}, open(os.path.join(O88, 'summary_solar_check.json'), 'w'), indent=1, default=float)
pd.set_option('display.width', 250)
print(pd.DataFrame(S['step']['top'])); print('JUMP', JUMP, 'EXCL', EXCL)
for k, v in G.items(): print(f'{k:60s}', {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})
for k, v in F.items():
    print(k); [print('  h', h, {a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()}) for h, r in v.items()]
print('bias 2023 targets on step islands (%)', S['bias_2023_step_islands'])
for k, v in R.items():
    print(k); [print(f'   {a:48s} {r["pct"]:6.2f} ({r["lo"]:.2f} to {r["hi"]:.2f}) p={r["p"]:.2g} n={r["n"]}') for a, r in v.items()]
