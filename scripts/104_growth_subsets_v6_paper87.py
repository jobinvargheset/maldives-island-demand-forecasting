"""Paper 87, corrected beds: growth against beds for two end points, subsets for the solar question, short-record comparison. Reads saved results only."""
import os, sys, json, glob, importlib.util, numpy as np, pandas as pd
from scipy import stats
here = os.path.dirname(os.path.abspath(__file__)); sp = importlib.util.spec_from_file_location('t102', os.path.join(here, '102_tests_v6_paper87.py')); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
S = {}; D = T.OUT + '/'; g = pd.read_csv(D + 'T_island_growth.csv'); o = g[g.group == 'Outer_island'].copy()
b = pd.read_csv(os.path.join(T.M, 'data', 'processed', 'paper87_beds_island_year_v6.csv')); B = b.pivot_table(index='island', columns='year', values='tourist_beds_local'); print('bed years', list(B.columns))
for y in (2019, 2024, 2025): o[f'b{y}'] = o.island.map(B[y])
print('islands without a bed row', o[o[['b2019', 'b2024', 'b2025']].isna().any(axis=1)].island.tolist()); z = o.dropna(subset=['cagr_19_25'])
for end in (2024, 2025):
    d = 100 * (z[f'b{end}'] - z.b2019) / z['pop']; l = np.log1p(z[f'b{end}']) - np.log1p(z.b2019); k = z.island != 'v.rakeedhoo'
    for n, x, y in (('per 100', d, z.cagr_19_25), ('per 100, no Rakeedhoo', d[k], z.cagr_19_25[k]), ('log', l, z.cagr_19_25)): r = stats.spearmanr(x, y); S[f'growth-beds to {end}, {n}'] = [float(r.correlation), float(r.pvalue), len(x)]
    S[f'saved d_beds_pc matches {end}'] = bool(np.allclose(d, z.d_beds_pc, atol=1e-6)); S[f'max d {end}'] = [z.island[d.idxmax()], float(d.max())]
f = pd.read_csv(os.path.join(T.OUT, 'T_forecasts_v6.csv')); sc = f.island.map(T.scales('paper87_panel_v6.csv')); e = json.load(open(glob.glob(os.path.join(T.P87, '**', 'summary_solar_check.json'), recursive=True)[0])); X = e['excluded']; print('excluded', X, e['step'].get('jump', ''))
q = f[(f.t >= 72) & ~f.island.isin(X)]; S['from Jan 2024, nine grids out'] = {m: {int(h): T.ape(v, m).mean() for h, v in q.groupby('h')} for m in ('ETS', 'SARIMA', 'Avg', 'LGB_full', 'LGB_base_only')}; S['n'] = {int(h): len(v) for h, v in q.groupby('h')}
print(json.dumps(e['bias_2023_step_islands'], default=str)[:600])
m = f[(f.island == 'adh.mandhoo') & (f.t + f.h == 68)]; print('Mandhoo Sep 2023 scored', len(m)); r = f[~((f.island == 'adh.mandhoo') & (f.t + f.h == 68))]; S['without Mandhoo Sep 2023'] = {k: {int(h): T.ape(v, k).mean() for h, v in r.groupby('h')} for k in ('Avg', 'LGB_full')}
P = sorted(glob.glob(os.path.join(T.OUT, 'part_short_*.csv')))
if len(P) == 3:
    s = pd.concat(map(pd.read_csv, P)); s.to_csv(os.path.join(T.OUT, 'T_short_record_simple.csv'), index=False); c = pd.read_csv(D + 'T_cold_lgb.csv'); w = c.pivot_table(index=['island', 't', 'h'], columns='sd', values='f'); c = pd.DataFrame({'Cold_LGB': w.mean(axis=1), 'Cold_87': w[87]}).reset_index()
    v = f[f.island.isin(o.island)].merge(c, on=['island', 't', 'h']).merge(s, on=['island', 't', 'h']); assert len(v) == len(f[f.island.isin(o.island)]); v['Avg25'] = (v.ETS25 + v.SAR25) / 2; v.to_csv(os.path.join(T.OUT, 'T_short_record_forecasts.csv'), index=False); vs = v.island.map(T.scales('paper87_panel_v6.csv'))
    M = ['Cold_LGB', 'Cold_87', 'ETS25', 'SAR25', 'Avg25', 'SNaive', 'SNaive_drift', 'Avg']; A = pd.DataFrame([dict(h=h, model=m, MAPE=T.ape(x, m).mean(), MdAPE=T.ape(x, m).median()) for h, x in v.groupby('h') for m in M]); A.to_csv(os.path.join(T.OUT, 'T_short_record_accuracy.csv'), index=False); print(A.pivot(index='model', columns='h', values='MAPE').round(2).to_string())
    C = T.tests(v, vs, [('Cold_LGB', 'Avg25'), ('Cold_LGB', 'ETS25'), ('Cold_LGB', 'SAR25')]); C.to_csv(os.path.join(T.OUT, 'T_short_record_tests.csv'), index=False); print(C.round(4).to_string())
json.dump(S, open(os.path.join(T.OUT, 'summary_growth_subsets.json'), 'w'), indent=1, default=float); print(json.dumps(S, indent=0, default=float))
