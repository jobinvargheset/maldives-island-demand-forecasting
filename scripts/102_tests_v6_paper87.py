"""Paper 87, corrected tourist beds (30 Dec 2026): accuracy and Diebold-Mariano tests from the refitted forecasts. The rules were fixed before the corrected forecasts were seen.
ETS, SARIMA and their average do not use beds, so their saved forecasts are reused. Main variance: Bartlett weights, autocovariances divided by n."""
import os, sys, json, numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); pd.set_option('display.width', 220)
here = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(here); P87 = os.path.join(M, 'Paper 87_Explainable island demand forecasting'); OUT = os.path.join(P87, 'results', 'v6'); os.makedirs(OUT, exist_ok=True)
src = open(os.path.join(here, '88_dm_one_estimator_paper87.py'), encoding='utf-8').read(); exec(src[src.index('def scales'):src.index('def dm(')]); exec(src[src.index('def holm'):src.index('res = {}')])
def dm(d, h, div='n'):
    d = np.asarray(d, float); n = len(d); m = d.mean(); g = [np.sum((d[k:] - m) * (d[:n - k] - m)) / (n if div == 'n' else n - k) for k in range(h)]; v = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h)); s = m / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n); return s, 2 * stats.t.sf(abs(s), n - 1)
def load(tag):
    f = pd.read_csv(os.path.join(P87, 'results', tag, 'T_forecasts_beds.csv')); st = {'v6': 'v3', 'v6roll': 'v3', 'v6fuel': 'v3', 'v6alt': 'alt', 'v6both': 'v2'}[tag]
    o = pd.read_csv(os.path.join(P87, 'results', st, 'T_forecasts_test.csv'))[['island', 't', 'h', 'ETS', 'SARIMA']]
    if tag == 'v6fuel' and os.path.exists(os.path.join(OUT, 'T_fuel_stat.csv')):
        z = pd.read_csv(os.path.join(OUT, 'T_fuel_stat.csv')); o = pd.concat([o[~o.island.isin(z.island)], z])
    f = f.merge(o, on=['island', 't', 'h'], how='left'); assert f[['ETS', 'SARIMA']].notna().all().all()
    f['Avg'] = (f.ETS + f.SARIMA) / 2; f['Avg_LGB'] = (f.ETS + f.SARIMA + f.LGB_full) / 3; f['Avg_LGBoracle'] = (f.ETS + f.SARIMA + f.LGB_oracle) / 3; return f
def ape(f, m): return 100 * np.abs(np.exp(f[m] - f.y) - 1)
def tests(f, sc, L, pct=False):
    r = []; e = (lambda m: ape(f, m)) if pct else (lambda m: np.abs(np.exp(f[m]) - np.exp(f.y)) / sc)
    for a, b in L:
        for h in (1, 3, 6, 12):
            q = f.h == h; d = (e(a) - e(b))[q].groupby(f.t[q]).mean().sort_index(); s, p = dm(d, h); s2, p2 = dm(d, h, 'n-k'); r.append(dict(a=a, b=b, h=h, diff=d.mean(), stat=s, p=p, stat_nk=s2, p_nk=p2, n=len(d)))
    return pd.DataFrame(r)
def primary(f, sc, pct=False): T = tests(f, sc, PAIRS, pct); T['holm'] = holm(T.p); T['holm_nk'] = holm(T.p_nk); return T
MODELS = ['SNaive', 'SNaive_drift', 'ETS', 'SARIMA', 'Avg', 'LGB_base_only', 'LGB_no_tourism', 'LGB_no_weather', 'LGB_full', 'Ridge_base', 'Ridge_full', 'Avg_LGB', 'LGB_oracle', 'Avg_LGBoracle']
def acc(f, sc): return pd.DataFrame([dict(h=h, model=m, MAPE=ape(g, m).mean(), MdAPE=ape(g, m).median(), MASE=(np.abs(np.exp(g[m]) - np.exp(g.y)) / sc[g.index]).mean(), bias_pct=100 * (np.exp(g[m] - g.y) - 1).mean(), n=len(g)) for h, g in f.groupby('h') for m in MODELS])
if __name__ == '__main__':
    S = {}; allp = []
    for tag, panel in (('v6', 'paper87_panel_v6.csv'), ('v6alt', 'paper87_panel_v6alt.csv'), ('v6both', 'paper87_panel_v6both.csv'), ('v6roll', 'paper87_panel_v6.csv'), ('v6fuel', 'paper87_panel_v6fuel.csv')):
        f = load(tag)
        sc = f.island.map(scales(panel)); A = acc(f, sc); A.to_csv(os.path.join(OUT, f'T_accuracy_{tag}.csv'), index=False); T = primary(f, sc); T['choice'] = tag; allp.append(T)
        print('\n==', tag); print(A.pivot(index='model', columns='h', values='MAPE').reindex(MODELS).round(2).to_string()); print(T[['a', 'b', 'h', 'diff', 'stat', 'p', 'holm', 'holm_nk']].round(4).to_string(index=False)); print('n Holm<0.05:', (T.holm < .05).sum(), ' with n-k:', (T.holm_nk < .05).sum())
        if tag == 'v6':
            T = primary(f, sc, True); T['choice'] = 'v6 percentage errors'; allp.append(T); print('percentage errors'); print(T[['b', 'h', 'diff', 'p', 'holm', 'holm_nk']].round(4).to_string(index=False)); print((T.holm < .05).sum(), (T.holm_nk < .05).sum())
            X = tests(f, sc, EXP); X.to_csv(os.path.join(OUT, 'T_dm_exploratory.csv'), index=False); X['c'] = X['diff'].round(3).astype(str) + ' p=' + X.p.round(3).astype(str); print(X.pivot(index=['a', 'b'], columns='h', values='c').to_string()); f.to_csv(os.path.join(OUT, 'T_forecasts_v6.csv'), index=False)
            g = f.assign(a=ape(f, 'LGB_full'), b=ape(f, 'Avg'), e=ape(f, 'ETS'), yr=f.tau // 12 + 2018); S['grids_avg_better'] = {int(h): int((z.a > z.b).sum()) for h, z in g.groupby(['h', 'island'])[['a', 'b']].mean().groupby('h')}
            S['seed_range'] = {int(h): [min(ape(z, f'seed_{s}').mean() for s in (87, 1, 2, 3, 4)), max(ape(z, f'seed_{s}').mean() for s in (87, 1, 2, 3, 4))] for h, z in f.groupby('h')}
            S['by_year'] = {f'{int(y)}-{int(h)}': [z.a.mean(), z.b.mean(), float((z.Avg < z.y).mean())] for (y, h), z in g.groupby(['yr', 'h'])}
            S['grid_error_avg'] = {int(h): [z.min(), z.median(), z.max(), z.idxmin()[1], z.idxmax()[1]] for h, z in g.groupby(['h', 'island']).b.mean().groupby('h')}
            sol = json.load(open(os.path.join(P87, 'results', 'v3', 'summary_v3.json')))['solar_suspects']; S['excl_solar'] = {m: {int(h): ape(z, m).mean() for h, z in f[~f.island.isin(sol)].groupby('h')} for m in ('ETS', 'Avg', 'LGB_full')}; S['excl_rakeedhoo'] = {m: {int(h): ape(z, m).mean() for h, z in f[f.island != 'v.rakeedhoo'].groupby('h')} for m in ('ETS', 'Avg', 'LGB_base_only', 'LGB_full')}
            print(json.dumps(S, indent=0, default=float))
    pd.concat(allp).to_csv(os.path.join(OUT, 'T_dm_primary_all_choices.csv'), index=False); json.dump(S, open(os.path.join(OUT, 'summary_tests.json'), 'w'), indent=1, default=float)
