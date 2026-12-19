"""Paper 87 v3: extra exploratory tests from saved forecasts (every LightGBM version against the simple methods; cold start vs SARIMA)."""
import os, sys, json, numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
here = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(here, '..', 'Paper 87_Explainable island demand forecasting', 'results', 'v3')
ev = pd.read_csv(os.path.join(R, 'T_forecasts_test.csv')); src = open(os.path.join(here, '27_analysis_v3_paper87.py'), encoding='utf-8').read()
a = src.index('    def dm_hln(d, h):'); b = src.index('    def dm(a, b, d, fam):'); import textwrap; exec(textwrap.dedent(src[a:b]))
p = pd.read_csv(os.path.join(R, 'T_accuracy.csv'))
# island MASE scale recovered from the panel exactly as in script 16
s16 = src[:src.index("if __name__")].replace('os.path.abspath(__file__)', 'here_file'); here_file = os.path.abspath(__file__)
import io, contextlib
g = {'__name__': 'x', '__file__': os.path.join(here, '27_analysis_v3_paper87.py')}
with contextlib.redirect_stdout(io.StringIO()):
    so = sys.stdout; exec(compile(src[:src.index("if __name__")], '16', 'exec'), g); code = g['src'].replace("sys.stdout.reconfigure(encoding='utf-8')", 'pass'); exec(compile(code, '12', 'exec'), g)
W, isl = g['W'], g['isl']; scale = {i: np.nanmean(np.abs(np.exp(W[i][12:60].values) - np.exp(W[i][0:48].values))) for i in isl}
ase = lambda c, d: np.abs(np.exp(d[c]) - np.exp(d.y)) / d.island.map(scale)
out = []
for x, y in [(m, r) for m in ['LGB_base_only', 'LGB_no_tourism', 'LGB_no_weather', 'LGB_full'] for r in ['ETS', 'SARIMA', 'Avg']]:
    for h, d in ev.groupby('h'):
        s = (ase(x, d) - ase(y, d)).groupby(d.t).mean().sort_index(); st, pv, fb, n = dm_hln(s, int(h)); out.append(dict(a=x, b=y, h=int(h), diff=s.mean(), p=pv, fallback=fb))
o = pd.DataFrame(out); o.to_csv(os.path.join(R, 'T_dm_variants.csv'), index=False); o['c'] = o['diff'].round(3).astype(str) + ' p=' + o.p.round(4).astype(str); print(o.pivot(index=['a', 'b'], columns='h', values='c').to_string())
e2 = ev[ev.island != 'v.rakeedhoo']; print('excl Rakeedhoo', {m: {int(h): round(float((np.abs(np.exp(d[m] - d.y) - 1)).mean() * 100), 2) for h, d in e2.groupby('h')} for m in ['ETS', 'Avg', 'LGB_base_only', 'LGB_full']})
cf = pd.read_csv(os.path.join(R, 'T_conformal_rows.csv')); c = cf[cf.rule == 'all_past']; print('coverage excl Rakeedhoo', c[c.island != 'v.rakeedhoo'].groupby('h').inside.mean().round(3).to_dict()); print(c.groupby('island').inside.mean().sort_values().head(4).round(3).to_dict())
