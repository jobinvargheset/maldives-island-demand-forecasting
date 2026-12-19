"""Paper 87 v3: next-month temperature check with the lead taken from the full monthly series (script 27 first skipped removed months).
Updates temp_lead in results/v3/summary_v3.json and prints alternative standard errors."""
import os, sys, json, io, contextlib, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(here, '27_analysis_v3_paper87.py'), encoding='utf-8').read(); g = {'__name__': 'x', '__file__': os.path.join(here, '27_analysis_v3_paper87.py')}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(s[:s.index('if __name__')], '27', 'exec'), g); exec(compile(g['src'].replace("sys.stdout.reconfigure(encoding='utf-8')", 'pass'), '12', 'exec'), g)
q, p, smf, R = g['q'], g['p'], g['smf'], g['R']; q['di'] = (q.date.dt.year - 2018) * 12 + q.date.dt.month; q['lead'] = p.groupby('island').t2m.shift(-1).reindex(q.index); ql = q.dropna(subset=['lead'])
f = 'ly ~ t2m + la_anom + la_anom:beds_pc + lbx + covid + C(month) + C(island) + C(island):tt + C(year) + lead'; G = np.column_stack([pd.factorize(ql.island)[0], ql.di])
for nm, gr in (('two-way', G), ('month', G[:, 1]), ('island', G[:, 0])):
    m = smf.ols(f, ql).fit(cov_type='cluster', cov_kwds={'groups': gr}); print(nm, {k: [round(float(v), 4) for v in (m.params[k], m.bse[k], m.pvalues[k])] for k in ('t2m', 'lead')}, 'n', int(m.nobs))
    if nm == 'month': keep = [float(m.params['lead']), float(m.pvalues['lead'])]
    if nm == 'two-way': tw = [float(m.params['lead']), float(m.pvalues['lead'])]
fn = os.path.join(R, 'summary_v3.json'); S = json.load(open(fn)); S['temp_lead'] = tw; S['temp_lead_month_clusters'] = keep; json.dump(S, open(fn, 'w'), indent=1)
