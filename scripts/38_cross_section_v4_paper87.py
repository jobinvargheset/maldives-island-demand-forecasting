"""Paper 87 v4: cross-section with the repeated figures outside STELCO read as 2022 (evidence: script 35, Paper 88 v3). Main sample leaves out Adh. Omadhoo,
whose repeated figures fit 2021. The 2021 reading and Omadhoo kept in are sensitivity checks. Estimation code is that of script 28. Writes results/v4."""
import os, io, json, contextlib, runpy, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.join(here, '..', 'Paper 87_Explainable island demand forecasting', 'results', 'v3'); V4 = V3[:-2] + 'v4'; os.makedirs(V4, exist_ok=True)
src = open(os.path.join(here, '28_cross_section_v3_paper87.py'), encoding='utf8').read(); src = src[:src.index("pd.concat(T).to_csv")]; G = {'__file__': os.path.join(here, '28_cross_section_v3_paper87.py'), '__name__': 'x'}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src.replace("sys.stdout.reconfigure(encoding='utf-8'); ", ''), '28', 'exec'), G)
fit, S, T = G['fit'], G['S'], pd.concat(G['T']); fl = lambda o: [y for v in (o.values() if isinstance(o, dict) else o) for y in fl(v)] if isinstance(o, (dict, list)) else [o]
A, B = fl(S), fl(json.load(open(os.path.join(V3, 'summary_cross_section.json')))); assert len(A) == len(B) and all((a != a and b != b) or abs(a - b) <= 1e-9 * max(1, abs(b)) for a, b in zip(A, B)), 'v3 not reproduced'; print('v3 reproduced,', len(A), 'values, NaN in', sum(a != a for a in A))
d = T[(T.reading == 2022) & (T.island != 'adh.omadhoo')]; S['main_2022'] = dict(all=fit(d), stelco=fit(d[d.stelco]), other=fit(d[~d.stelco]), n_stelco=int(d.stelco.sum()), n_other=int((~d.stelco).sum()))
T['in_main_sample'] = (T.reading == 2022) & (T.island != 'adh.omadhoo'); T.to_csv(os.path.join(V4, 'T_cross_section_both_readings.csv'), index=False); json.dump(S, open(os.path.join(V4, 'summary_cross_section.json'), 'w'), indent=1); print(json.dumps(S['main_2022'], indent=0))
