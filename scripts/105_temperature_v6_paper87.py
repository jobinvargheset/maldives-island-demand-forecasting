"""Paper 87, corrected beds: temperature and arrivals model of script 27 (two-way clustered errors), for Online Resource 1, Table S12 part B. No forecasting model is fitted."""
import os, json, io, contextlib, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(here, '27_analysis_v3_paper87.py'), encoding='utf-8').read(); g = {'__name__': 'x', '__file__': os.path.join(here, '27_analysis_v3_paper87.py')}
pre = s[:s.index("if __name__ == '__main__'")]
with contextlib.redirect_stdout(io.StringIO()): exec(compile(pre, '27', 'exec'), g)
OUT = os.path.abspath(os.path.join(here, '..', 'Paper 87_Explainable island demand forecasting', 'results', 'v6'))
src = g['src'].replace("sys.stdout.reconfigure(encoding='utf-8')", 'pass').replace('paper87_panel_v3.csv', 'paper87_panel_v6.csv').replace("os.path.join(OUT, 'results', 'v3')", repr(os.path.join(OUT, 'scratch_v6'))); assert 'paper87_panel_v6.csv' in src and 'scratch_v6' in src
os.makedirs(os.path.join(OUT, 'scratch_v6'), exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, '12', 'exec'), g)
q, p, S = g['q'], g['p'], {}; import statsmodels.formula.api as smf
i, j = s.index("    q['di'] ="), s.index("    print(S['temp_twoway']['t2m']"); import textwrap; g['S'] = S; exec(compile(textwrap.dedent(s[i:j]), 'temp', 'exec'), g); S['n'] = int(len(g['q']))
json.dump(S, open(os.path.join(OUT, 'summary_temperature.json'), 'w'), indent=1); print(json.dumps(S, indent=0))
