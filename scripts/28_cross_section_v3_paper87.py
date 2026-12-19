"""Paper 87 v3: cross-section of electricity per resident on tourist beds, allowing for the repeated yearbook figures.
Islands outside STELCO have ONE published year of output, printed as both 2021 and 2022. Both readings are estimated:
 reading 2021: STELCO 2021 output, beds at end-2020 (last published count before 2021); reading 2022: STELCO 2022 output, beds at end-2022.
Adh. Omadhoo follows the same rule (its figures are one year too). STELCO-only and non-STELCO-only versions are sensitivity checks."""
import os, sys, json, numpy as np, pandas as pd, statsmodels.formula.api as smf
sys.stdout.reconfigure(encoding='utf-8'); here = os.path.dirname(os.path.abspath(__file__)); PR = os.path.join(here, '..', 'data', 'processed')
OUT = os.path.join(here, '..', 'Paper 87_Explainable island demand forecasting', 'results'); R = os.path.join(OUT, 'v3')
c = pd.read_csv(os.path.join(OUT, 'v2', 'T_cross_section_2022.csv')); e = pd.read_csv(os.path.join(PR, 'energy_panel_island_month.csv')); e['island'] = e.island.replace({'m.dhiggar': 'm.dhiggaru'}); c['island'] = c.island.replace({'m.dhiggar': 'm.dhiggaru'})
st = set(e[e.litres.notna()].island); b = pd.read_csv(os.path.join(PR, 'paper87_beds_island_year.csv')); b['bkey'] = b.island.str.replace(r'[^a-z\.]', '', regex=True)
B = b.groupby(['bkey', 'year']).tourist_beds_local.sum().unstack(); print('bed years', list(B.columns))
hk = [k for k in B.index if k in ('s.hulhudhoo', 's.meedhoo', 's.meedho', 's.hulhumeedhoo')]
def beds(y): v = c.bkey.map(B[y]).fillna(0); v[c.island.str.contains('hulhumeedhoo')] = B.loc[hk, y].sum(); return v
f0 = 'np.log(kpc) ~ np.log(pop) + np.log1p(bpc) + np.log(dist)'; k = 'np.log1p(bpc)'
def fit(d):
    m = smf.ols(f0, d).fit(cov_type='HC3'); r = dict(n=len(d), b=float(m.params[k]), ci=[float(x) for x in m.conf_int().loc[k]], p=float(m.pvalues[k]), n_t=int((d.bpc > 0).sum()), med_t=float(d[d.bpc > 0].kpc.median()), med_n=float(d[d.bpc == 0].kpc.median()))
    if d.atoll.nunique() > 5: x = smf.ols(f0 + ' + C(atoll)', d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.atoll)[0]}); r.update(b_fe=float(x.params[k]), p_fe=float(x.pvalues[k]), ci_fe=[float(v) for v in x.conf_int().loc[k]])
    return r
S, T = {}, []
for yr, by in ((2021, 2020), (2021, 2021), (2022, 2022)):
    q = e[(e.year == yr) & (e.kwh > 0)].groupby('island').agg(kwh=('kwh', 'sum'), n=('month', 'size')); d = c[['island', 'key', 'bkey', 'pop', 'dist', 'atoll']].copy()
    d['kwh'] = d.island.map(q.kwh) * 1000; d['n_months'] = d.island.map(q.n); d['beds'] = beds(by); d['stelco'] = d.island.isin(st); d['kpc'] = d.kwh / d['pop']; d['bpc'] = d.beds / d['pop'] * 100; d['reading'] = yr; d['beds_year'] = by
    print(yr, by, 'matched', d.kwh.notna().sum(), 'of', len(d), 'short', d[d.n_months < 12].island.tolist()); d = d[d.n_months == 12]
    S[f'out{yr}_beds{by}'] = dict(all=fit(d), stelco=fit(d[d.stelco]), other=fit(d[~d.stelco]), n_stelco=int(d.stelco.sum()), n_other=int((~d.stelco).sum())); T.append(d)
pd.concat(T).to_csv(os.path.join(R, 'T_cross_section_both_readings.csv'), index=False); json.dump(S, open(os.path.join(R, 'summary_cross_section.json'), 'w'), indent=1); print(json.dumps(S, indent=0))
