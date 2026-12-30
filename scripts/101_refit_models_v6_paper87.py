import sys, os
TAG = sys.argv[1]
"""Paper 87 — explainable forecasting of island electricity demand (monthly).
H1 problem: demand growth is fast and uneven; tourism (guesthouse/hotel beds on inhabited islands) explains it.
H2 drivers: COVID-19 natural experiment; monthly temperature and arrivals effects (fixed effects).
H3 forecasting: global LightGBM vs seasonal naive, seasonal naive+drift, ETS, SARIMA; rolling origin 2023-2025;
    Diebold-Mariano (HLN); ablations; oracle drivers; conformal 90% intervals; leave-one-island-out cold start.
H4 explanation: SHAP. Cross-section of ~185 islands (2022). 2026 island forecasts.
Outputs -> Paper 87_.../results
"""
import os, sys, json, re, warnings, numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import lightgbm as lgb, shap
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
here = os.path.dirname(os.path.abspath(__file__)); base = os.path.join(here, '..')
PR = os.path.join(base, 'data', 'processed'); YB = os.path.join(base, 'data', 'raw', 'statistical_yearbook')
OUT = os.path.join(base, 'Paper 87_Explainable island demand forecasting'); R = os.path.join(OUT, 'results', TAG)
os.makedirs(R, exist_ok=True); os.makedirs(os.path.join(OUT, 'figures'), exist_ok=True)
S = {}; rng = np.random.default_rng(87)
def J(o): return float(o) if isinstance(o, (np.floating, np.integer)) else o

# ======================= data =======================
p = pd.read_csv(os.path.join(PR, f'paper87_panel_{TAG}.csv'))
gm = p[p.island.isin(['k.male', 'k.hulhumale'])].groupby(['year', 'month'], as_index=False).agg(
    kwh=('kwh', 'sum'), flag_kwh=('flag_kwh', 'max'))
keep = [c for c in p.columns if c not in ('island', 'kwh', 'flag_kwh', 'group', 'pop2022', 'area_ha', 'dist_male_km')]
gmx = p[p.island == 'k.male'][keep].merge(gm, on=['year', 'month'])
gmx['island'] = 'k.greatermale'; gmx['group'] = 'GreaterMale_grid'
gmx['pop2022'] = p[p.island.isin(['k.male', 'k.hulhumale'])].drop_duplicates('island').pop2022.sum()
p = pd.concat([p[~p.island.isin(['k.male', 'k.hulhumale'])], gmx], ignore_index=True)
p['date'] = pd.to_datetime(dict(year=p.year, month=p.month, day=1)); p = p.sort_values(['island', 'date'])
p['ly'] = np.log(p.kwh.where(~p.flag_kwh & (p.kwh > 0)))
p['ly_f'] = p.groupby('island').ly.transform(lambda s: s.interpolate(limit_direction='both'))   # filled, for features/baselines only

def _causal(s):
    v = s.values.copy()
    for t in np.where(np.isnan(v))[0]:
        if t >= 13:
            g_ = [v[t - k] - v[t - k - 12] for k in (1, 2, 3) if t - k - 12 >= 0 and not np.isnan(v[t - k] - v[t - k - 12])]
            v[t] = v[t - 12] + (np.mean(g_) if g_ else 0)
    return pd.Series(v, index=s.index).interpolate(limit_direction='both')      # only months before 2019-02 can still use later data
p['ly_f'] = p.groupby('island').ly.transform(_causal)
p['beds_pc'] = p.tourist_beds_local / p.pop2022 * 100   # tourist beds per 100 residents
isl = sorted(p.island.unique()); outer = sorted(p[p.group == 'Outer_island'].island.unique())
S['data'] = dict(islands=len(isl), outer=len(outer), months=int(p.date.nunique()), kwh_flagged=int(p.flag_kwh.sum()))
print('islands', len(isl), 'outer', len(outer))

# ======================= H1 growth =======================
a = p.groupby(['island', 'group', 'year']).agg(kwh=('kwh', 'sum'), n=('ly', 'count'), beds=('tourist_beds_local', 'first'),
                                               gh=('gh_beds', 'first'), pop=('pop2022', 'first')).reset_index()
a = a[a.n >= 11]
g = a.pivot(index='island', columns='year', values='kwh')
grw = pd.DataFrame({'cagr_18_25': ((g[2025] / g[2018]) ** (1 / 7) - 1) * 100, 'cagr_19_25': ((g[2025] / g[2019]) ** (1 / 6) - 1) * 100})
bp = a.pivot(index='island', columns='year', values='beds'); pop = a.groupby('island').pop.first()
grw['beds_2019'] = bp[2019]; grw['beds_2025'] = bp[2025]; grw['pop'] = pop
grw['beds_pc_2025'] = grw.beds_2025 / grw['pop'] * 100; grw['d_beds_pc'] = (grw.beds_2025 - grw.beds_2019) / grw['pop'] * 100
grw['group'] = a.groupby('island').group.first(); grw = grw.reset_index()
grw.to_csv(os.path.join(R, 'T_island_growth.csv'), index=False)
go = grw[grw.group == 'Outer_island'].dropna(subset=['cagr_19_25'])
gm_cagr = float(grw[grw.island == 'k.greatermale'].cagr_19_25.iloc[0])
w = stats.wilcoxon(go.cagr_19_25 - gm_cagr, alternative='greater')
rho = stats.spearmanr(go.d_beds_pc, go.cagr_19_25); rho2 = stats.spearmanr(go.beds_pc_2025, go.cagr_19_25)
ols = smf.ols('cagr_19_25 ~ d_beds_pc + np.log(pop)', go).fit(cov_type='HC3')
# annual panel FE: log kWh on log(1+beds) with island and year effects
ao = a[a.group == 'Outer_island'].copy(); ao['lk'] = np.log(ao.kwh); ao['lb'] = np.log1p(ao.beds)
fe = smf.ols('lk ~ lb + C(island) + C(year)', ao).fit(cov_type='cluster', cov_kwds={'groups': ao.island})
tot = a.groupby(['group', 'year']).kwh.sum().unstack(0)
S['H1'] = dict(outer_cagr_median=float(go.cagr_19_25.median()), outer_cagr_iqr=[float(go.cagr_19_25.quantile(.25)), float(go.cagr_19_25.quantile(.75))],
               outer_cagr_range=[float(go.cagr_19_25.min()), float(go.cagr_19_25.max())], gm_cagr=gm_cagr,
               wilcoxon_outer_gt_gm_p=float(w.pvalue), n_outer_faster=int((go.cagr_19_25 > gm_cagr).sum()), n_outer=len(go),
               spearman_dbeds_growth=[float(rho.correlation), float(rho.pvalue)], spearman_bedspc_growth=[float(rho2.correlation), float(rho2.pvalue)],
               ols_dbeds_coef=float(ols.params['d_beds_pc']), ols_dbeds_ci=[float(x) for x in ols.conf_int().loc['d_beds_pc']], ols_dbeds_p=float(ols.pvalues['d_beds_pc']), ols_r2=float(ols.rsquared),
               fe_bed_elasticity=float(fe.params['lb']), fe_bed_ci=[float(x) for x in fe.conf_int().loc['lb']], fe_bed_p=float(fe.pvalues['lb']),
               outer_total_GWh={int(k): float(v / 1e6) for k, v in tot['Outer_island'].items()},
               gm_total_GWh={int(k): float(v / 1e6) for k, v in tot['GreaterMale_grid'].items()})
print('H1', {k: S['H1'][k] for k in ['outer_cagr_median', 'gm_cagr', 'wilcoxon_outer_gt_gm_p', 'spearman_dbeds_growth', 'ols_dbeds_coef', 'ols_dbeds_p', 'fe_bed_elasticity', 'fe_bed_p']})

# ======================= H2 drivers =======================
# (a) COVID natural experiment: Apr-Jul 2020 vs Apr-Jul 2019, by island
def win(y): return p[(p.year == y) & p.month.isin([4, 5, 6, 7])].groupby('island').kwh.sum(min_count=4)
cv = pd.DataFrame({'k19': win(2019), 'k20': win(2020)}).dropna(); cv['drop_pct'] = (cv.k20 / cv.k19 - 1) * 100
b19 = p[p.year == 2019].groupby('island')[['tourist_beds_local', 'pop2022']].first()
cv = cv.join(b19); cv['beds_pc'] = cv.tourist_beds_local / cv.pop2022 * 100; cv['group'] = p.groupby('island').group.first()
cvo = cv[cv.group == 'Outer_island'].dropna()
r_cv = stats.spearmanr(cvo.beds_pc, cvo.drop_pct)
m_cv = smf.ols('drop_pct ~ beds_pc', cvo).fit(cov_type='HC3')
hi = cvo[cvo.beds_pc >= cvo.beds_pc.median()].drop_pct; lo_ = cvo[cvo.beds_pc < cvo.beds_pc.median()].drop_pct
mw = stats.mannwhitneyu(hi, lo_, alternative='less')
cv.to_csv(os.path.join(R, 'T_covid_natural_experiment.csv'))
# implied tourism share of island demand: slope * beds_pc at 2019 levels
S['H2_covid'] = dict(n=len(cvo), median_drop_pct=float(cvo.drop_pct.median()), spearman=[float(r_cv.correlation), float(r_cv.pvalue)],
                     slope_pct_per_bed_per100=float(m_cv.params['beds_pc']), slope_ci=[float(x) for x in m_cv.conf_int().loc['beds_pc']], slope_p=float(m_cv.pvalues['beds_pc']),
                     intercept=float(m_cv.params['Intercept']), median_drop_high_beds=float(hi.median()), median_drop_low_beds=float(lo_.median()), mw_p=float(mw.pvalue),
                     gm_drop_pct=float(cv.loc['k.greatermale', 'drop_pct']))
print('H2 covid', S['H2_covid'])
# (b) monthly FE: temperature and arrivals (non-COVID months), island-specific trends
q = p[p.group == 'Outer_island'].dropna(subset=['ly']).copy()
q['t2m_anom'] = q.t2m - q.groupby(['atoll', 'month']).t2m.transform('mean')
q['la'] = np.log(q.arrivals.clip(lower=100)); q['la_anom'] = q.la - q.groupby('month').la.transform('mean')
q['lbx'] = np.log1p(q.tourist_beds_local); q['covid'] = ((q.date >= '2020-03-01') & (q.date <= '2021-06-01')).astype(int)
q['tt'] = (q.date.dt.year - 2018) + (q.date.dt.month - 1) / 12; q['bedhi'] = (q.beds_pc >= q.beds_pc.median()).astype(int)
fm = smf.ols('ly ~ t2m + la_anom + la_anom:beds_pc + lbx + covid + C(month) + C(island) + C(island):tt', q).fit(cov_type='cluster', cov_kwds={'groups': q.island})
S['H2_monthly'] = {k: dict(coef=float(fm.params[k]), ci=[float(x) for x in fm.conf_int().loc[k]], p=float(fm.pvalues[k]))
                   for k in ['t2m', 'la_anom', 'la_anom:beds_pc', 'lbx', 'covid']}
S['H2_monthly']['n'] = int(fm.nobs); S['H2_monthly']['r2'] = float(fm.rsquared)
# seasonality amplitude vs tourism: correlation of island monthly profile with arrivals profile
prof = q[q.year.isin([2018, 2019, 2023, 2024, 2025])].copy()
prof['res'] = prof.ly - prof.groupby(['island', 'year']).ly.transform('mean')
apro = prof.groupby('month').la_anom.mean()
cor = prof.groupby('island').apply(lambda d: d.groupby('month').res.mean().corr(apro)).rename('season_corr_arrivals')
bp25 = p[p.year == 2025].groupby('island').beds_pc.first()
tpro = prof.groupby('month').t2m.mean() - prof.t2m.mean()
corT = prof.groupby('island').apply(lambda d: d.groupby('month').res.mean().corr(tpro)).rename('season_corr_temp')
sc = pd.concat([cor, corT, bp25], axis=1).dropna(); r_sc = stats.spearmanr(sc.beds_pc, sc.season_corr_arrivals); r_st = stats.spearmanr(sc.beds_pc, sc.season_corr_temp)
sc.to_csv(os.path.join(R, 'T_season_profiles.csv'))
S['profiles'] = dict(arrivals_vs_temp_profile_corr=float(apro.corr(tpro)))
S['H2_season'] = dict(spearman_bedspc_vs_season_corr=[float(r_sc.correlation), float(r_sc.pvalue)], median_corr=float(sc.season_corr_arrivals.median()), spearman_bedspc_vs_temp_corr=[float(r_st.correlation), float(r_st.pvalue)], median_corr_temp=float(sc.season_corr_temp.median()))
print('H2 monthly', {k: (round(v['coef'], 4), round(v['p'], 4)) if isinstance(v, dict) else v for k, v in S['H2_monthly'].items()}, S['H2_season'], S['profiles'])

# ======================= H3 forecasting =======================
p['tidx'] = (p.year - 2018) * 12 + p.month - 1
W = p.pivot(index='tidx', columns='island', values='ly_f')           # filled log kWh
Y = p.pivot(index='tidx', columns='island', values='ly')             # true (NaN if flagged)
A = p[p.island == isl[0]].set_index('tidx')[['arrivals', 'month', 'year']]
la = np.log(A.arrivals.clip(lower=100))
T = p.pivot(index='tidx', columns='island', values='t2m'); TA = T - T.groupby(A.month).transform(lambda s: s.expanding().mean())
BEDS = p.pivot(index='tidx', columns='island', values='beds_pc'); POPL = np.log(p.groupby('island').pop2022.first())
GH = p.pivot(index='tidx', columns='island', values='gh_beds')
H_LIST = [1, 3, 6, 12]; TMAX = int(p.tidx.max())
FEAT_BASE = ['h', 'tmonth', 'g_now', 'g_3', 'g_12', 'level', 'logpop']
FEAT_TOUR = ['beds_pc', 'd_beds', 'arr_g_now', 'arr_g_12']
FEAT_WX = ['t_anom_now']
FEAT_ORACLE = ['arr_g_target', 't_yoy_target', 'd_beds_target']

def rows_for(origins, hs, islands):
    out = []
    for t in origins:
        for h in hs:
            tau = t + h
            if tau - 12 < 0 or t - 24 < 0: continue
            for i in islands:
                w = W[i]
                if np.isnan(w.get(t, np.nan)) or np.isnan(w.get(tau - 12, np.nan)): continue
                yr_t = int(A.year[t]); yr_tau = int(A.year[tau]) if tau <= TMAX else yr_t + 1
                tidx_tau_ok = tau <= TMAX
                bed_now = BEDS[i][t]; bed_prev = BEDS[i][max(t - 12, 0)]
                rec = dict(island=i, t=t, h=h, tau=tau, tmonth=(t + h) % 12 + 1,
                           g_now=w[t] - w[t - 12], g_3=np.mean([w[t - k] - w[t - k - 12] for k in range(3)]),
                           g_12=np.log(np.exp(w[t - 11:t + 1]).sum() / np.exp(w[t - 23:t - 11]).sum()),
                           level=np.log(np.exp(w[t - 11:t + 1]).mean()), logpop=POPL[i],
                           beds_pc=bed_now, d_beds=bed_now - bed_prev,
                           arr_g_now=la[t] - la[t - 12], arr_g_12=np.log(np.exp(la[t - 11:t + 1]).sum() / np.exp(la[t - 23:t - 11]).sum()),
                           t_anom_now=TA[i][t], base=w[tau - 12],
                           arr_g_target=(la[tau] - la[tau - 12]) if tidx_tau_ok else np.nan,
                           t_yoy_target=(T[i][tau] - T[i][tau - 12]) if tidx_tau_ok else np.nan,
                           d_beds_target=(BEDS[i][tau] - BEDS[i][tau - 12]) if tidx_tau_ok else np.nan,
                           y=Y[i][tau] if tidx_tau_ok else np.nan)
                rec['target'] = rec['y'] - rec['base'] if not np.isnan(rec['y']) else np.nan
                out.append(rec)
    return pd.DataFrame(out)

PARAMS = dict(objective='l1', learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, n_estimators=600, verbose=-1, seed=87)
def fit_lgb(tr, feats, obj='l1', alpha=None):
    prm = dict(PARAMS); prm['objective'] = obj
    if alpha is not None: prm['alpha'] = alpha
    n = prm.pop('n_estimators'); m = lgb.LGBMRegressor(n_estimators=n, **prm); m.fit(tr[feats], tr.target); return m

all_origins = list(range(24, TMAX))
ALL = rows_for(all_origins, H_LIST, isl)
ALL['year_t'] = ALL.t // 12 + 2018
TEST_O = [t for t in all_origins if t >= (2022 - 2018) * 12 + 11]   # origins Dec-2022 .. Nov-2025
VARIANTS = {'LGB_full': FEAT_BASE + FEAT_TOUR + FEAT_WX, 'LGB_no_tourism': FEAT_BASE + FEAT_WX,
            'LGB_no_weather': FEAT_BASE + FEAT_TOUR, 'LGB_base_only': FEAT_BASE,
            'LGB_oracle': FEAT_BASE + FEAT_TOUR + FEAT_WX + FEAT_ORACLE}

from joblib import Parallel, delayed
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
NJ = os.cpu_count(); PARAMS['num_threads'] = 1
r_ = lambda x, d=4: round(float(x), d)
# ---------- tuning: each feature set separately, 2022 origins only ----------
trv = ALL[(ALL.tau <= 47) & ALL.target.notna()]; va = ALL[(ALL.year_t == 2022) & ALL.target.notna() & (ALL.tau <= 59)]
TREES = [50, 100, 200, 400, 800, 1200, 1600, 2400, 3200, 4000]
def tune(v, nl, lr, ml):
    f = VARIANTS[v]; a, b = trv.dropna(subset=f), va.dropna(subset=f); prm = dict(PARAMS, num_leaves=nl, learning_rate=lr, min_data_in_leaf=ml); prm.pop('n_estimators')
    m = lgb.LGBMRegressor(n_estimators=max(TREES), **prm).fit(a[f], a.target)
    return [dict(variant=v, num_leaves=nl, learning_rate=lr, min_data_in_leaf=ml, n_estimators=n, val=float(np.mean(np.abs(m.predict(b[f], num_iteration=n) - b.target)))) for n in TREES]
tn = Parallel(NJ)(delayed(tune)(v, nl, lr, ml) for v in VARIANTS for nl in (4, 7, 15, 31) for lr in (.01, .03, .1) for ml in (20, 60))
tn = pd.DataFrame([x for y_ in tn for x in y_]).sort_values(['variant', 'val']); tn.to_csv(os.path.join(R, 'T_tuning.csv'), index=False)
BEST = {v: g.iloc[0].drop(['variant']).to_dict() for v, g in tn.groupby('variant')}; S['tuning'] = BEST; S['tuning_n'] = int(tn.groupby('variant').size().iloc[0]); print(json.dumps(BEST))

if TAG == 'v6roll':     # extra check A: one common setting for all input sets, three rolling folds, wider grid
    FOLDS = [41, 47, 53]; TREES = [50, 100, 200, 400, 800, 1200, 1600, 2400, 3200, 4000, 5000, 6000]
    def tune2(k, v, nl, lr, ml):
        f = VARIANTS[v]; a = ALL[(ALL.tau <= k) & ALL.target.notna()].dropna(subset=f); b = ALL[(ALL.t >= k) & (ALL.tau <= k + 6) & ALL.target.notna()].dropna(subset=f)
        prm = dict(PARAMS, num_leaves=nl, learning_rate=lr, min_data_in_leaf=ml); prm.pop('n_estimators'); m = lgb.LGBMRegressor(n_estimators=max(TREES), **prm).fit(a[f], a.target)
        return [dict(fold=k, variant=v, num_leaves=nl, learning_rate=lr, min_data_in_leaf=ml, n_estimators=n, val=float(np.mean(np.abs(m.predict(b[f], num_iteration=n) - b.target))), n_val=len(b)) for n in TREES]
    t2 = pd.DataFrame([x for y_ in Parallel(NJ)(delayed(tune2)(k, v, nl, lr, ml) for k in FOLDS for v in VARIANTS for nl in (4, 7, 15, 31) for lr in (.01, .03, .1, .2) for ml in (20, 60, 120)) for x in y_])
    t2.to_csv(os.path.join(R, 'T_tuning_rolling.csv'), index=False); HP = ['num_leaves', 'learning_rate', 'min_data_in_leaf', 'n_estimators']; c_ = t2.groupby(HP).val.mean().sort_values(); print(c_.head(5))
    BEST = {v: dict(zip(HP, c_.index[0])) for v in VARIANTS}; S['tuning'] = BEST; print('common setting', BEST['LGB_full'], flush=True)
def RX(x, f): return pd.concat([x[f].drop(columns=['h', 'tmonth']), pd.get_dummies(x.h.astype(pd.CategoricalDtype(H_LIST)), prefix='h').astype(float),
                                pd.get_dummies(x.tmonth.astype(pd.CategoricalDtype(range(1, 13))), prefix='m').astype(float)], axis=1)
RV = {'Ridge_full': VARIANTS['LGB_full'], 'Ridge_base': FEAT_BASE}; RA = {}
for nm, f in RV.items():
    e_ = {al: float(np.mean(np.abs(make_pipeline(StandardScaler(), Ridge(alpha=al)).fit(RX(trv, f), trv.target).predict(RX(va, f)) - va.target))) for al in (.1, 1, 10, 100, 1000, 3000, 10000)}
    RA[nm] = min(e_, key=e_.get)
S['ridge_alpha'] = RA; print('ridge', RA)

# ---------- monthly-refit forecasts ----------
SEEDS = [87, 1, 2, 3, 4]
def lgbm(tr, f, v, sd):
    prm = dict(PARAMS, seed=sd); b = BEST[v]; prm.update(num_leaves=int(b['num_leaves']), learning_rate=b['learning_rate'], min_data_in_leaf=int(b['min_data_in_leaf'])); prm.pop('n_estimators')
    return lgb.LGBMRegressor(n_estimators=int(b['n_estimators']), **prm).fit(tr[f], tr.target)
def job(t, v, sd):
    f = VARIANTS[v]; tr = ALL[(ALL.tau <= t) & ALL.target.notna()].dropna(subset=f); te = ALL[(ALL.t == t) & ALL.y.notna()]
    return te[['island', 't', 'h']].assign(v=v, sd=sd, f=te.base + lgbm(tr, f, v, sd).predict(te[f]))
L = pd.concat(Parallel(NJ)(delayed(job)(t, v, sd) for t in TEST_O for v in VARIANTS for sd in SEEDS))
key = ['island', 't', 'h']
ev = ALL[ALL.t.isin(TEST_O) & ALL.y.notna()].copy()
ev = ev.merge(L.groupby(key + ['v']).f.mean().unstack('v').reset_index(), on=key, how='left')
sd_ = L[L.v == 'LGB_full'].pivot(index=key, columns='sd', values='f').add_prefix('seed_').reset_index(); ev = ev.merge(sd_, on=key, how='left')
rr = []
for t in TEST_O:
    tr = ALL[(ALL.tau <= t) & ALL.target.notna()]; te = ALL[(ALL.t == t) & ALL.y.notna()]
    if te.empty: continue
    o_ = te[key].copy()
    for nm, f in RV.items(): o_[nm] = te.base + make_pipeline(StandardScaler(), Ridge(alpha=RA[nm])).fit(RX(tr, f), tr.target).predict(RX(te, f))
    rr.append(o_)
ev = ev.merge(pd.concat(rr), on=key, how='left'); ev['SNaive'] = ev.base; ev['SNaive_drift'] = ev.base + ev.g_12


ev.to_csv(os.path.join(R, 'T_forecasts_beds.csv'), index=False); print('forecasts saved', TAG, len(ev), flush=True)
if TAG == 'v6':
    tr = ALL[ALL.target.notna()]; f = VARIANTS['LGB_full']; mf = lgbm(tr, f, 'LGB_full', 87); Xs = tr[f].sample(min(4000, len(tr)), random_state=87); sv = shap.TreeExplainer(mf).shap_values(Xs); imp = pd.Series(np.abs(sv).mean(0), index=f)
    G_ = {'own': ['g_now', 'g_3', 'g_12'], 'tourism': FEAT_TOUR, 'weather': FEAT_WX, 'calendar': ['h', 'tmonth'], 'size': ['level', 'logpop']}; S['shap_share'] = {k: float(imp[v].sum() / imp.sum()) for k, v in G_.items()}; np.save(os.path.join(R, 'shap_values.npy'), sv); Xs.to_csv(os.path.join(R, 'shap_X.csv'), index=False)

    def cj(i, t, sd):
        f = VARIANTS['LGB_full']; tr = ALL[(ALL.tau <= t) & ALL.target.notna() & (ALL.island != i)]; te = ALL[(ALL.t == t) & (ALL.island == i) & ALL.y.notna()]
        return te[key].assign(sd=sd, f=te.base + lgbm(tr, f, 'LGB_full', sd).predict(te[f])) if len(te) else None
    cd = pd.concat([x for x in Parallel(NJ)(delayed(cj)(i, t, sd) for sd in SEEDS for t in TEST_O for i in outer) if x is not None]); cd.to_csv(os.path.join(R, 'T_cold_lgb.csv'), index=False); print('cold start saved', len(cd), flush=True)
json.dump(S, open(os.path.join(R, 'summary.json'), 'w'), indent=1, default=J); print('DONE', TAG, flush=True)
