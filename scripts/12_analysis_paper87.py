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
OUT = os.path.join(base, 'Paper 87_Explainable island demand forecasting'); R = os.path.join(OUT, 'results')
os.makedirs(R, exist_ok=True); os.makedirs(os.path.join(OUT, 'figures'), exist_ok=True)
S = {}; rng = np.random.default_rng(87)
def J(o): return float(o) if isinstance(o, (np.floating, np.integer)) else o

# ======================= data =======================
p = pd.read_csv(os.path.join(PR, 'paper87_panel.csv'))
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
def win(y): return p[(p.year == y) & p.month.isin([4, 5, 6, 7])].groupby('island').kwh.sum()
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
T = p.pivot(index='tidx', columns='island', values='t2m'); TA = T - T.groupby(A.month).transform('mean')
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
grid = []
trv = ALL[(ALL.tau <= (2022 - 2018) * 12 - 1) & ALL.target.notna()]
va = ALL[(ALL.year_t == 2022) & ALL.target.notna() & (ALL.tau <= (2023 - 2018) * 12 - 1)]
for nl in (7, 15, 31):
    for ne in (300, 600, 1200):
        for lr in (0.01, 0.03):
            PARAMS.update(num_leaves=nl, n_estimators=ne, learning_rate=lr); m_ = fit_lgb(trv, FEAT_BASE + FEAT_TOUR + FEAT_WX)
            grid.append(dict(num_leaves=nl, n_estimators=ne, learning_rate=lr,
                             val_mae_log=float(np.mean(np.abs(m_.predict(va[FEAT_BASE + FEAT_TOUR + FEAT_WX]) - va.target)))))
grid = pd.DataFrame(grid).sort_values('val_mae_log'); grid.to_csv(os.path.join(R, 'T_lgb_tuning.csv'), index=False)
bst = grid.iloc[0]; PARAMS.update(num_leaves=int(bst.num_leaves), n_estimators=int(bst.n_estimators), learning_rate=float(bst.learning_rate))
S['tuning'] = dict(best={k: float(v) for k, v in bst.items()}, n_val=int(len(va)), worst_val=float(grid.val_mae_log.max()))
print('tuning best', S['tuning'])
pred = []
for Yr in range(2021, 2026):
    cut = (Yr - 2018) * 12 - 1          # train on targets observed up to Dec of Yr-1
    tr = ALL[(ALL.tau <= cut) & ALL.target.notna()]
    te = ALL[(ALL.year_t == Yr) & (ALL.t < TMAX)].copy()
    if te.empty: continue
    for v, feats in VARIANTS.items():
        m = fit_lgb(tr, feats); te[v] = te.base + m.predict(te[feats])
    print('fitted year', Yr, 'train rows', len(tr), 'test rows', len(te))
    pred.append(te)
pred = pd.concat(pred, ignore_index=True)
pred['SNaive'] = pred.base; pred['SNaive_drift'] = pred.base + pred.g_12

# ETS and SARIMA per island and origin (test origins only, plus 2022 for calibration of nothing)
def fc_stats(i, t, H):
    y = W[i][:t + 1].values
    out = {}
    try:
        e = ExponentialSmoothing(y, trend='add', damped_trend=True, seasonal='add', seasonal_periods=12).fit(optimized=True)
        out['ETS'] = e.forecast(H)
    except Exception: out['ETS'] = np.full(H, np.nan)
    try:
        s = SARIMAX(y, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend='c').fit(disp=False, maxiter=200)
        out['SARIMA'] = s.forecast(H)
    except Exception: out['SARIMA'] = np.full(H, np.nan)
    return out
sm_rows = []
for t in TEST_O:
    for i in isl:
        f = fc_stats(i, t, 12)
        for h in H_LIST: sm_rows.append(dict(island=i, t=t, h=h, ETS=f['ETS'][h - 1], SARIMA=f['SARIMA'][h - 1]))
sm = pd.DataFrame(sm_rows)
ev = pred[pred.t.isin(TEST_O) & pred.y.notna()].merge(sm, on=['island', 't', 'h'], how='left')
ev['Ens_ETS_SARIMA'] = (ev.ETS + ev.SARIMA) / 2; ev['Ens_ETS_LGB'] = (ev.ETS + ev.LGB_full) / 2; ev['Ens_ETS_LGBoracle'] = (ev.ETS + ev.LGB_oracle) / 2
MODELS = ['SNaive', 'SNaive_drift', 'ETS', 'SARIMA', 'LGB_base_only', 'LGB_no_tourism', 'LGB_no_weather', 'LGB_full', 'LGB_oracle', 'Ens_ETS_SARIMA', 'Ens_ETS_LGB', 'Ens_ETS_LGBoracle']
# MASE scale: in-sample seasonal naive MAE (2018-2022) per island, kWh
scale = {i: np.nanmean(np.abs(np.exp(W[i][12:60].values) - np.exp(W[i][0:48].values))) for i in isl}
for m in MODELS:
    ev[f'ae_{m}'] = np.abs(np.exp(ev[m]) - np.exp(ev.y)); ev[f'ape_{m}'] = ev[f'ae_{m}'] / np.exp(ev.y) * 100
    ev[f'ase_{m}'] = ev[f'ae_{m}'] / ev.island.map(scale)
ev.to_csv(os.path.join(R, 'T_forecasts_test.csv'), index=False)
acc = []
for h in H_LIST:
    d = ev[ev.h == h]
    for m in MODELS:
        acc.append(dict(h=h, model=m, MASE=d[f'ase_{m}'].mean(), MAPE=d[f'ape_{m}'].mean(), MdAPE=d[f'ape_{m}'].median(), n=int(d[f'ae_{m}'].notna().sum())))
acc = pd.DataFrame(acc); acc.to_csv(os.path.join(R, 'T_accuracy_by_horizon.csv'), index=False)
print(acc.pivot(index='model', columns='h', values='MAPE').round(2).to_string())

def dm_hln(e1, e2, h):
    d = np.asarray(e1) - np.asarray(e2); d = d[~np.isnan(d)]; n = len(d); dm = d.mean()
    gam = [np.mean((d[k:] - dm) * (d[:n - k] - dm)) for k in range(h)]
    v = (gam[0] + 2 * sum(gam[1:])) / n
    if v <= 0: v = gam[0] / n
    stat = dm / np.sqrt(v) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), n - 1))
dms = []
for h in H_LIST:
    d = ev[ev.h == h]
    for ref in ['SNaive', 'SNaive_drift', 'ETS', 'SARIMA', 'LGB_no_tourism', 'LGB_no_weather']:
        s_ = d.groupby('t').apply(lambda g: (g[f'ase_{ref}'] - g['ase_LGB_full']).mean()).sort_index()
        st_, pv = dm_hln(s_.values, np.zeros(len(s_)), h)
        dms.append(dict(h=h, reference=ref, mean_MASE_diff=float(s_.mean()), DM_stat=st_, p=pv, n_origins=len(s_)))
    for cand in ['SARIMA', 'Ens_ETS_SARIMA', 'Ens_ETS_LGB', 'LGB_oracle', 'Ens_ETS_LGBoracle']:
        s_ = d.groupby('t').apply(lambda g: (g['ase_ETS'] - g[f'ase_{cand}']).mean()).sort_index()
        st_, pv = dm_hln(s_.values, np.zeros(len(s_)), h)
        dms.append(dict(h=h, reference=f'ETS_vs_{cand}', mean_MASE_diff=float(s_.mean()), DM_stat=st_, p=pv, n_origins=len(s_)))
dms = pd.DataFrame(dms); dms.to_csv(os.path.join(R, 'T_diebold_mariano.csv'), index=False)
print(dms.round(4).to_string())
best_base = {h: acc[(acc.h == h) & acc.model.isin(['SNaive', 'SNaive_drift', 'ETS', 'SARIMA'])].sort_values('MASE').iloc[0].model for h in H_LIST}
S['H3'] = dict(test_origins=[int(min(TEST_O)), int(max(TEST_O))], n_eval=int(len(ev)), best_baseline=best_base,
               accuracy={f"h{h}": {m: dict(MASE=float(acc[(acc.h == h) & (acc.model == m)].MASE.iloc[0]), MAPE=float(acc[(acc.h == h) & (acc.model == m)].MAPE.iloc[0]))
                                   for m in MODELS} for h in H_LIST})

# ---- conformal 90% intervals (calibrated on previous year's out-of-sample log errors, same horizon) ----
pred['res'] = pred.y - pred.LGB_full
cov_rows = []
for Yr in range(2023, 2026):
    for h in H_LIST:
        cal = pred[(pred.year_t == Yr - 1) & (pred.h == h)].res.dropna().abs()
        qh = np.quantile(cal, 0.9 * (1 + 1 / len(cal)))
        te = ev[(ev.t // 12 + 2018 == Yr) & (ev.h == h)]
        inside = ((te.y >= te.LGB_full - qh) & (te.y <= te.LGB_full + qh))
        cov_rows.append(dict(year=Yr, h=h, q_log=qh, width_pct=(np.exp(qh) - np.exp(-qh)) * 100, coverage=float(inside.mean()), n=len(te)))
cov = pd.DataFrame(cov_rows); cov.to_csv(os.path.join(R, 'T_conformal_coverage.csv'), index=False)
cov = cov[cov.n > 0]
S['conformal'] = dict(mean_coverage=float(np.average(cov.coverage, weights=cov.n)),
                      by_h={int(h): dict(coverage=float(np.average(g.coverage, weights=g.n)), width_pct=float(g.width_pct.mean())) for h, g in cov.groupby('h')})
print('conformal', S['conformal'])

# ---- leave-one-island-out cold start (only 25 months of history before origin) ----
lo = []
cut = (2023 - 2018) * 12 - 1
for i in outer:
    tr = ALL[(ALL.tau <= cut) & ALL.target.notna() & (ALL.island != i)]
    m = fit_lgb(tr, VARIANTS['LGB_full'])
    te = ev[ev.island == i].copy()
    if te.empty: continue
    te['LGB_loio'] = te.base + m.predict(te[VARIANTS['LGB_full']]); lo.append(te)
lo = pd.concat(lo); lo['ape_LGB_loio'] = np.abs(np.exp(lo.LGB_loio) - np.exp(lo.y)) / np.exp(lo.y) * 100
loio = lo.groupby('h')[['ape_LGB_loio', 'ape_LGB_full', 'ape_SNaive', 'ape_ETS']].mean()
loio.to_csv(os.path.join(R, 'T_loio_coldstart.csv'))
S['LOIO'] = {int(h): {k: float(v) for k, v in r.items()} for h, r in loio.iterrows()}
w_lo = {int(h): float(stats.wilcoxon(g.ape_LGB_loio, g.ape_SNaive).pvalue) for h, g in lo.groupby('h')}
S['LOIO_wilcoxon_vs_snaive_p'] = w_lo
print('LOIO', loio.round(2).to_string())

# ======================= H4 SHAP =======================
tr = ALL[ALL.target.notna()]
mfin = fit_lgb(tr, VARIANTS['LGB_full'])
Xs = tr[VARIANTS['LGB_full']].sample(min(4000, len(tr)), random_state=87)
sv = shap.TreeExplainer(mfin).shap_values(Xs)
imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
grp = {'Momentum (own recent growth)': ['g_now', 'g_3', 'g_12'], 'Tourism (beds, arrivals)': FEAT_TOUR, 'Weather': FEAT_WX,
       'Calendar and horizon': ['h', 'tmonth'], 'Island size': ['level', 'logpop']}
gimp = {k: float(imp[v].sum()) for k, v in grp.items()}; tot_imp = sum(gimp.values())
S['SHAP'] = dict(feature_mean_abs={k: float(v) for k, v in imp.items()}, group_share={k: v / tot_imp for k, v in gimp.items()})
np.save(os.path.join(R, 'shap_values.npy'), sv); Xs.to_csv(os.path.join(R, 'shap_X.csv'), index=False)
# SHAP on oracle model (scenario explanation)
mor = fit_lgb(tr.dropna(subset=FEAT_ORACLE), VARIANTS['LGB_oracle'])
Xo = tr.dropna(subset=FEAT_ORACLE)[VARIANTS['LGB_oracle']].sample(4000, random_state=87)
svo = shap.TreeExplainer(mor).shap_values(Xo); impo = pd.Series(np.abs(svo).mean(0), index=Xo.columns).sort_values(ascending=False)
S['SHAP_oracle'] = {k: float(v) for k, v in impo.items()}
np.save(os.path.join(R, 'shap_values_oracle.npy'), svo); Xo.to_csv(os.path.join(R, 'shap_X_oracle.csv'), index=False)
print('SHAP groups', {k: round(v, 3) for k, v in S['SHAP']['group_share'].items()}); print('oracle', impo.round(4).to_dict())

# ======================= 2026 forecasts =======================
o = TMAX
f26 = rows_for([o], list(range(1, 13)), isl)
qn = {h: pred[pred.year_t.isin([2024, 2025]) & (pred.h == min(H_LIST, key=lambda x: abs(x - h)))].res.dropna().abs().quantile(0.9) for h in range(1, 13)}
f26['pred'] = f26.base + mfin.predict(f26[VARIANTS['LGB_full']]); f26['q'] = f26.h.map(qn)
F = f26.groupby('island').apply(lambda g: pd.Series(dict(kwh_2026=np.exp(g.pred).sum(), lo=np.exp(g.pred - g.q).sum(), hi=np.exp(g.pred + g.q).sum()))).reset_index()
k25 = p[p.year == 2025].groupby('island').kwh.sum(); F['kwh_2025'] = F.island.map(k25); F['growth_pct'] = (F.kwh_2026 / F.kwh_2025 - 1) * 100
F['group'] = F.island.map(p.groupby('island').group.first()); F['beds_pc_2025'] = F.island.map(bp25)
F.sort_values('growth_pct', ascending=False).to_csv(os.path.join(R, 'T_forecast_2026.csv'), index=False)
Fo = F[F.group == 'Outer_island']
S['F2026'] = dict(outer_total_GWh_2025=float(Fo.kwh_2025.sum() / 1e6), outer_total_GWh_2026=float(Fo.kwh_2026.sum() / 1e6),
                  outer_growth_pct=float((Fo.kwh_2026.sum() / Fo.kwh_2025.sum() - 1) * 100),
                  n_islands_growth_gt10=int((Fo.growth_pct > 10).sum()), top5={r.island: float(r.growth_pct) for r in Fo.nlargest(5, 'growth_pct').itertuples()},
                  spearman_beds_vs_growth2026=[float(x) for x in stats.spearmanr(Fo.beds_pc_2025, Fo.growth_pct)])

# ======================= cross-section 2022 (all islands) =======================
t = pd.read_excel(os.path.join(YB, '2026', '1.5.xlsx'), header=None); atoll, rows = None, []
for _, r_ in t.iterrows():
    name = r_[1]
    if not isinstance(name, str): continue
    mm = re.search(r'\(([A-Za-z\.]+)\)\s*$', name.strip())
    if mm and pd.isna(r_[2]): atoll = mm.group(1).lower().replace('.', ''); continue
    if pd.notna(r_[2]) and pd.notna(r_[3]):
        rows.append(dict(key=f"{atoll}.{re.sub(r'[^a-z]', '', name.lower())}", area_ha=r_[2], pop=r_[3], dist=r_[7]))
cen = pd.DataFrame(rows)
for c_ in ['area_ha', 'pop', 'dist']: cen[c_] = pd.to_numeric(cen[c_], errors='coerce')
cs = pd.read_csv(os.path.join(PR, 'paper87_cross_section_2022_raw.csv')); cs['kwh'] = cs.kwh * 1000   # 2022 data year in thousands
cs['key'] = cs.island.str.split('.').str[0].str.replace(r'[^a-z]', '', regex=True) + '.' + cs.island.str.split('.').str[1].str.replace(r'[^a-z]', '', regex=True)
bd = pd.read_csv(os.path.join(PR, 'paper87_beds_island_year.csv')); bd = bd[bd.year == 2022][['island', 'tourist_beds_local', 'gh_beds']]
bd['key'] = bd.island.str.replace(r'[^a-z\.]', '', regex=True)
import difflib
def fuzzy(keys, pool, cutoff=0.82):   # match spelling variants within the same atoll (e.g. ha.kela -> ha.kelaa)
    out, pool = {}, list(pool)
    for k in keys:
        if k in pool: out[k] = k; continue
        at, nm_ = k.split('.', 1); cand = [q.split('.', 1)[1] for q in pool if q.split('.', 1)[0] == at]
        m_ = difflib.get_close_matches(nm_, cand, n=1, cutoff=cutoff); out[k] = f'{at}.{m_[0]}' if m_ else None
    return out
cs = cs[~cs.key.isin(['k.male', 'k.hulhumale', 'k.vilimale', 'k.thilafushi', 'k.gulhifalhu'])]
fm_c = fuzzy(cs.key.unique(), cen.key.unique()); fm_b = fuzzy(cs.key.unique(), bd.key.unique())
pd.DataFrame({'key': list(fm_c), 'census_key': list(fm_c.values()), 'beds_key': [fm_b[k] for k in fm_c]}).to_csv(os.path.join(R, 'T_cross_section_name_matches.csv'), index=False)
bd = bd.rename(columns={'key': 'bkey'}); cs['bkey'] = cs.key.map(fm_b); cs['key'] = cs.key.map(fm_c)
cs = cs.merge(cen, on='key', how='left').merge(bd[['bkey', 'tourist_beds_local']], on='bkey', how='left')
cs['tourist_beds_local'] = cs.tourist_beds_local.fillna(0)
csm = cs.dropna(subset=['pop']).copy(); csm = csm[(csm['pop'] > 0) & (csm['dist'] > 0) & ~csm.key.isin(['k.male', 'k.hulhumale', 'k.villingili'])]
csm['kwh_pc'] = csm.kwh / csm['pop']; csm['beds_pc'] = csm.tourist_beds_local / csm['pop'] * 100
cm = smf.ols('np.log(kwh_pc) ~ np.log(pop) + np.log1p(beds_pc) + np.log(dist)', csm).fit(cov_type='HC3')
csm.to_csv(os.path.join(R, 'T_cross_section_2022.csv'), index=False)
S['cross_section'] = dict(n=len(csm), unmatched=int(cs['pop'].isna().sum()), median_kwh_pc=float(csm.kwh_pc.median()),
                          coefs={k: dict(coef=float(cm.params[k]), p=float(cm.pvalues[k]), ci=[float(x) for x in cm.conf_int().loc[k]]) for k in cm.params.index}, r2=float(cm.rsquared),
                          median_kwh_pc_tourist=float(csm[csm.beds_pc > 0].kwh_pc.median()), median_kwh_pc_nontourist=float(csm[csm.beds_pc == 0].kwh_pc.median()),
                          n_tourist=int((csm.beds_pc > 0).sum()),
                          mw_p=float(stats.mannwhitneyu(csm[csm.beds_pc > 0].kwh_pc, csm[csm.beds_pc == 0].kwh_pc, alternative='greater').pvalue))
print('cross-section', S['cross_section']['n'], 'unmatched', S['cross_section']['unmatched'], {k: round(v['coef'], 3) for k, v in S['cross_section']['coefs'].items()})
json.dump(S, open(os.path.join(R, 'summary.json'), 'w'), indent=2, default=J)
print('saved summary.json')


