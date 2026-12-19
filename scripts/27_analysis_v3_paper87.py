"""Paper 87 v3 analysis = script 16 on the corrected panel (Adh. Omadhoo 2022, a copy of 2021, set to missing; see script 25).
Usage: python 27_analysis_v3_paper87.py [v3|alt]; alt = Omadhoo 2021 removed instead (sensitivity).
Outputs -> results/v3 or results/alt (v1 and v2 untouched). The cross-section is redone in script 28.
Original notes: Paper 87 v2 analysis (answers Step2_Referee_Review.md).
Changes from v1: (1) every model re-estimated at every monthly origin; (2) flagged months filled from the past only and
temperature anomalies from past climatology only; (3) wider LightGBM search per feature set, 5-seed average, plus ridge;
(4) conformal ranges for ETS+SARIMA using only errors already observed at each origin; (5) primary tests fixed and Holm-corrected;
(6) cold start against per-island models given the same short history, all refitted monthly; (7) COVID placebo years;
(8) temperature with two-way clustering, year effects, lead placebo; (9) Hulhumeedhoo population corrected; (10) 2026 range from
past errors in the yearly total."""
import os, sys, json
TAG = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('v3', 'alt') else 'v3'
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, '12_analysis_paper87.py'), encoding='utf-8-sig').read()
src = src[:src.index('grid = []')].replace("R = os.path.join(OUT, 'results')", f"R = os.path.join(OUT, 'results', '{TAG}')")
assert f"'{TAG}'" in src
for a0, b0 in [('paper87_panel.csv', f'paper87_panel_{TAG}.csv'), (".groupby('island').kwh.sum()\ncv =", ".groupby('island').kwh.sum(min_count=4)\ncv =")]: assert src.count(a0) == 1, a0; src = src.replace(a0, b0)
CAUSAL = '''
def _causal(s):
    v = s.values.copy()
    for t in np.where(np.isnan(v))[0]:
        if t >= 13:
            g_ = [v[t - k] - v[t - k - 12] for k in (1, 2, 3) if t - k - 12 >= 0 and not np.isnan(v[t - k] - v[t - k - 12])]
            v[t] = v[t - 12] + (np.mean(g_) if g_ else 0)
    return pd.Series(v, index=s.index).interpolate(limit_direction='both')      # only months before 2019-02 can still use later data
p['ly_f'] = p.groupby('island').ly.transform(_causal)
'''
a_ = "p['beds_pc'] = p.tourist_beds_local"
assert src.count(a_) == 1; src = src.replace(a_, CAUSAL + a_)
b_ = "TA = T - T.groupby(A.month).transform('mean')"
assert src.count(b_) == 1; src = src.replace(b_, "TA = T - T.groupby(A.month).transform(lambda s: s.expanding().mean())")

if __name__ == '__main__':
    exec(compile(src, '12_part', 'exec'))
    from joblib import Parallel, delayed
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    NJ = 10
    PARAMS['num_threads'] = 1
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

    # ---------- ETS and SARIMA at every origin from Dec 2020 (for calibration) plus 25-month versions ----------
    def two(y, H=12):
        import warnings; warnings.filterwarnings('ignore')
        try: e = np.asarray(ExponentialSmoothing(y, trend='add', damped_trend=True, seasonal='add', seasonal_periods=12).fit().forecast(H))
        except Exception: e = np.full(H, np.nan)
        try: s = np.asarray(SARIMAX(y, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend='c').fit(disp=False, maxiter=200).forecast(H))
        except Exception: s = np.full(H, np.nan)
        return e, s
    O_ALL = list(range(35, TMAX + 1))
    def sj(i, t, short): y = W[i].values[(t - 24 if short else 0):t + 1]; e, s = two(y); return (i, t, short, e, s)
    raw = Parallel(NJ)(delayed(sj)(i, t, False) for t in O_ALL for i in isl) + Parallel(NJ)(delayed(sj)(i, t, True) for t in TEST_O for i in outer)
    FC = {(i, t): (e, s) for i, t, sh, e, s in raw if not sh}; FS = {(i, t): (e, s) for i, t, sh, e, s in raw if sh}
    S['stat_failures'] = int(sum(np.isnan(e).any() or np.isnan(s).any() for e, s in FC.values()))
    ev['ETS'] = [FC[(r.island, r.t)][0][r.h - 1] for r in ev.itertuples()]; ev['SARIMA'] = [FC[(r.island, r.t)][1][r.h - 1] for r in ev.itertuples()]
    ev['Avg'] = (ev.ETS + ev.SARIMA) / 2; ev['Avg_LGB'] = (ev.ETS + ev.SARIMA + ev.LGB_full) / 3; ev['Avg_LGBoracle'] = (ev.ETS + ev.SARIMA + ev.LGB_oracle) / 3
    scale = {i: np.nanmean(np.abs(np.exp(W[i][12:60].values) - np.exp(W[i][0:48].values))) for i in isl}
    M = ['SNaive', 'SNaive_drift', 'ETS', 'SARIMA', 'Avg', 'LGB_base_only', 'LGB_no_tourism', 'LGB_no_weather', 'LGB_full', 'Ridge_base', 'Ridge_full', 'Avg_LGB', 'LGB_oracle', 'Avg_LGBoracle']
    def ape(c, d): return np.abs(np.exp(d[c]) - np.exp(d.y)) / np.exp(d.y) * 100
    def ase(c, d): return np.abs(np.exp(d[c]) - np.exp(d.y)) / d.island.map(scale)
    acc = pd.DataFrame([dict(h=h, model=m, MAPE=ape(m, g).mean(), MdAPE=ape(m, g).median(), MASE=ase(m, g).mean(), bias_pct=float((np.exp(g[m] - g.y) - 1).mean() * 100), n=len(g)) for h, g in ev.groupby('h') for m in M])
    acc.to_csv(os.path.join(R, 'T_accuracy.csv'), index=False); ev.to_csv(os.path.join(R, 'T_forecasts_test.csv'), index=False)
    print(acc.pivot(index='model', columns='h', values='MAPE').reindex(M).round(2).to_string())
    S['n_eval'] = int(len(ev)); S['n_by_h'] = {int(h): int(len(g)) for h, g in ev.groupby('h')}
    sm_ = [{int(h): float(ape(f'seed_{s}', g).mean()) for h, g in ev.groupby('h')} for s in SEEDS]; S['seed_range'] = {h: [min(x[h] for x in sm_), max(x[h] for x in sm_)] for h in H_LIST}
    S['under_share'] = {int(h): float((g.Avg < g.y).mean()) for h, g in ev.groupby('h')}

    # ---------- tests ----------
    def dm_hln(d, h):
        d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d); m = d.mean(); g = [np.mean((d[k:] - m) * (d[:n - k] - m)) for k in range(h)]
        v = (g[0] + 2 * sum(g[1:])) / n; fb = v <= 0
        if fb: v = (g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))) / n     # Bartlett weights if the rectangular variance is not positive
        st = m / np.sqrt(v) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n); return float(st), float(2 * stats.t.sf(abs(st), n - 1)), bool(fb), n
    def dm(a, b, d, fam):    # mean loss(a) - loss(b): positive = b more accurate
        out = []
        for h, g in d.groupby('h'):
            s = (ase(a, g) - ase(b, g)).groupby(g.t).mean().sort_index(); st, pv, fb, n = dm_hln(s, int(h)); out.append(dict(family=fam, a=a, b=b, h=int(h), diff=float(s.mean()), stat=st, p=pv, fallback=fb, n=n))
        return out
    def holm(ps): ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); q = np.empty(m); q[o] = np.minimum(1, np.maximum.accumulate(ps[o] * (m - np.arange(m)))); return q
    T1 = pd.DataFrame(dm('LGB_full', 'ETS', ev, 'primary') + dm('LGB_full', 'SARIMA', ev, 'primary')); T1['holm'] = holm(T1.p)
    sec = []
    for a, b in [('LGB_full', 'Avg'), ('Ridge_full', 'Avg'), ('Ridge_base', 'Avg'), ('LGB_full', 'LGB_no_tourism'), ('LGB_full', 'LGB_no_weather'), ('LGB_full', 'LGB_base_only'), ('LGB_full', 'LGB_oracle'), ('LGB_oracle', 'ETS'), ('LGB_oracle', 'Avg'),
                 ('ETS', 'Avg'), ('SARIMA', 'Avg'), ('Avg', 'Avg_LGB'), ('Avg', 'Avg_LGBoracle'), ('SNaive', 'Avg'), ('SNaive', 'LGB_full')]: sec += dm(a, b, ev, 'exploratory')
    T2 = pd.DataFrame(sec); T2['holm'] = np.nan; DMT = pd.concat([T1, T2]); DMT.to_csv(os.path.join(R, 'T_dm.csv'), index=False); print(DMT.round(4).to_string())
    isn = ev.assign(a=ape('LGB_full', ev), b=ape('Avg', ev)).groupby(['h', 'island'])[['a', 'b']].mean(); S['islands_avg_better'] = {int(h): int((g.a > g.b).sum()) for h, g in isn.groupby('h')}
    S['acc_by_year'] = {str((m, int(y_), int(h))): float(ape(m, g).mean()) for m in ['Avg', 'LGB_full'] for (y_, h), g in ev.assign(tyr=ev.tau // 12 + 2018).groupby(['tyr', 'h'])}
    sol = ['adh.kunburudhoo']
    sp = os.path.join(base, 'Paper 86_Small-island diesel penalty', 'results', 'T_solar_signature_v2.csv')
    if os.path.exists(sp): z = pd.read_csv(sp); sol = sorted(z[z.solar_suspect & (z.group == 'Outer_island')].island)
    S['solar_suspects'] = sol; S['acc_excl_solar'] = {m: {int(h): float(ape(m, g).mean()) for h, g in ev[~ev.island.isin(sol)].groupby('h')} for m in ['ETS', 'Avg', 'LGB_full']}
    print({k: S[k] for k in ['seed_range', 'under_share', 'islands_avg_better', 'solar_suspects', 'acc_excl_solar', 'stat_failures']})

    # ---------- conformal ranges for the recommended average, past errors only ----------
    E = pd.DataFrame([dict(island=i, t=t, h=h, tau=t + h, f=(e[h - 1] + s[h - 1]) / 2, y=Y[i][t + h]) for (i, t), (e, s) in FC.items() for h in range(1, 13) if t + h <= TMAX]); E['res'] = E.y - E.f
    E = E.dropna(subset=['res'])
    def cq(x, al=.9): x = np.sort(np.abs(x)); return float(np.quantile(x, min(1, al * (1 + 1 / len(x)))))
    rows = []
    for t in TEST_O:
        for h in H_LIST:
            for win_, w0 in (('all_past', 0), ('last_24_origins', t - h - 23)):
                c = E[(E.h == h) & (E.tau <= t) & (E.t >= w0)].res; te = E[(E.h == h) & (E.t == t)]
                if len(te) == 0: continue
                qh = cq(c); rows += [dict(rule=win_, t=t, h=h, island=r.island, q=qh, inside=abs(r.res) <= qh, above=r.res > qh, ncal=len(c)) for r in te.itertuples()]
    cf = pd.DataFrame(rows); cf['yr'] = cf.t.map(lambda t: (t + 1) // 12 + 2018); cf['hi'] = (np.exp(cf.q) - 1) * 100; cf['lo'] = (1 - np.exp(-cf.q)) * 100
    cf.to_csv(os.path.join(R, 'T_conformal_rows.csv'), index=False)
    g = cf.groupby(['rule', 'h']).agg(cov=('inside', 'mean'), above=('above', 'mean'), hi=('hi', 'mean'), lo=('lo', 'mean'), ncal_min=('ncal', 'min'), n=('q', 'size')).reset_index(); g.to_csv(os.path.join(R, 'T_conformal.csv'), index=False)
    gy = cf[cf.rule == 'all_past'].groupby(['h', 'yr']).inside.mean().unstack(); gy.to_csv(os.path.join(R, 'T_conformal_by_year.csv')); ic = cf[cf.rule == 'all_past'].groupby(['h', 'island']).inside.mean().unstack(0)
    S['conformal_island_min'] = {int(h): [ic[h].idxmin(), float(ic[h].min())] for h in H_LIST}; print(g.round(3).to_string()); print(gy.round(3).to_string()); print(S['conformal_island_min'])

    # ---------- cold start, all monthly ----------
    def cj(i, t):
        f = VARIANTS['LGB_full']; tr = ALL[(ALL.tau <= t) & ALL.target.notna() & (ALL.island != i)]; te = ALL[(ALL.t == t) & (ALL.island == i) & ALL.y.notna()]
        return te[key].assign(Cold_LGB=te.base + lgbm(tr, f, 'LGB_full', 87).predict(te[f])) if len(te) else te[key]
    cd = pd.concat(Parallel(NJ)(delayed(cj)(i, t) for t in TEST_O for i in outer)); cd = ev[ev.island.isin(outer)].merge(cd, on=key)
    cd['ETS25'] = [FS[(r.island, r.t)][0][r.h - 1] for r in cd.itertuples()]; cd['SAR25'] = [FS[(r.island, r.t)][1][r.h - 1] for r in cd.itertuples()]; cd['Avg25'] = (cd.ETS25 + cd.SAR25) / 2
    cs_ = pd.DataFrame([dict(h=int(h), model=m, MAPE=ape(m, g).mean(), MdAPE=ape(m, g).median()) for h, g in cd.groupby('h') for m in ['Cold_LGB', 'ETS25', 'SAR25', 'Avg25', 'SNaive', 'SNaive_drift', 'Avg']]); cs_.to_csv(os.path.join(R, 'T_coldstart.csv'), index=False)
    ct = pd.DataFrame(dm('Cold_LGB', 'Avg25', cd, 'cold') + dm('Cold_LGB', 'ETS25', cd, 'cold')); ct.to_csv(os.path.join(R, 'T_coldstart_dm.csv'), index=False); print(cs_.pivot(index='model', columns='h', values='MAPE').round(2).to_string()); print(ct.round(4).to_string())

    # ---------- 2026 outlook; yearly-total errors at every past origin ----------
    tot_rows, isl_rows = [], []
    for t in range(35, TMAX - 11):
        fo = {i: float(np.exp((FC[(i, t)][0] + FC[(i, t)][1]) / 2).sum()) for i in outer}; ac = {i: float(np.exp(W[i].values[t + 1:t + 13]).sum()) for i in outer}; pr = {i: float(np.exp(W[i].values[t - 11:t + 1]).sum()) for i in outer}
        tot_rows.append(dict(t=t, err_pct=(sum(ac.values()) / sum(fo.values()) - 1) * 100, growth=(sum(ac.values()) / sum(pr.values()) - 1) * 100, fgrowth=(sum(fo.values()) / sum(pr.values()) - 1) * 100))
        isl_rows += [dict(t=t, island=i, res=np.log(ac[i] / fo[i])) for i in outer]
    tr_ = pd.DataFrame(tot_rows); tr_['year_ahead'] = np.where((tr_.t + 1) % 12 == 0, (tr_.t + 1) // 12 + 2018, 0); tr_.to_csv(os.path.join(R, 'T_total_backtest.csv'), index=False)
    ir = pd.DataFrame(isl_rows); F = []
    qi = cq(ir[ir.t >= 59].res)
    for i in isl:
        f = np.exp((FC[(i, TMAX)][0] + FC[(i, TMAX)][1]) / 2).sum(); k25 = np.exp(W[i].values[TMAX - 11:TMAX + 1]).sum(); F.append(dict(island=i, kwh_2025=k25, kwh_2026=f, growth_pct=(f / k25 - 1) * 100, lo=(f * np.exp(-qi) / k25 - 1) * 100, hi=(f * np.exp(qi) / k25 - 1) * 100))
    F = pd.DataFrame(F); F['group'] = F.island.map(p.groupby('island').group.first()); F['beds_pc'] = F.island.map(bp25); F.to_csv(os.path.join(R, 'T_forecast_2026.csv'), index=False); Fo = F[F.group == 'Outer_island']; r5 = tr_[tr_.t >= 59]
    S['F2026'] = dict(total25=r_(Fo.kwh_2025.sum() / 1e6, 2), total26=r_(Fo.kwh_2026.sum() / 1e6, 2), growth=r_((Fo.kwh_2026.sum() / Fo.kwh_2025.sum() - 1) * 100, 2), n_gt10=int((Fo.growth_pct > 10).sum()), n_lo_gt0=int((Fo.lo > 0).sum()), q_island=qi, top5={r.island: r_(r.growth_pct, 1) for r in Fo.nlargest(5, 'growth_pct').itertuples()},
                      total_err_min=float(r5.err_pct.min()), total_err_max=float(r5.err_pct.max()), total_err_mean=float(r5.err_pct.mean()), n_origins=len(r5), calendar={int(r.year_ahead): [r_(r.err_pct, 2), r_(r.growth, 2), r_(r.fgrowth, 2)] for r in tr_[tr_.year_ahead > 0].itertuples()}, rho_beds=[float(x) for x in stats.spearmanr(Fo.beds_pc, Fo.growth_pct)])
    print(S['F2026'])

    # ---------- COVID placebo ----------
    b = cvo.beds_pc; P_ = []; med = b.median()
    for y1 in range(2019, 2026):
        k = ((win(y1) / win(y1 - 1) - 1) * 100).reindex(b.index).dropna(); bb = b[k.index]; s_ = stats.spearmanr(bb, k); P_.append(dict(year=y1, n=len(k), rho=float(s_.correlation), p=float(s_.pvalue), hi=float(k[bb >= med].median()), lo=float(k[bb < med].median()), mw_two=float(stats.mannwhitneyu(k[bb >= med], k[bb < med]).pvalue)))
    P_ = pd.DataFrame(P_); P_['holm'] = holm(P_.p); P_.to_csv(os.path.join(R, 'T_covid_placebo.csv'), index=False); print(P_.round(4).to_string())
    dd = (np.log(win(2020)) - 2 * np.log(win(2019)) + np.log(win(2018))).reindex(b.index) * 100; s_ = stats.spearmanr(b, dd); S['covid_did_trend'] = dict(rho=float(s_.correlation), p=float(s_.pvalue))
    jf = p[p.month.isin([1, 2])].groupby(['island', 'year']).kwh.sum().unstack(); k = (jf[2020] / jf[2019] - 1).reindex(b.index); s_ = stats.spearmanr(b, k); S['covid_janfeb'] = dict(rho=float(s_.correlation), p=float(s_.pvalue))

    # ---------- temperature ----------
    q['di'] = (q.date.dt.year - 2018) * 12 + q.date.dt.month; f = 'ly ~ t2m + la_anom + la_anom:beds_pc + lbx + covid + C(month) + C(island) + C(island):tt'; grp = np.column_stack([pd.factorize(q.island)[0], q.di])
    def g1(m): return {k: dict(b=float(m.params[k]), se=float(m.bse[k]), lo=float(m.conf_int().loc[k][0]), hi=float(m.conf_int().loc[k][1]), p=float(m.pvalues[k])) for k in ['t2m', 'la_anom', 'la_anom:beds_pc', 'covid']}
    S['temp_twoway'] = g1(smf.ols(f, q).fit(cov_type='cluster', cov_kwds={'groups': grp})); S['temp_yearFE'] = g1(smf.ols(f + ' + C(year)', q).fit(cov_type='cluster', cov_kwds={'groups': grp}))
    q['lead'] = p.groupby('island').t2m.shift(-1).reindex(q.index); ql = q.dropna(subset=['lead']); m = smf.ols(f + ' + C(year) + lead', ql).fit(cov_type='cluster', cov_kwds={'groups': np.column_stack([pd.factorize(ql.island)[0], ql.di])}); S['temp_lead'] = [float(m.params['lead']), float(m.pvalues['lead'])]
    print(S['temp_twoway']['t2m'], S['temp_yearFE']['t2m'], S['temp_lead'])

    # ---------- cross-section with corrected Hulhumeedhoo population ----------
    cs = pd.read_csv(os.path.join(OUT, 'results', 'T_cross_section_2022.csv')); w = cs.island.str.contains('hulhumeedhoo'); assert w.sum() == 1
    cs.loc[w, 'pop'] = 1182 + 1892; bd = pd.read_csv(os.path.join(PR, 'paper87_beds_island_year.csv')); z = bd[(bd.year == 2022) & bd.island.isin(['s.hulhudhoo', 's.meedhoo', 's.meedho', 's.hulhumeedhoo'])]; print(z[['island', 'tourist_beds_local']].values.tolist())
    cs.loc[w, 'tourist_beds_local'] = z.tourist_beds_local.sum(); cs['kwh_pc'] = cs.kwh / cs['pop']; cs['beds_pc'] = cs.tourist_beds_local / cs['pop'] * 100; cs['atoll'] = cs.key.str.split('.').str[0]
    ff = 'np.log(kwh_pc) ~ np.log(pop) + np.log1p(beds_pc) + np.log(dist)'; m1 = smf.ols(ff, cs).fit(cov_type='HC3'); m2 = smf.ols(ff + ' + C(atoll)', cs).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(cs.atoll)[0]}); k = 'np.log1p(beds_pc)'
    S['cs'] = dict(n=len(cs), b=float(m1.params[k]), ci=[float(x) for x in m1.conf_int().loc[k]], p=float(m1.pvalues[k]), b_fe=float(m2.params[k]), p_fe=float(m2.pvalues[k]), med_t=float(cs[cs.beds_pc > 0].kwh_pc.median()), med_n=float(cs[cs.beds_pc == 0].kwh_pc.median()), n_t=int((cs.beds_pc > 0).sum()), hulhumeedhoo=float(cs[w].kwh_pc.iloc[0])); cs.to_csv(os.path.join(R, 'T_cross_section_2022.csv'), index=False); print(S['cs'])

    # ---------- SHAP (description only) ----------
    tr = ALL[ALL.target.notna()]; f = VARIANTS['LGB_full']; mf = lgbm(tr, f, 'LGB_full', 87); Xs = tr[f].sample(min(4000, len(tr)), random_state=87); sv = shap.TreeExplainer(mf).shap_values(Xs); imp = pd.Series(np.abs(sv).mean(0), index=f)
    G_ = {'own': ['g_now', 'g_3', 'g_12'], 'tourism': FEAT_TOUR, 'weather': FEAT_WX, 'calendar': ['h', 'tmonth'], 'size': ['level', 'logpop']}; S['shap_share'] = {k: float(imp[v].sum() / imp.sum()) for k, v in G_.items()}; np.save(os.path.join(R, 'shap_values.npy'), sv); Xs.to_csv(os.path.join(R, 'shap_X.csv'), index=False)
    S['flag_after_2022'] = int((p.flag_kwh & (p.year >= 2023)).sum()); S['missing_growth'] = sorted(set(outer) - set(go.island)); S['gm_18_25'] = float(grw[grw.island == 'k.greatermale'].cagr_18_25.iloc[0]); S['outer_18_25'] = float(go.cagr_18_25.median())
    json.dump(S, open(os.path.join(R, 'summary_v3.json'), 'w'), indent=1, default=J); print('DONE')
