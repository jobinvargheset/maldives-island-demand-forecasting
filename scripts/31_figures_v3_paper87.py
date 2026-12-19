"""Paper 87 v3 figures (600 dpi PNG + PDF) -> figures/v3"""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, shap
sys.stdout.reconfigure(encoding='utf-8')
here = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(here, '..', 'Paper 87_Explainable island demand forecasting')
R = os.path.join(OUT, 'results', 'v3'); R1 = os.path.join(OUT, 'results'); FG = os.path.join(OUT, 'figures', 'v3'); os.makedirs(FG, exist_ok=True)
S = json.load(open(os.path.join(R, 'summary_v3.json')))
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
RED, BLU, GRY = '#c0392b', '#2c6fbb', '#7f8c8d'
def save(fig, n): fig.savefig(os.path.join(FG, n + '.png'), dpi=600, bbox_inches='tight'); fig.savefig(os.path.join(FG, n + '.pdf'), bbox_inches='tight'); plt.close(fig)
def nm(i):
    if i == 'k.greatermale': return 'Greater Malé'
    a, b = i.split('.'); return f"{a.upper() if len(a) < 3 else a[0].upper() + a[1:]}. {b.title()}"

g = pd.read_csv(os.path.join(R1, 'T_island_growth.csv')); go = g[g.group == 'Outer_island'].dropna(subset=['cagr_19_25'])
fig, ax = plt.subplots(figsize=(5.6, 3.8), layout='constrained')
ax.scatter(go.d_beds_pc, go.cagr_19_25, s=18 + go['pop'] / 60, c=RED, alpha=.75, edgecolor='k', lw=.3, label='Outer islands (size = population)')
for r in go.nlargest(4, 'cagr_19_25').itertuples(): ax.annotate(nm(r.island), (r.d_beds_pc, r.cagr_19_25), fontsize=7, xytext=(5, 3), textcoords='offset points')
ax.axhline(S['H1']['gm_cagr'], c=BLU, ls='--', lw=1, label=f"Greater Malé grid ({S['H1']['gm_cagr']:.1f}% a year)")
ax.set_xlabel('Change in tourist beds per 100 residents'); ax.set_ylabel('Demand growth, 2019–2025 (% a year)'); ax.legend(fontsize=7, frameon=False); save(fig, 'Fig1_growth_vs_beds')

cv = pd.read_csv(os.path.join(R, 'T_covid_natural_experiment.csv')); cvo = cv[cv.group == 'Outer_island'].dropna(); P = pd.read_csv(os.path.join(R, 'T_covid_placebo.csv'))
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), layout='constrained'); ax = axs[0]
ax.scatter(cvo.beds_pc, cvo.drop_pct, c=RED, s=20, edgecolor='k', lw=.3); ax.axhline(0, c=GRY, lw=.6)
ax.set_xlabel('Tourist beds per 100 residents (end 2019)'); ax.set_ylabel('Demand change, Apr–Jul 2020 vs 2019 (%)'); ax.set_title('(a) Border closure, 2020', fontsize=9, loc='left')
ax = axs[1]; ax.bar(P.year, P.rho, color=[RED if y == 2020 else '#b9c3c9' for y in P.year], width=.65); ax.axhline(0, c='k', lw=.6)
for r in P.itertuples(): ax.annotate(f"p = {r.p:.3f}" if r.p >= .001 else 'p < 0.001', (r.year, r.rho), ha='center', fontsize=5.6, xytext=(0, 3 if r.rho > 0 else -9), textcoords='offset points')
ax.set_ylim(-.62, .72); ax.set_xticks(P.year); ax.set_ylabel('Rank correlation: beds and demand change'); ax.set_xlabel('Apr–Jul of year shown vs year before'); ax.set_title('(b) Same comparison in every year', fontsize=9, loc='left'); save(fig, 'Fig2_covid')

acc = pd.read_csv(os.path.join(R, 'T_accuracy.csv'))
show = {'SNaive': ('Seasonal naive', '#a6acaf', 'o', '-'), 'ETS': ('ETS', '#8e44ad', '^', '-'), 'SARIMA': ('SARIMA', '#d35400', 'v', '-'), 'Avg': ('ETS + SARIMA average', 'k', 'P', '-'), 'Ridge_base': ('Ridge, own history', '#b7950b', 's', '-'),
        'LGB_base_only': ('LightGBM, own history', '#5dade2', 'D', '-'), 'LGB_full': ('LightGBM, all drivers', RED, 'o', '-'), 'LGB_oracle': ('LightGBM, future drivers known*', '#1e8449', 'x', ':')}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.9), layout='constrained')
for k, (lab, c, mk, ls) in show.items():
    d = acc[acc.model == k].sort_values('h')
    for ax, met in zip(axs, ['MAPE', 'MASE']): ax.plot(range(4), d[met], marker=mk, c=c, lw=1.9 if k in ('Avg', 'LGB_full') else 1, ms=4, label=lab, ls=ls)
for ax, met in zip(axs, ['MAPE (%)', 'MASE']): ax.set_xlabel('Months ahead'); ax.set_ylabel(met); ax.set_xticks(range(4)); ax.set_xticklabels([1, 3, 6, 12]); ax.set_ylim(0)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=7, frameon=False, ncol=4, loc='outside lower center'); save(fig, 'Fig3_accuracy')

ev = pd.read_csv(os.path.join(R, 'T_forecasts_test.csv')); ev3 = ev[ev.h == 3]; top = g.set_index('island').cagr_19_25.sort_values(ascending=False).index
ex = [i for i in top if i in set(ev3.island)][:2] + ['k.greatermale']
fig, axs = plt.subplots(1, 3, figsize=(8.2, 3), layout='constrained')
for ax, i in zip(axs, ex):
    d = ev3[ev3.island == i].sort_values('tau')
    ax.plot(d.tau, np.exp(d.y) / 1e3, c='k', lw=1.3, label='Actual'); ax.plot(d.tau, np.exp(d.Avg) / 1e3, c='#8e44ad', lw=1.1, label='ETS + SARIMA average'); ax.plot(d.tau, np.exp(d.LGB_full) / 1e3, c=RED, lw=1.1, ls='--', label='LightGBM, all drivers')
    ax.set_title(nm(i), fontsize=9); tk = [60, 72, 84]; ax.set_xticks(tk); ax.set_xticklabels(['Jan 2023', 'Jan 2024', 'Jan 2025'], fontsize=7); ax.set_ylabel('MWh a month')
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=7, frameon=False, ncol=3, loc='outside lower center'); save(fig, 'Fig4_examples')

LAB = {'g_now': 'Own growth, latest month', 'g_3': 'Own growth, last 3 months', 'g_12': 'Own growth, last 12 months', 'level': 'Demand level', 'logpop': 'Population (log)', 'beds_pc': 'Tourist beds per 100 residents', 'd_beds': 'Change in beds',
       'arr_g_now': 'Arrivals growth, latest month', 'arr_g_12': 'Arrivals growth, last 12 months', 't_anom_now': 'Temperature anomaly', 'h': 'Months ahead', 'tmonth': 'Target month'}
sv = np.load(os.path.join(R, 'shap_values.npy')); X = pd.read_csv(os.path.join(R, 'shap_X.csv')).rename(columns=LAB)
plt.figure(figsize=(6.4, 4.2)); shap.summary_plot(sv, X, show=False, max_display=12, plot_size=None); plt.xlabel('SHAP value (effect on predicted log growth over a year earlier)', fontsize=9); save(plt.gcf(), 'Fig5_shap')

F = pd.read_csv(os.path.join(R, 'T_forecast_2026.csv')); F = F[F.group == 'Outer_island'].sort_values('growth_pct'); y = np.arange(len(F))
fig, ax = plt.subplots(figsize=(5.4, 6.2), layout='constrained'); ax.hlines(y, F.lo, F.hi, color='#e6b0aa', lw=2.2); ax.plot(F.growth_pct, y, 'o', c=RED, ms=4)
ax.set_yticks(y); ax.set_yticklabels([nm(i) for i in F.island], fontsize=7); ax.axvline(0, c=GRY, lw=.6); ax.axvline(S['F2026']['growth'], c='k', ls='--', lw=.8)
ax.set_xlabel('Forecast demand growth, 2026 vs 2025 (%)'); save(fig, 'Fig6_outlook_2026'); print('saved')

