"""Paper 87, AJSE figures after the correction of the tourist-bed counts. Reads saved results only.
Usage: python 108_figures_v6_paper87.py. Writes the eight figures of the paper to figures/v6."""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle, Patch
sys.stdout.reconfigure(encoding='utf-8')
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); P87 = os.path.join(M, 'Paper 87_Explainable island demand forecasting'); PANEL = os.path.join(M, 'data', 'processed', 'paper87_panel_v6.csv'); R = os.path.join(P87, 'results', 'v3'); N = K6 = os.path.join(P87, 'results', 'v6'); OUT = os.path.join(P87, 'figures', 'v6'); os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(R, 'summary_v3.json')))
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic'})
RED, BLU, GRY = '#b83227', '#2a6099', '#6f7c80'
W2, W1 = 6.85, 3.3      # 174 mm and 84 mm
NEW = {'Fig1': 'Fig1', 'Fig4': 'Fig2', 'Fig5': 'Fig3', 'Fig6': 'Fig4', 'Fig7': 'Fig5', 'Fig2': 'Fig6', 'Fig3': 'Fig7', 'Fig8': 'Fig8'}
def save(fig, n):
    n = NEW[n]
    fig.savefig(os.path.join(OUT, n + '.pdf'), bbox_inches='tight', pad_inches=.02); fig.savefig(os.path.join(OUT, n + '.png'), dpi=200, bbox_inches='tight', pad_inches=.02); plt.close(fig); print('saved', n)
def nm(i):
    if i == 'k.greatermale': return 'Greater Malé'
    a, b = i.split('.'); return f"{a.upper() if len(a) < 3 else a[0].upper() + a[1:]}. {'Vilimalé' if b == 'vilimale' else b.title()}"
def tag(ax, s, x=-.02, y=1.03): ax.text(x, y, s, transform=ax.transAxes, fontweight='bold', fontsize=9, ha='right', va='bottom')

# ---- Fig 1: the data and the rolling-origin test, both on the same 96 months ----
p = pd.read_csv(PANEL)
if 'k.greatermale' not in set(p.island):
    a = p[p.island.isin(['k.male', 'k.hulhumale'])]; print('Male/Hulhumale rows', len(a))
ev = pd.read_csv(os.path.join(N, 'T_forecasts_v6.csv')); isl = sorted(ev.island.unique()); assert len(isl) == 32
p['tidx'] = (p.year - 2018) * 12 + p.month - 1
merge = {i: 'k.greatermale' for i in p.island.unique() if i in ('k.male', "k.male'", 'k.hulhumale', 'k.hulhumalé')}
p['isl'] = p.island.replace(merge); q = p[p.isl.isin(isl)]
g = q.groupby(['isl', 'tidx']).agg(kwh=('kwh', lambda s: s.sum(min_count=1)), fl=('flag_kwh', 'max')).reset_index()
K = g.pivot(index='isl', columns='tidx', values='kwh').reindex(columns=range(96)); F = g.pivot(index='isl', columns='tidx', values='fl').reindex(columns=range(96)).fillna(True).astype(bool)
K = K.where(~F & (K > 0)); print('blank cells', int(K.isna().sum().sum()), 'of', K.size, '| flagged (excluding copy)', int(q.flag_kwh.sum()))
idx = K.div(K.loc[:, 12:23].mean(axis=1), axis=0) * 100
order = [i for i in idx.loc[:, 84:95].mean(axis=1).sort_values(ascending=False).index if i != 'k.greatermale'] + ['k.greatermale']; idx = idx.loc[order]
fig, (ax, b) = plt.subplots(2, 1, figsize=(W2, 7.6), height_ratios=[44, 34], layout='constrained')
cm = plt.get_cmap('RdYlBu_r').copy(); cm.set_bad('white')
im = ax.pcolormesh(np.arange(97) - .5, np.arange(33) - .5, np.ma.masked_invalid(idx.values), cmap=cm, norm=TwoSlopeNorm(100, 40, 320), edgecolors='white', linewidth=.15)
for r, c in zip(*np.where(idx.isna().values)): ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fc='white', ec='k', lw=.3, hatch='////////'))
ax.set_yticks(range(32)); ax.set_yticklabels([nm(i) for i in order], fontsize=7); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
cb = fig.colorbar(im, ax=ax, pad=.01, aspect=30, extend='max', ticks=[50, 100, 150, 200, 250, 300]); cb.set_label('Output (2019 mean = 100)', fontsize=7); cb.ax.tick_params(labelsize=7)
O = list(range(59, 95)); H = [1, 3, 6, 12]; G = np.full((36, 96), 0)
for r, t in enumerate(O):
    G[r, :t + 1] = 1
    for k, h in enumerate(H):
        if t + h <= 95: G[r, t + h] = 2 + k
hc = ['#c6dbef', '#6baed6', '#2171b5', '#08306b']
b.pcolormesh(np.arange(97) - .5, np.arange(37) - .5, G, cmap=ListedColormap(['white', '#e3e3e3'] + hc), vmin=-.5, vmax=5.5, edgecolors='white', linewidth=.15)
for k in range(4): print('h', H[k], 'forecast dates', int((G == 2 + k).sum()))
b.invert_yaxis(); b.set_yticks([0, 12, 24, 35]); b.set_yticklabels(['Dec 2022', 'Dec 2023', 'Dec 2024', 'Nov 2025'], fontsize=7); b.set_ylabel('Forecast date')
b.plot([35.5, 35.5], [-.5, 35.5], c='k', lw=.8, ls='--'); b.text(35, 17.5, 'Errors for the ranges\nare collected from\nforecasts made here on', fontsize=6.5, ha='right', va='center')
for z in (ax, b): z.set_xticks(np.arange(0, 97, 12) - .5); z.set_xticklabels([f'Jan {y}' for y in range(2018, 2027)], fontsize=7); z.set_xlim(-.5, 95.5)
b.legend(handles=[Patch(fc='#e3e3e3', ec='#999999', lw=.4, label='Months used to fit the models')] + [Patch(fc=hc[k], label=f'Target {H[k]} month{"s" if H[k] > 1 else ""} ahead') for k in range(4)], fontsize=6.5, frameon=True, framealpha=1, facecolor='white', edgecolor='k', fancybox=False, loc='lower left', bbox_to_anchor=(.01, .02)).get_frame().set_linewidth(.4)
tag(ax, 'a', x=-.01); tag(b, 'b', x=-.01); save(fig, 'Fig1')

# ---- Fig 2: growth against beds, two end years ----
g = pd.read_csv(os.path.join(K6, 'T_island_growth.csv')); go = g[g.group == 'Outer_island'].dropna(subset=['cagr_19_25']).copy()
bd = pd.read_csv(os.path.join(os.path.dirname(PANEL), 'paper87_beds_island_year_v6.csv')).pivot_table(index='island', columns='year', values='tourist_beds_local'); GB = json.load(open(os.path.join(N, 'summary_growth_subsets.json')))
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), layout='constrained', sharey=True); CUT = 88
for ax, end, s in zip(axs, (2024, 2025), 'ab'):
    go['d'] = 100 * (go.island.map(bd[end]) - go.island.map(bd[2019])) / go['pop']; far = go[go.d > CUT]; near = go[go.d <= CUT]; rho, pv, n = GB[f'growth-beds to {end}, per 100']; assert n == len(go)
    ax.scatter(near.d, near.cagr_19_25, s=6 + near['pop'] / 90, c=RED, alpha=.75, edgecolor='k', lw=.3, label='Outer islands (size: population)')
    for q_ in far.itertuples(): ax.annotate(f'{nm(q_.island)}\n(+{q_.d:.0f})', (CUT + 4, q_.cagr_19_25), xytext=(-34, 0), textcoords='offset points', fontsize=6.5, ha='right', va='center', arrowprops=dict(arrowstyle='->', lw=.8, color=RED))
    lab = near[near.island.isin(list(go.nlargest(4, 'cagr_19_25').island))]
    for q_ in lab.itertuples(): ax.annotate(nm(q_.island), (q_.d, q_.cagr_19_25), fontsize=6.5, xytext=(5, 4), textcoords='offset points')
    ax.axhline(S['H1']['gm_cagr'], c=BLU, ls='--', lw=1, label=f"Greater Malé ({S['H1']['gm_cagr']:.1f}% a year)"); ax.set_xlim(-28, CUT + 6)
    ax.set_xlabel(f'Change in tourist beds per 100 residents,\nend of 2019 to end of {end}'); ax.text(.02, .97, f'ρ = {rho:.2f}, ' + (f'p = {pv:.3f}' if pv >= .001 else 'p < 0.001'), transform=ax.transAxes, fontsize=7, va='top'); tag(ax, s)
axs[0].set_ylabel('Demand growth, 2019–2025 (% a year)'); axs[0].set_ylim(5, 26.5); h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=7, frameon=False, ncol=2, loc='outside lower center'); save(fig, 'Fig2')

# ---- Fig 3: border closure ----
cv = pd.read_csv(os.path.join(R, 'T_covid_natural_experiment.csv')); cvo = cv[cv.group == 'Outer_island'].dropna(); PB = pd.read_csv(os.path.join(R, 'T_covid_placebo.csv'))
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), layout='constrained'); ax = axs[0]
ax.scatter(cvo.beds_pc, cvo.drop_pct, c=RED, s=16, edgecolor='k', lw=.3); ax.axhline(0, c=GRY, lw=.6); med = cvo.beds_pc.median(); ax.axvline(med, c=GRY, lw=.7, ls=':'); ax.text(med + .6, 46, 'median', fontsize=6.5, color=GRY)
ax.set_xlabel('Tourist beds per 100 residents, end of 2019'); ax.set_ylabel('Demand change, Apr–Jul 2020\nagainst 2019 (%)'); tag(ax, 'a')
ax = axs[1]; ax.bar(PB.year, PB.rho, color=[RED if y == 2020 else '#c3ccd0' for y in PB.year], edgecolor='k', lw=.4, width=.65); ax.axhline(0, c='k', lw=.6)
for r in PB.itertuples(): ax.annotate(f"{r.holm:.3f}" if r.holm >= .001 else '< 0.001', (r.year, r.rho), ha='center', fontsize=6.5, xytext=(0, 3 if r.rho > 0 else -8), textcoords='offset points')
ax.set_ylim(-.62, .72); ax.set_xticks(PB.year); ax.set_ylabel('Rank correlation, beds and\ndemand change'); ax.set_xlabel('Apr–Jul of the year shown against the year before'); tag(ax, 'b'); save(fig, 'Fig3')

# ---- Fig 4: accuracy ----
acc = pd.read_csv(os.path.join(N, 'T_accuracy_v6.csv'))
show = {'SNaive': ('Seasonal naive', '#8f979c', 'o', '-'), 'ETS': ('ETS', '#7d3c98', '^', '-'), 'SARIMA': ('SARIMA', '#ca6f1e', 'v', '-'), 'Avg': ('ETS + SARIMA average', 'k', 'P', '-'), 'Ridge_base': ('Ridge, own history', '#9a7d0a', 's', '-'),
        'LGB_base_only': ('LightGBM, own history', '#3498c8', 'D', '-'), 'LGB_full': ('LightGBM, all drivers', RED, 'o', '-'), 'LGB_oracle': ('LightGBM, future drivers known*', '#1e8449', 'x', ':')}
fig, axs = plt.subplots(1, 2, figsize=(W2, 3.2), layout='constrained')
for k, (lab, c, mk, ls) in show.items():
    d = acc[acc.model == k].sort_values('h')
    for ax, met in zip(axs, ['MAPE', 'MASE']): ax.plot(range(4), d[met], marker=mk, c=c, lw=1.8 if k in ('Avg', 'LGB_full') else 1, ms=4, label=lab, ls=ls)
for ax, met, s in zip(axs, ['MAPE (%)', 'MASE'], 'ab'): ax.set_xlabel('Months ahead'); ax.set_ylabel(met); ax.set_xticks(range(4)); ax.set_xticklabels([1, 3, 6, 12]); ax.set_ylim(0); tag(ax, s)
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=7, frameon=False, ncol=4, loc='outside lower center'); save(fig, 'Fig4')

# ---- Fig 5: 3D, error difference on every grid ----
ape = lambda c: np.abs(np.exp(ev[c] - ev.y) - 1) * 100
D = ev.assign(d=ape('LGB_full') - ape('Avg')).groupby(['island', 'h']).d.mean().unstack(); D = D.loc[D.mean(axis=1).sort_values().index]
print('average better on', (D > 0).sum().to_dict()); D.round(3).to_csv(os.path.join(OUT, 'Fig3_data.csv'))
D = D.iloc[::-1]; fig, ax = plt.subplots(figsize=(W1, 6.1), layout='constrained')
im = ax.imshow(D.values, cmap='RdBu', norm=TwoSlopeNorm(0, -10, 10), aspect='auto')
for r in range(D.shape[0]):
    for c in range(4): v = D.values[r, c]; ax.text(c, r, f'{v:+.1f}'.replace('-', '−'), ha='center', va='center', fontsize=6.2, color='white' if abs(v) > 6 else 'k')
ax.set_yticks(range(32)); ax.set_yticklabels([nm(i) for i in D.index], fontsize=6.6); ax.set_xticks(range(4)); ax.set_xticklabels(['1', '3', '6', '12']); ax.set_xlabel('Months ahead'); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, location='bottom', pad=.01, aspect=30, shrink=.95); cb.set_label('LightGBM error minus error of the\nETS + SARIMA average (percentage points)', fontsize=7); cb.ax.tick_params(labelsize=6.5); save(fig, 'Fig5')

# ---- Fig 6: examples ----
ev3 = ev[ev.h == 3]; ev3 = ev3.assign(tau=ev3.t + ev3.h); top = g.set_index('island').cagr_19_25.sort_values(ascending=False).index; ex = [i for i in top if i in set(ev3.island)][:2] + ['k.greatermale']
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.5), layout='constrained')
for ax, i, s in zip(axs, ex, 'abc'):
    d = ev3[ev3.island == i].sort_values('tau')
    ax.plot(d.tau, np.exp(d.y) / 1e3, c='k', lw=1.3, label='Actual'); ax.plot(d.tau, np.exp(d.Avg) / 1e3, c='#7d3c98', lw=1.1, label='ETS + SARIMA average'); ax.plot(d.tau, np.exp(d.LGB_full) / 1e3, c=RED, lw=1.1, ls='--', label='LightGBM, all drivers')
    ax.text(.04, .97, nm(i), transform=ax.transAxes, fontsize=8, va='top'); ax.set_xticks([60, 72, 84]); ax.set_xticklabels(['Jan 2023', 'Jan 2024', 'Jan 2025'], fontsize=7); lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + .08 * (hi - lo)); tag(ax, s)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
axs[0].set_ylabel('Demand (MWh a month)'); h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=7, frameon=False, ncol=3, loc='outside lower center'); save(fig, 'Fig6')

# ---- Fig 7: SHAP ----
import shap
LAB = {'g_now': 'Own growth, latest month', 'g_3': 'Own growth, last 3 months', 'g_12': 'Own growth, last 12 months', 'level': 'Demand level', 'logpop': 'Population (log)', 'beds_pc': 'Tourist beds per 100 residents', 'd_beds': 'Change in beds',
       'arr_g_now': 'Arrivals growth, latest month', 'arr_g_12': 'Arrivals growth, last 12 months', 't_anom_now': 'Temperature anomaly', 'h': 'Months ahead', 'tmonth': 'Target month'}
GR = {'own': ['g_now', 'g_3', 'g_12'], 'size': ['level', 'logpop'], 'tourism': ['beds_pc', 'd_beds', 'arr_g_now', 'arr_g_12'], 'weather': ['t_anom_now'], 'calendar': ['h', 'tmonth']}
sv = np.load(os.path.join(K6, 'shap_values.npy')); X = pd.read_csv(os.path.join(K6, 'shap_X.csv')); a = pd.Series(np.abs(sv).mean(axis=0), index=X.columns); a = a / a.sum() * 100; print('rows', len(X), 'SHAP shares', {k: round(a[v].sum(), 1) for k, v in GR.items()}); a.rename('share_pct').to_csv(os.path.join(N, 'T_shap_shares.csv'))
X = X.rename(columns=LAB); np.random.seed(0); fig = plt.figure(figsize=(5.2, 3.6)); shap.summary_plot(sv, X, show=False, max_display=12, plot_size=None, cmap=plt.get_cmap('viridis')); fig = plt.gcf(); ax = fig.axes[0]
for c in ax.collections: c.set_rasterized(True)
ax.tick_params(labelsize=8); ax.set_xlabel('SHAP value (effect on predicted log growth over a year earlier)', fontsize=8); fig.axes[-1].tick_params(labelsize=7.5); fig.axes[-1].set_ylabel('Input value', fontsize=8, labelpad=0); save(fig, 'Fig7')

# ---- Fig 8: outlook ----
F = pd.read_csv(os.path.join(R, 'T_forecast_2026.csv')); F = F[F.group == 'Outer_island'].sort_values('growth_pct'); y = np.arange(len(F))
fig, ax = plt.subplots(figsize=(W1, 4.5), layout='constrained'); ax.hlines(y, F.lo, F.hi, color='#dfa39c', lw=2); W = F.island.isin(['v.rakeedhoo', 'adh.mandhoo', 'v.thinadhoo']).values; ax.plot(F.growth_pct[~W], y[~W], 'o', c=RED, ms=3.2); ax.plot(F.growth_pct[W], y[W], 'o', mfc='white', mec=RED, ms=3.8, mew=.9)
ax.set_yticks(y); ax.set_yticklabels([nm(i) for i in F.island], fontsize=7.2); ax.set_ylim(-.8, len(F) - .2); ax.axvline(0, c=GRY, lw=.6); ax.axvline(S['F2026']['growth'], c='k', ls='--', lw=.8)
ax.set_xlabel('Forecast demand growth, 2026 against 2025 (%)', fontsize=7.5); save(fig, 'Fig8')
