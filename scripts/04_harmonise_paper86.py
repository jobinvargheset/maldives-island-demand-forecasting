"""Paper 86 analysis dataset: harmonised units, island covariates, lube oil, quality flags."""
import sys, re, glob, os, importlib.util, pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
here = os.path.dirname(os.path.abspath(__file__)); base = os.path.join(here, '..')
raw = os.path.join(base, 'data', 'raw', 'statistical_yearbook')
spec = importlib.util.spec_from_file_location('eb', os.path.join(here, '02_build_energy_panel.py'))
src = open(os.path.join(here, '02_build_energy_panel.py'), encoding='utf-8').read().split('out = {}')[0]
ns = {'__file__': os.path.join(here, '02_build_energy_panel.py')}; exec(src, ns); parse = ns['parse']

p = pd.read_csv(os.path.join(base, 'data', 'processed', 'energy_panel_island_month.csv'))
# lube oil (Table 12.4), same layout
lube = []
for f in sorted(glob.glob(os.path.join(raw, '*', '12.4*.xls*'))):
    if re.match(r'12\.4\d', os.path.basename(f)): continue
    t, d = parse(f)
    if 'LUBRICATION' in t.upper(): lube.append(d.rename(columns={'value': 'lube_l'}))
lube = pd.concat(lube).drop_duplicates(['island', 'year', 'month'])
p = p.dropna(subset=['litres']).merge(lube[['island', 'year', 'month', 'lube_l']], on=['island', 'year', 'month'], how='left')

# 1) unit harmonisation: data years 2018-2023 are in thousands (kWh, litres) -> x1000
scale = {y: (1000 if y <= 2023 else 1) for y in p.year.unique()}
med = p.groupby('year').kwh.median()
for c in ['kwh', 'litres']: p[c] = p[c] * p.year.map(scale)
# lube: detect scale by ratio to fuel (lube/fuel ~0.1-0.5%)
r = (p.lube_l / p.litres).groupby(p.year).median()
p['lube_l'] = p.lube_l * p.year.map(lambda y: 1000 if r[y] < 1e-4 else 1)
print('median kWh by year before scaling:\n', med.round(1).to_dict())
print('median lube/fuel by year after scaling:', (p.lube_l / p.litres).groupby(p.year).median().round(5).to_dict())

# 2) island covariates from Table 1.5 (2026 yearbook; census 2022)
t = pd.read_excel(os.path.join(raw, '2026', '1.5.xlsx'), header=None)
atoll, rows = None, []
for _, r_ in t.iterrows():
    name = r_[1]
    if not isinstance(name, str): continue
    m = re.search(r'\(([A-Za-z\.]+)\)\s*$', name.strip())
    if m and pd.isna(r_[2]): atoll = m.group(1).lower().replace('.', ''); continue
    if pd.notna(r_[2]) and pd.notna(r_[3]):
        rows.append(dict(atoll=atoll, name=re.sub(r"[^a-z]", '', name.lower()), area_ha=r_[2], pop2022=r_[3], dist_male_km=r_[7]))
cov = pd.DataFrame(rows)
cov.loc[cov.name.isin(['male', 'villingili', 'hulhumale']), 'atoll'] = 'k'
cov['key'] = cov.atoll.str.replace('adh', 'adh') + '.' + cov.name
alias = {'aa': 'aa', 'adh': 'adh', 'k': 'k', 'v': 'v'}
p['key'] = p.island.str.split('.').str[0] + '.' + p.island.str.split('.').str[1].str.replace(r'[^a-z]', '', regex=True)
p['key'] = p.key.replace({'k.vilimale': 'k.villingili', 'k.gaafaru': 'k.gaafuru'})
p = p.merge(cov[['key', 'area_ha', 'pop2022', 'dist_male_km']], on='key', how='left')
print('islands without census match:', sorted(p[p.pop2022.isna()].island.unique()))

# 3) derived variables and quality flags
p['sfc'] = p.kwh / p.litres                      # kWh per litre (fuel efficiency)
p['days'] = pd.to_datetime(dict(year=p.year, month=p.month, day=1)).dt.days_in_month
p['mean_kw'] = p.kwh / (p.days * 24)             # average load, kW
p['lube_per_mwh'] = p.lube_l / (p.kwh / 1000)
p['group'] = np.select([p.island.isin(['k.male', 'k.hulhumale']), p.island.isin(['k.vilimale']),
                        p.island.isin(['k.thilafushi', 'k.gulhifalhu'])], ['GreaterMale_grid', 'Vilimale', 'Industrial'], 'Outer_island')
p = p.sort_values(['island', 'year', 'month'])
lz = np.log(p.sfc.where(np.isfinite(p.sfc) & (p.sfc > 0)))
loc = lz.groupby(p.island).transform(lambda x: x.rolling(7, center=True, min_periods=3).median())
mad = (lz - loc).abs().groupby(p.island).transform('median') * 1.4826
p['robust_z'] = (lz - loc) / mad.clip(lower=0.05)   # MAD floor 5% so stable plants are not over-flagged
p['flag_physical'] = ~np.isfinite(p.sfc) | (p.sfc < 1.5) | (p.sfc > 5.0)   # impossible for diesel gensets
p['flag_outlier'] = p.robust_z.abs() > 4                                     # isolated spike vs local 7-month median
p['flag_any'] = p.flag_physical | p.flag_outlier | (p.kwh <= 0) | (p.litres <= 0)
out = os.path.join(base, 'data', 'processed', 'paper86_panel.csv'); p.to_csv(out, index=False)
print('rows', len(p), '| flagged', int(p.flag_any.sum()), '(physical', int(p.flag_physical.sum()), ', outlier', int(p.flag_outlier.sum()), ')')
print(p[p.flag_any].groupby('island').size().sort_values(ascending=False).head(10).to_dict())
