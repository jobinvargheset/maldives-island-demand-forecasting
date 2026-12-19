"""Paper 87 — build the forecasting panel.
Inputs (all public): paper86_panel.csv (monthly kWh, 35 STELCO powerhouses, units harmonised);
energy_panel_island_month.csv (kWh for ~185 islands, 2021-2023, for the cross-section);
Yearbook Table 10.15 (tourist establishments & beds by island, Dec 2019-2025); Table 10.8 (monthly arrivals 2015-2025);
Table 1.5 via paper86 (population 2022); NASA POWER monthly weather for the four atolls.
Outputs: data/processed/paper87_panel.csv, paper87_beds_island_year.csv, paper87_cross_section_2022.csv
"""
import os, re, sys, json, urllib.request, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
here = os.path.dirname(os.path.abspath(__file__)); base = os.path.join(here, '..')
YB = os.path.join(base, 'data', 'raw', 'statistical_yearbook'); PR = os.path.join(base, 'data', 'processed')
RAW = os.path.join(base, 'data', 'raw')

def num(v):
    try: return float(str(v).replace(',', ''))
    except Exception: return 0.0
def norm(s): return re.sub(r"[^a-z]", '', str(s).lower())

# ---------- 1. tourist beds by island, year-end ----------
rows = []
for ed in range(2020, 2027):
    x = pd.read_excel(os.path.join(YB, str(ed), '10.15.xlsx'), header=None)
    title = str(x.iloc[1, 0]); yr = int(re.search(r'Dec (\d{4})', title).group(1))
    if ed == 2022: yr = 2021  # 2022 edition's title repeats "Dec 2020"; it is the next year-end (checked below)
    prefix, prev_blank = None, True
    for i, r in x.iterrows():
        if i < 5: continue
        if pd.isna(r[0]): prev_blank = True; continue
        name = str(r[0]).strip()
        m = re.search(r'\(([A-Za-z]+)\)\s*$', name)
        if prev_blank:
            prev_blank = False
            if m: prefix = m.group(1).lower(); continue
            if name.startswith('Addu'): prefix = 's'; continue
            if name.startswith('North Thiladhunmathi'): prefix = 'ha'; continue
            if name.startswith("Greater Male"): prefix = 'gm'; continue
            if name.startswith('Total'): prefix = None; continue
        if prefix is None or prefix == 'gm': continue
        rows.append(dict(edition=ed, year=yr, island=f"{prefix}.{norm(name)}", resort_beds=num(r[2]), hotel_beds=num(r[4]),
                         gh_n=num(r[5]), gh_beds=num(r[6])))
beds = pd.DataFrame(rows)
beds['island'] = beds.island.replace({'adh.dhidhdhoo': 'adh.dhihdhoo', 'adh.hangnaameedhoo': 'adh.hangnameedhoo'})
beds = beds[beds.edition != 2022]   # 2022 edition repeats the Dec 2020 table exactly (same totals); no Dec 2021 stock published
mid = beds[beds.year.isin([2020, 2022])].groupby('island')[['resort_beds', 'hotel_beds', 'gh_n', 'gh_beds']].mean().reset_index()
mid['year'] = 2021; mid['edition'] = 0   # interpolated year-end 2021
beds = pd.concat([beds, mid], ignore_index=True)
chk = beds.groupby('edition')[['gh_beds']].sum()
print('guesthouse beds by edition (check 2021 vs 2022 editions differ):', chk.gh_beds.round(0).to_dict())
beds['tourist_beds_local'] = beds.hotel_beds + beds.gh_beds   # beds ON the inhabited island (resorts are separate islands)
beds.to_csv(os.path.join(PR, 'paper87_beds_island_year.csv'), index=False)

# ---------- 2. national monthly arrivals ----------
x = pd.read_excel(os.path.join(YB, '2026', '10.8.xlsx'), header=None); arr = []; yr = None
for i, r in x.iterrows():
    v = str(r[0]).strip()
    if re.fullmatch(r'20\d\d', v): yr = int(v); continue
    if v == 'Total' and yr:
        for mth in range(1, 13): arr.append(dict(year=yr, month=mth, arrivals=num(r[1 + mth])))
arr = pd.DataFrame(arr); print('arrivals years', arr.year.min(), arr.year.max(), 'total 2025', arr[arr.year == 2025].arrivals.sum())

# ---------- 3. NASA POWER weather ----------
pts = {'k': (4.30, 73.50), 'aa': (4.05, 72.85), 'adh': (3.60, 72.85), 'v': (3.45, 73.45)}
wx = []
for a, (lat, lon) in pts.items():
    cache = os.path.join(RAW, f'nasa_power_monthly_wx_{a}.json')
    if not os.path.exists(cache):
        u = ('https://power.larc.nasa.gov/api/temporal/monthly/point?parameters=T2M,T2M_MAX,RH2M,PRECTOTCORR,WS2M,ALLSKY_SFC_SW_DWN'
             f'&community=RE&longitude={lon}&latitude={lat}&start=2017&end=2025&format=JSON')
        json.dump(json.load(urllib.request.urlopen(u, timeout=120)), open(cache, 'w'))
    P = json.load(open(cache))['properties']['parameter']
    for k in P['T2M']:
        if k[4:] == '13': continue
        rec = dict(atoll=a, year=int(k[:4]), month=int(k[4:]))
        for var in P: rec[var.lower()] = P[var][k] if P[var][k] > -900 else np.nan
        wx.append(rec)
wx = pd.DataFrame(wx); print('weather rows', len(wx), 'missing', int(wx.isna().sum().sum()))

# ---------- 4. island-month panel ----------
p = pd.read_csv(os.path.join(PR, 'paper86_panel.csv'))
p = p[p.group != 'Industrial'].copy(); p['atoll'] = p.island.str.split('.').str[0]
p['t'] = (p.year - 2018) * 12 + p.month - 1
# kWh plausibility: robust z of log kWh vs island 7-month rolling median (sfc flags concern fuel; here only output matters)
p = p.sort_values(['island', 'year', 'month'])
lk = np.log(p.kwh)
med = lk.groupby(p.island).transform(lambda s: s.rolling(7, center=True, min_periods=3).median())
mad = (lk - med).abs().groupby(p.island).transform(lambda s: s.rolling(7, center=True, min_periods=3).median()).clip(lower=0.03)
p['kwh_z'] = (lk - med) / (1.4826 * mad); p['flag_kwh'] = (p.kwh_z.abs() > 5) | ~np.isfinite(lk)
p = p.merge(arr, on=['year', 'month'], how='left').merge(wx, on=['atoll', 'year', 'month'], how='left')
# beds: year-end stock -> assign to the following year's months (beds available during year y = stock at end of y-1); 2018 uses Dec 2019 stock (flagged)
bk = beds[['year', 'island', 'gh_beds', 'hotel_beds', 'tourist_beds_local']].copy(); bk['year'] = bk.year + 1
alias = {'k.gaafaru': 'k.gaafaru', 'k.hulhumale': None, 'k.male': None, 'k.vilimale': None}
p = p.merge(bk, on=['island', 'year'], how='left')
first = beds[beds.year == 2019].set_index('island')
for c in ['gh_beds', 'hotel_beds', 'tourist_beds_local']:
    miss = p[c].isna() & (p.year == 2019)
    p.loc[miss, c] = p.loc[miss, 'island'].map(first[c])
    miss = p[c].isna() & (p.year == 2018)
    p.loc[miss, c] = p.loc[miss, 'island'].map(first[c])
    p[c] = p[c].fillna(0)
nomatch = sorted(set(p[p.group == 'Outer_island'].island) - set(beds.island))
print('outer islands without a bed-table match:', nomatch)
p.to_csv(os.path.join(PR, 'paper87_panel.csv'), index=False)
print('panel', p.shape, 'islands', p.island.nunique(), 'kwh flags', int(p.flag_kwh.sum()))

# ---------- 5. cross-section 2022 (all islands with output) ----------
e = pd.read_csv(os.path.join(PR, 'energy_panel_island_month.csv'))
e22 = e[e.year == 2022].groupby('island').agg(kwh=('kwh', 'sum'), n=('month', 'size')).reset_index()
e22 = e22[e22.n == 12]
pop = p[['island', 'pop2022', 'area_ha', 'dist_male_km']].drop_duplicates('island')
print('2022 cross-section islands with 12 months:', len(e22))
e22.to_csv(os.path.join(PR, 'paper87_cross_section_2022_raw.csv'), index=False)

