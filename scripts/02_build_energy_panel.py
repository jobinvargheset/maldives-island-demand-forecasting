"""Build island x month panel of electricity production (kWh) and fuel (litres), Statistical Yearbook tables 12.2/12.3, data years 2018-2025."""
import sys, re, glob, os, pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
raw = os.path.join(base, 'data', 'raw', 'statistical_yearbook')
MON = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']
def norm(s): return re.sub(r"[^a-z.]", '', str(s).lower().replace('adh.', 'adh.').strip())
def parse(path):
    df = pd.read_excel(path, header=None)
    title = next((v for v in df.iloc[:6].values.ravel() if isinstance(v, str) and 'Table' in v), '')
    yr = int(re.findall(r'(20\d\d)\s*$', title.strip())[0]) if re.findall(r'(20\d\d)\s*$', title.strip()) else None
    # month header row
    hdr = None
    for i in range(min(10, len(df))):
        vals = [str(v).strip().lower()[:3] for v in df.iloc[i].values]
        if sum(v in MON for v in vals) >= 10: hdr = i; break
    cols = {j: MON.index(str(v).strip().lower()[:3]) + 1 for j, v in enumerate(df.iloc[hdr].values) if str(v).strip().lower()[:3] in MON}
    recs, region = [], None
    for i in range(hdr + 1, len(df)):
        name = df.iat[i, 0]
        if not isinstance(name, str) or name.lower().startswith(('source', 'note')): continue
        vals = {m: pd.to_numeric(df.iat[i, j], errors='coerce') for j, m in cols.items()}
        if all(pd.isna(v) for v in vals.values()): region = name.strip(); continue
        if not re.match(r'^\s*[A-Za-z]{1,3}\s*\.', name): continue
        for m, v in vals.items(): recs.append(dict(island=norm(name), region=region, year=yr, month=m, value=v))
    return title, pd.DataFrame(recs)
out = {}
for tab, var in [('12.2', 'kwh'), ('12.3', 'litres')]:
    frames = []
    for f in sorted(glob.glob(os.path.join(raw, '*', tab + '*.xls*'))):
        if re.match(r'12\.2\d', os.path.basename(f)) or re.match(r'12\.3\d', os.path.basename(f)): continue
        t, d = parse(f); d['source'] = os.path.relpath(f, raw); frames.append(d)
        print(tab, os.path.relpath(f, raw), '| year', d.year.iloc[0] if len(d) else None, '| islands', d.island.nunique(), '|', t[:70])
    out[var] = pd.concat(frames).rename(columns={'value': var})
panel = out['kwh'].merge(out['litres'][['island', 'year', 'month', 'litres']], on=['island', 'year', 'month'], how='outer')
panel = panel.drop_duplicates(['island', 'year', 'month'])
os.makedirs(os.path.join(base, 'data', 'processed'), exist_ok=True)
panel.to_csv(os.path.join(base, 'data', 'processed', 'energy_panel_island_month.csv'), index=False)
print(panel.groupby('year').agg(islands_kwh=('kwh', lambda s: s.notna().groupby(panel.loc[s.index, 'island']).any().sum()),
                                islands_fuel=('litres', lambda s: s.notna().groupby(panel.loc[s.index, 'island']).any().sum())))
