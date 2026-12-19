"""Catalogue every Statistical Yearbook table (2019-2026): file, year, rows, English title."""
import sys, re, glob, os, pandas as pd, openpyxl, warnings
warnings.filterwarnings('ignore')
root = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'statistical_yearbook')
out = []
for f in glob.glob(os.path.join(root, '*', '*.xls*')):
    yb = os.path.basename(os.path.dirname(f)); title = ''; nrow = None
    try:
        df = pd.read_excel(f, header=None, nrows=8)
        for v in df.values.ravel():
            if isinstance(v, str) and re.search(r'table', v, re.I) and re.search(r'[A-Za-z]{4}', v):
                title = re.sub(r'\s+', ' ', v).strip(); break
        nrow = len(pd.read_excel(f, header=None))
    except Exception as e:
        title = f'ERR {type(e).__name__}'
    out.append(dict(yearbook=int(yb), file=os.path.basename(f), rows=nrow, title=title))
cat = pd.DataFrame(out).sort_values(['file', 'yearbook'])
cat.to_csv(os.path.join(root, '..', '..', 'catalog', 'yearbook_catalog.csv'), index=False, encoding='utf-8')
print(len(cat), 'tables;', (cat.title.str.startswith('ERR')).sum(), 'unreadable')
