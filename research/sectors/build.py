import pandas as pd, numpy as np, glob, sys
sys.path.insert(0,'/home/claude/ol/research/momentum'); from sectors import SECTORS, SECTOR_OF
d=pd.concat(pd.read_csv(p) for p in sorted(glob.glob('/home/claude/ol/nifty-data-archive/daily/*.csv.gz')))
d['day']=pd.to_datetime(d.t.str[:10])
C=d.pivot_table(index='day',columns='sym',values='c').sort_index()
C=C[C.index>='2004-01-01']
R=C.pct_change(fill_method=None)
# corporate actions Yahoo did not adjust (demergers / bonus): not real losses
for day,sym in (('2015-06-03','ADANIENT'),('2025-10-14','TMPV'),('2026-01-01','TRENT'),('2026-04-30','VEDL')):
    if sym in R.columns and pd.Timestamp(day) in R.index: R.loc[pd.Timestamp(day),sym]=np.nan
R=R.clip(-0.4,0.4)
S={}
for sec,mem in SECTORS.items():
    cols=[c for c in mem.split() if c in R.columns]
    S[sec]=R[cols].mean(axis=1,skipna=True); S[sec+'__n']=R[cols].notna().sum(axis=1)
S=pd.DataFrame(S); S['NIFTY 50']=R['^NSEI'] if '^NSEI' in R else np.nan
S.to_pickle('sector_daily.pkl'); C.to_pickle('closes.pkl')
n=S[[c for c in S if c.endswith('__n')]]
print('members with data, by year (median):'); print(n.groupby(n.index.year).median().loc[[2004,2006,2010,2015,2020,2026]].astype(int).T.rename(index=lambda x:x[:-3]))
