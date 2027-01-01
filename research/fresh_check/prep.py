import pandas as pd, numpy as np
d=pd.read_csv('/home/claude/ol/signals/fresh/daily.csv.gz'); m=pd.read_csv('/home/claude/ol/signals/fresh/m5.csv.gz')
for x in (d,m): x['t']=pd.to_datetime(x.t); x['day']=x.t.dt.tz_convert('Asia/Kolkata').dt.date.astype(str)
d=d[d.day<'2027-01-01']; m=m[m.day<'2027-01-01']
a=m.groupby(['sym','day']).agg(o5=('o','first'),h5=('h','max'),l5=('l','min'),c5=('c','last'),v5=('v','sum'),nb=('o','size')).reset_index()
a=a[a.nb>=70]
J=a.merge(d,on=['sym','day'],how='left')
ratio=(J.v/J.v5).groupby(J.sym).median()            # daily volume includes auctions; scale 5-min volume to it
bad=J[J.c.isna()|((J.c/J.c5-1).abs()>0.01)].copy()
bad['v']=bad.v5*bad.sym.map(ratio)
fix=pd.DataFrame(dict(sym=bad.sym,day=bad.day,o=bad.o5,h=bad.h5,l=bad.l5,c=bad.c5,v=bad.v))
D=pd.concat([d[~d.set_index(['sym','day']).index.isin(fix.set_index(['sym','day']).index)][['sym','day','o','h','l','c','v']],fix])
D=D.sort_values(['sym','day']).reset_index(drop=True)
D.to_pickle('daily_clean.pkl'); m.to_pickle('m5.pkl')
print('replaced',len(fix),'bad/missing daily bars from 5-min data; rows',len(D))
