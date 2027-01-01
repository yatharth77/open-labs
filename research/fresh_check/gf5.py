import pandas as pd, numpy as np, json
m=pd.read_pickle('m5.pkl'); m['tod']=m.t.dt.tz_convert('Asia/Kolkata').dt.strftime('%H:%M')
PR=json.load(open('/home/claude/ol/signals/stock_profiles.json'))['rules']['GF']
C=0.1; rows=[]
for s,g in m[m.sym!='^NSEI'].groupby('sym'):
    days=sorted(g.day.unique()); byday={d:x.set_index('tod') for d,x in g.groupby('day')}
    v915=[]
    for k,d in enumerate(days):
        x=byday[d]
        if '09:15' not in x.index or len(x)<70: v915.append(np.nan); continue
        b=x.loc['09:15']; prev=byday[days[k-1]] if k else None
        hist=[v for v in v915[-20:] if np.isfinite(v)]
        v915.append(b.v)
        if prev is None: continue
        pc=prev.c.iloc[-1]; O=b.o; E=b.c; gap=O/pc-1; drop=E/O-1; rv=b.v/np.mean(hist) if np.mean(hist)>0 else 0
        if not (gap>=0.01 and drop<=-0.004): continue
        if not all(t in x.index for t in ('10:15','14:15','15:15','11:15','12:15','13:15')): continue
        after=x[x.index>='09:20']
        r=dict(sym=s,day=d,gap=gap*100)
        for stop in (1.0,1.5):
            hi=after[after.index<'15:15'].h.values; tods=after[after.index<'15:15'].index.tolist()
            hit=next((tods[i] for i,v in enumerate(hi) if v>=E*(1+stop/100)),None)
            for ex,last in (('10:20','10:15'),('14:20','14:15'),('15:15','15:15')):
                if hit is not None and hit<=last and not (ex=='15:15' and hit=='15:15'):
                    pnl=-stop
                else:
                    px=x.loc['15:15'].o if ex=='15:15' else x.loc[last].c
                    pnl=-(px/E-1)*100
                r[f's{stop}_{ex}']=pnl-C
            # board's current rule: each stock's own cover time (1% stop)
        own=PR.get(s,{}).get('exit','15:15'); lastbar={'10:20':'10:15','11:20':'11:15','12:20':'12:15','13:20':'13:15','14:20':'14:15','15:15':'15:15'}[own]
        hi=after[after.index<='15:10'].h.values; tods=after[after.index<='15:10'].index.tolist()
        hit=next((tods[i] for i,v in enumerate(hi) if v>=E*1.01),None)
        if hit is not None and (hit<=lastbar if own!='15:15' else True): pnl=-1.0
        else: pnl=-((x.loc['15:15'].o if own=='15:15' else x.loc[lastbar].c)/E-1)*100
        r['board']=pnl-C; r['own_exit']=own; r['own_neg']=PR.get(s,{}).get('avg',1)<=0
        rows.append(r)
G=pd.DataFrame(rows).sort_values(['day','gap'],ascending=[True,False]); G=G.groupby('day').head(3)
G.to_pickle('gf5.pkl')
print('5-min data',m.day.min(),'→',m.day.max(),'| setups (top 3/day):',len(G),'on',G.day.nunique(),'days')
for c in [c for c in G.columns if c.startswith('s1') or c=='board']:
    x=G[c]; print(f"{c:12s} won {100*(x>0).mean():3.0f}%  avg {x.mean():+.3f}%  total {x.sum():+.1f}%")
b=G[~G.own_neg].board; print('board rule excl. negative-record stocks: n',len(b),'won %.0f%% avg %+.3f%%'%(100*(b>0).mean(),b.mean()))
