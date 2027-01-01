"""Independent re-test of the board's daily rules on fresh Yahoo data (repaired), Jan 2024 – Dec 2026.
Rules re-implemented from signals/engine.py definitions; every qualifying day counts (as the board logs it)."""
import pandas as pd, numpy as np, json
import sys; D=pd.read_pickle(sys.argv[1]); P=json.load(open('/home/claude/ol/signals/priors.json'))
COST=0.25
N=D[D.sym=='^NSEI'].set_index('day').c
nd=N.index.tolist(); nc=N.values
healthy={nd[i]: (nc[i]>nc[max(0,i-49):i+1].mean() and nc[i]>nc[max(0,i-199):i+1].mean()) for i in range(199,len(nd))}
nret={nd[i]:(nc[i]/nc[i-1]-1)*100 for i in range(1,len(nd))}
def tier(h,c_i,i):
    for name,L in (("2y",504),("1y",252),("6m",126)):
        if i-L<0: continue
        w=h[i-L:i]; m=w.max()
        if c_i>m: return name,m,i-(i-L+int(np.argmax(w)))
    return None
trades=[]
for s,g in D[D.sym!='^NSEI'].groupby('sym'):
    g=g.reset_index(drop=True); o,h,l,c,v=(g[k].values for k in 'ohlcv'); dy=g.day.tolist(); n=len(g)
    for i in range(270,n):
        v50=v[i-50:i].mean(); base=v[i-59:i-9].mean()
        vr=v[i]/v50 if v50 else 0; v10=v[i-9:i+1].mean()/base if base else 0
        d200=c[i-199:i+1].mean(); r5=c[i]/c[i-5]-1
        def add(code,e_i,exit_px,exit_i,entry=None):
            entry=o[e_i] if entry is None else entry
            trades.append(dict(rule=code,sym=s,sig=dy[i],entry_day=dy[e_i],exit_day=dy[exit_i] if exit_i<n else None,
                               done=exit_i<n,ret=(exit_px/entry-1)*100-COST if exit_px else np.nan))
        # B4
        if healthy.get(dy[i]) and c[i]>h[i-252:i].max() and vr>2 and i+1<n:
            e=i+1; x=min(i+63,n-1); add('B4',e,c[x],i+63)
        # S9
        t=tier(h,c[i],i)
        if t and t[2]>=20 and vr>=2 and v10>=1.5 and i+11<n:
            j=i+10; vpost=v[i+1:j+1].mean()/base
            if c[j]>t[1] and vpost>=1.3:
                e=j+1; x=min(j+63,n-1); add('S9',e,c[x],j+63)
        # A2 / A5
        if r5<-0.12 and c[i]>d200 and i+1<n:
            e=i+1; E=o[e]; x=min(i+21,n-1); add('A2',e,c[x],i+21)
            res=None
            for k in range(e,min(i+21,n-1)+1):
                if l[k]<=E*0.90: res=(E*0.90,k); break
                if h[k]>=E*1.05: res=(E*1.05,k); break
            if res is None: res=(c[x],i+21)
            add('A5',e,res[0],res[1] if res[1]!=i+21 else i+21)
        # O2 (approx with the close instead of the 15:00 price)
        if i+1<n and (c[i]/c[i-1]-1)*100<=-3 and nret.get(dy[i],0)<=-1.5 and c[i]>d200:
            add('O2~',i,c[i+1],i+1,entry=c[i])
T=pd.DataFrame(trades); T.to_pickle(sys.argv[2])
done=T[T.done]
print('signals from',T.sig.min(),'to',T.sig.max())
print(f"{'rule':5s} {'n':>5s} {'won':>5s} {'avg':>7s} | last 12m n won avg | claimed (11y backtest) won / avg / since-2022")
for r,g in done.groupby('rule'):
    l12=g[g.sig>='2026-01-01']; k=r.rstrip('~'); p=P.get(k,{})
    print(f"{r:5s} {len(g):5d} {100*(g.ret>0).mean():4.0f}% {g.ret.mean():+6.2f}% | {len(l12):4d} {100*(l12.ret>0).mean() if len(l12) else float('nan'):3.0f}% {l12.ret.mean() if len(l12) else float('nan'):+6.2f}% | {p.get('win')}% / {p.get('avg')}% / {p.get('oos_win')}%")
print('open (not finished yet):',T[~T.done].rule.value_counts().to_dict())
# unique stock episodes (first signal day of a run) to avoid counting repeats
for r in ('A2','A5','B4'):
    g=done[done.rule==r].sort_values(['sym','sig']); g['gap']=pd.to_datetime(g.sig).groupby(g.sym).diff().dt.days
    u=g[(g.gap.isna())|(g.gap>10)]; print(r,'first-day-only:',len(u),'won %.0f%% avg %+.2f%%'%(100*(u.ret>0).mean(),u.ret.mean()))
