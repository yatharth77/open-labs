import pandas as pd, numpy as np, json
S=pd.read_pickle('sector_daily.pkl'); C=pd.read_pickle('closes.pkl')
secs=[c for c in S if not c.endswith('__n') and c!='NIFTY 50']
S=S[S.index>='2006-01-01']
idx=(1+S[secs+['NIFTY 50']].fillna(0)).cumprod()
yr=idx.resample('YE').last().pct_change()*100; yr.index=yr.index.year
yr.loc[2006]=(idx.resample('YE').last().iloc[0]-1)*100
yr=yr.sort_index()
out={'annual':yr.round(1).to_dict()}
print('ANNUAL RETURNS %'); print(yr.loc[2014:].round(0).T.to_string())
# momentum test: rank on trailing 12m at each year end, next calendar year return
rows=[]
for y in range(2007,2026):
    past=yr.loc[y,secs]; nxt=yr.loc[y+1,secs]
    rk=past.rank(ascending=False)
    top=nxt[rk<=3].mean(); bot=nxt[rk>=len(secs)-2].mean(); avg=nxt.mean()
    rho=past.corr(nxt,method='spearman')
    rows.append(dict(year=y+1,top3_next=top,bottom3_next=bot,all_next=avg,rank_corr=rho,top3=list(past.sort_values(ascending=False).index[:3])))
M=pd.DataFrame(rows); print('\nMOMENTUM (last year top-3 sectors -> next year)'); print(M[['year','top3_next','bottom3_next','all_next','rank_corr']].round(1).to_string(index=False))
print('avg: top3 %.1f%% bottom3 %.1f%% all %.1f%% | top3 beat all in %d/%d years | mean rank corr %.2f'%(M.top3_next.mean(),M.bottom3_next.mean(),M.all_next.mean(),(M.top3_next>M.all_next).sum(),len(M),M.rank_corr.mean()))
# 6-month momentum at end of June -> next 12 months? also monthly rebalanced 12-1 momentum
m=idx.resample('ME').last(); mr=m.pct_change()
res=[]
for i in range(12,len(m)-1):
    sig=(m.iloc[i-1]/m.iloc[i-12]-1)[secs]   # 12-1 momentum
    nxt=mr.iloc[i+1][secs]; rk=sig.rank(ascending=False)
    res.append((m.index[i+1],nxt[rk<=3].mean(),nxt[rk>=len(secs)-2].mean(),nxt.mean()))
R=pd.DataFrame(res,columns=['m','top','bot','all']).set_index('m')
ann=lambda x:((1+x).prod()**(12/len(x))-1)*100
print('\nMonthly-rebalanced 12-1 momentum, annualised: top3 %.1f%% | bottom3 %.1f%% | all sectors %.1f%%'%(ann(R.top),ann(R.bot),ann(R['all'])))
for a,b in (('2006','2015'),('2016','2026')):
    r=R.loc[a:b]; print(f'  {a}-{b}: top3 {ann(r.top):.1f}% bottom3 {ann(r.bot):.1f}% all {ann(r["all"]):.1f}%')
# seasonality: average return by calendar month
mm=mr[secs+['NIFTY 50']].copy(); mm['mon']=mm.index.month
sea=mm.groupby('mon').mean()*100
print('\nSEASONALITY avg monthly %, Jan-Mar:'); print(sea.loc[[1,2,3]].round(1).T.to_string())
# current state
last=idx.index[-1]
def ret(n): return (idx.iloc[-1]/idx.iloc[-1-n]-1)*100
st=pd.DataFrame({'2026':yr.loc[2026],'6m':ret(126),'3m':ret(63),'1m':ret(21),
                 'from_52w_high':(idx.iloc[-1]/idx.iloc[-252:].max()-1)*100,
                 'vs_200d':(idx.iloc[-1]/idx.iloc[-200:].mean()-1)*100,
                 'vol_ann':S[secs+['NIFTY 50']].iloc[-252:].std()*np.sqrt(252)*100,
                 'maxdd_20y':((idx/idx.cummax())-1).min()*100})
print('\nCURRENT STATE (to',last.date(),')'); print(st.round(1).sort_values('2026',ascending=False).to_string())
json.dump(dict(annual=yr.round(2).reset_index().to_dict('list'),mom=M.round(2).to_dict('list'),sea=sea.round(2).to_dict(),
               state=st.round(2).to_dict()),open('results.json','w'),default=str)
