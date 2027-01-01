import pandas as pd, numpy as np, json
S=pd.read_pickle('sector_daily.pkl'); secs=[c for c in S if not c.endswith('__n') and c!='NIFTY 50']
S=S[S.index>='2006-01-01']; idx=(1+S[secs+['NIFTY 50']].fillna(0)).cumprod()
yr=idx.resample('YE').last().pct_change()*100; yr.index=yr.index.year; yr.loc[2006]=(idx.resample('YE').last().iloc[0]-1)*100; yr=yr.sort_index()
m=idx.resample('ME').last(); mom=(m.iloc[-2]/m.iloc[-13]-1)*100
def ret(n): return (idx.iloc[-1]/idx.iloc[-1-n]-1)*100
st=pd.DataFrame({'y26':yr.loc[2026],'m6':ret(126),'m3':ret(63),'hi':(idx.iloc[-1]/idx.iloc[-252:].max()-1)*100,
                 'd200':(idx.iloc[-1]/idx.iloc[-200:].mean()-1)*100,'vol':S[secs+['NIFTY 50']].iloc[-252:].std()*np.sqrt(252)*100,'mom':mom})
mr=m.pct_change(); sea=mr.groupby(mr.index.month).mean()*100
EXP={ # expert view summary per sector (sources below)
 'Banks':('Favoured','Sharekhan top pick; private banks at ~2.2x book vs ~2.7x average (Ladderup); ICICI Sec and Morgan Stanley (financials overweight)'),
 'Capital goods & defence':('Favoured','Sharekhan (power T&D), Ladderup and INVAsset (defence, grid equipment), Morgan Stanley (industrials overweight), L&T order inflows'),
 'Pharma & healthcare':('Split','Sharekhan top pick (patent expiries, CDMO); Morgan Stanley underweight health care; rally already large'),
 'IT':('Split','Sharekhan neutral, INVAsset expects pressure (firmer rupee, AI); ICICI Sec calls it a comeback bet'),
 'Auto':('Cautious','Sharekhan neutral; INVAsset expects pressure from higher EMIs'),
 'FMCG':('Cautious','Sharekhan neutral (consumption slow to recover); INVAsset cautious (9% food inflation)'),
 'Consumer & services':('Split','Morgan Stanley overweight consumer discretionary; INVAsset cautious on consumption'),
 'Financial services':('Mixed','SIP-flow beneficiaries (AMCs, insurers, brokers) liked; Sharekhan neutral on NBFCs'),
 'Metals & mining':('Some like','Sharekhan also likes metals; Morgan Stanley underweight materials'),
 'Cement & materials':('Some like','Sharekhan also likes cement; Morgan Stanley underweight materials'),
 'Oil & gas':('Avoid (MS)','Morgan Stanley underweight energy; crude a key risk for 2027'),
 'Power':('Mixed','Power equipment liked (Red Lions); Morgan Stanley underweight utilities'),
 'Realty & infra':('—','Infrastructure order flow liked; no clear view on realty'),
}
def col(v,scale=40):
    if pd.isna(v): return ''
    a=min(abs(v)/scale,1)*0.55; c='31,138,76' if v>0 else '208,59,59'
    return f"background:rgba({c},{a:.2f})"
order=st.drop('NIFTY 50').sort_values('mom',ascending=False).index.tolist()
rows=""
for s in order+['NIFTY 50']:
    r=st.loc[s]; e=EXP.get(s,('',''))
    rows+=(f"<tr><td><b>{s}</b></td><td class=n style='{col(r.mom,30)}'>{r.mom:+.0f}%</td><td class=n style='{col(r.y26,30)}'>{r.y26:+.0f}%</td>"
           f"<td class=n style='{col(r.m6,20)}'>{r.m6:+.0f}%</td><td class=n style='{col(r.m3,15)}'>{r.m3:+.0f}%</td><td class=n>{r.hi:+.0f}%</td>"
           f"<td class=n>{'above' if r.d200>0 else 'below'} ({r.d200:+.0f}%)</td><td class=n>{r.vol:.0f}%</td>"
           f"<td>{e[0]}</td></tr>")
years=list(range(2012,2027))
heat="".join(f"<tr><td><b>{s}</b></td>"+"".join(f"<td class=n style='{col(yr.loc[y,s],60)}'>{yr.loc[y,s]:+.0f}</td>" for y in years)+"</tr>" for s in order+['NIFTY 50'])
seasr="".join(f"<tr><td>{s}</td>"+"".join(f"<td class=n style='{col(sea.loc[mo,s],4)}'>{sea.loc[mo,s]:+.1f}</td>" for mo in (1,2,3))+"</tr>" for s in order+['NIFTY 50'])
exprows="".join(f"<tr><td><b>{s}</b></td><td>{EXP[s][0]}</td><td class=small>{EXP[s][1]}</td></tr>" for s in order)
html=f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Indian sectors: patterns and the 2027 setup</title><style>
:root{{--fg:#0b0b0b;--muted:#52514e;--bg:#f9f9f7;--panel:#fcfcfb;--line:rgba(11,11,11,.10)}}
@media (prefers-color-scheme: dark){{:root{{--fg:#ececea;--muted:#a9a8a3;--bg:#1a1a19;--panel:#232322;--line:rgba(255,255,255,.12)}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}.pg{{max-width:1100px;margin:0 auto;padding:20px 20px 60px}}
h1{{font-size:25px;margin:4px 0}}h2{{font-size:20px;margin:30px 0 6px}}.small,.muted{{color:var(--muted);font-size:13px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{padding:5px 7px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{color:var(--muted);font-weight:600}}.n{{text-align:right;white-space:nowrap}}.scroll{{overflow-x:auto}}
</style></head><body><div class="pg">
<h1>Indian sectors: 20-year patterns and the 2027 setup</h1>
<p class="muted">13 sectors built as equal-weight indices of the large caps the board scans (about 107 stocks), daily data 2006–2026 from the archive. Checked against published 2026 results: NIFTY about −3%, pharma the best sector, IT and FMCG the worst — the same ordering as here. Returns are price only (no dividends).</p>
<div class="card"><b style="font-size:18px">What the data and the experts say about 2027</b><ul>
<li><b>Data and experts agree:</b> <b>Banks</b> (up {st.loc['Banks','m3']:.0f}% in 3 months, above their 200-day average, and the most widely recommended sector) and <b>capital goods & defence</b> (strong 12-month trend and broad expert support, but down {abs(st.loc['Capital goods & defence','m6']):.0f}% over 6 months).</li>
<li><b>Strongest trend, experts split:</b> <b>pharma & healthcare</b> — the top sector on every measure here (+{st.loc['Pharma & healthcare','y26']:.0f}% in 2026, 2% from its high, the lowest volatility), but after a year this strong some brokers (Morgan Stanley) have moved underweight.</li>
<li><b>Weak on both:</b> <b>FMCG, oil & gas, NBFCs/financial services, cement</b> — falling trends and cautious or mixed expert views.</li>
<li><b>IT is the wild card:</b> down {abs(st.loc['IT','y26']):.0f}% in 2026 on AI fears, but up {st.loc['IT','m6']:.0f}% over 6 months; experts are split between “avoid” and “comeback”.</li>
<li><b>How much does last year's trend tell you?</b> A little. Since 2016, the 3 sectors with the best 12-month trend beat the average over the next 12 months <b>64% of the time</b>, by about <b>2 points</b> on average. Using just last calendar year's top 3, it worked in only 10 of 19 years.</li>
</ul></div>

<h2>Where each sector stands now</h2>
<p class="muted">Sorted by the 12-month trend (Jan–Nov 2026, the standard momentum measure that skips the last month).</p>
<div class="scroll"><table><tr><th>Sector</th><th class=n>12-month trend</th><th class=n>2026</th><th class=n>6 months</th><th class=n>3 months</th><th class=n>From 52-week high</th><th class=n>vs 200-day avg</th><th class=n>Volatility</th><th>Experts on 2027</th></tr>{rows}</table></div>

<h2>20 years of sector returns (% per calendar year)</h2>
<div class="scroll"><table><tr><th>Sector</th>{''.join(f'<th class=n>{y}</th>' for y in years)}</tr>{heat}</table></div>
<p class="small">Leadership rotates: the best sector of one year is often average the next (pharma was the worst in 2016 and 2022, the best in 2020 and 2026; IT led in 2020–21 and lagged in 2022 and 2025–26).</p>

<h2>Does the trend carry into the next year?</h2>
<div class="card"><ul>
<li><b>Monthly, 12-month trend:</b> since 2016, holding the top-3 sectors gave about <b>24% a year vs 14%</b> for the bottom 3 and 21% for all sectors. In 2006–2015 it made no difference (18% vs 19%).</li>
<li><b>Calendar year:</b> last year's top 3 beat the average next year in only <b>10 of 19 years</b>; the ranking correlation is weak (0.13).</li>
<li>So a trend tilt has helped modestly in the last decade, but it's not reliable enough to bet on alone.</li>
</ul></div>

<h2>Seasonality: the first three months</h2>
<p class="muted">Average return by month, 2006–2026. January and February have been weak for most sectors; March has usually been strong. Small effects, easily swamped by news.</p>
<div class="scroll" style="max-width:520px"><table><tr><th>Sector</th><th class=n>Jan</th><th class=n>Feb</th><th class=n>Mar</th></tr>{seasr}</table></div>

<h2>Expert views for 2027</h2>
<div class="scroll"><table><tr><th>Sector</th><th>View</th><th>Who says what</th></tr>{exprows}</table></div>
<p class="small">Index calls: Morgan Stanley Sensex 95,000 base case (50%), 105,000 bull (30%), 68,000 bear (20%); ICICI Securities NIFTY ~30,000; CLSA 28,500; Macquarie 29,000; Sharekhan expects 10–12%. Risks named repeatedly: crude oil, inflation and rate hikes (RBI repo at 5.50%), a possible El Niño monsoon, AI disruption, heavy IPO supply.</p>

<h2>Limits</h2>
<div class="card"><ul>
<li><b>Survivorship bias:</b> sectors use today's large caps going back in time, so past returns look better than an investor would have actually earned.</li>
<li>Equal-weight indices differ from NSE's weighted sector indices (e.g. pharma +30% here vs +38% for NIFTY Pharma).</li>
<li>Four unadjusted corporate actions were removed (VEDL and TMPV demergers, TRENT bonus, ADANIENT 2015).</li>
<li>Past patterns and expert forecasts are not predictions you can rely on; 2026 itself was widely forecast to be a good year.</li>
</ul></div>
<p class="small">Sources: <a href="https://www.businesstoday.in/markets/trending-stocks/story/markets-may-rise-10-12-in-2027-banks-pharma-capital-goods-top-picks-sharekhans-saurabh-prasad-576127-2026-12-29">Business Today (Sharekhan)</a> · <a href="https://upstox.com/news/market-news/stocks/market-outlook-2027-banks-defence-exporters-to-watch-as-experts-cite-cost-concerns-what-s-next-for-indian-equities/article-205412/">Upstox (Ladderup, INVAsset, Red Lions)</a> · <a href="https://www.ibtimes.com.au/india-stock-picks-brokerage-outlook-2027-1881006">IBTimes (Morgan Stanley, ICICI Sec, CLSA, Macquarie)</a> · <a href="https://www.devdiscourse.com/article/business/4026783-sensex-nifty-set-to-end-2026-in-red-after-decade-long-winning-streak-though-pharma-outperforms">Devdiscourse (2026 sector results)</a> · <a href="https://www.analyticsinsight.net/stocks/nifty-it-falls-14-in-2026-can-indian-tech-stocks-rebound-in-2027">Analytics Insight (IT)</a> · data: nifty-data-archive · Not SEBI-registered; not advice.</p>
</div></body></html>"""
open('/home/claude/ol/sectors_2027_report.html','w').write(html); print('ok')
