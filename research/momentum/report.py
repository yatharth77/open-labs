"""Build momentum_report.html (a tab on the research site) from /home/claude/mom results."""
import json
rs = lambda x: ("−" if x < 0 else "") + "₹" + f"{abs(round(x)):,}"
R = json.load(open("/home/claude/mom/results.json"))
ST = json.load(open("/home/claude/mom/stability.json"))
CURVE = json.load(open("/home/claude/mom/feat/_curve.json"))
keep = ("trades no_trade_days win avg_win avg_loss exp exp_R pf_gross pf_net max_dd dd_pct worst_day streak margin "
        "deployed costs total_net total_gross stop_loss_avg p95_day p99_day").split()
DATA = {k: [v.get(f) for f in keep] for k, v in R.items()}

best = max((k for k in R if k.endswith("s0.0005") and R[k]["trades"] >= 300), key=lambda k: R[k]["pf_net"])
best_st = best.replace("s0.0005", "s0.001")
best_m1 = max((k for k in R if k.endswith("s0.0005") and "|m1|" in k and R[k]["trades"] >= 300), key=lambda k: R[k]["pf_net"])


def label(k):
    f, mode, cap, ks, x, m, s = k.split("|")
    ex = {"x1": "2R bracket", "x2": "Breakeven + VWAP trail", "x3": "50/50 scale-out"}[x]
    return (f"{'filters on' if f == 'ON' else 'filters off' if f == 'OFF' else f}, {mode}, "
            f"{'max 1/sector' if cap == 'cap' else 'uncapped'}, {ex}, "
            f"{'₹2K risk' if m == 'm1' else '₹5L notional'}")


b, bs = R[best], R[best_st]
checks = [
    ("Net profit factor ≥ 1.25", f"{b['pf_net']:.2f}", b["pf_net"] >= 1.25),
    ("Positive net expectancy at 0.10% slippage", f"{rs(bs['exp'])} per trade", bs["exp"] > 0),
    ("Max drawdown < 20% of deployed margin", f"₹{b['max_dd']:,} = {b['dd_pct']:.0f}% of ₹{b['deployed']:,}", b["dd_pct"] < 20),
    ("≥ 300 trades", f"{b['trades']:,}", b["trades"] >= 300),
]
check_html = "".join(f"<tr><td>{a}</td><td class='n'>{v}</td><td class='{'ok' if ok else 'bad'}'>{'Pass' if ok else 'Fail'}</td></tr>" for a, v, ok in checks)

yr = ST["ON|FIRST3|uncap|k0.4|x2|m1|s0.0005"]["yearly"]
mx = max(abs(v) for v in yr.values())
bars = "".join(
    f"<div class='yb'><span class='yl'>{y}</span><span class='track'><span class='bar {'pos' if v >= 0 else 'neg'}' "
    f"style='width:{abs(v) / mx * 48:.1f}%;{'left:50%' if v >= 0 else f'right:50%'}'></span></span>"
    f"<span class='yv'>{'+' if v >= 0 else '−'}₹{abs(v):,}</span></div>" for y, v in yr.items())
mon = ST["ON|FIRST3|uncap|k0.4|x2|m1|s0.0005"]["monthly"]
mpos = sum(v > 0 for v in mon.values())
conc = "".join(f"<tr><td>{m}</td><td>{a.split(': ', 1)[1]}</td><td>{c.split(': ', 1)[1]}</td></tr>" for m, (a, c) in ST["conc"].items())

def abl(ref):
    mode, cap, k, x, m = ref.split("|"); rows = ""
    names = {"ON": "All five filters on", "ON-adr_cap": "…without ADR-used ≤ 0.65 (back to 1.05)", "ON-adr_min": "…without ADR ≥ 1.8%",
             "ON-gap_cap": "…without |gap| ≤ 4%", "ON-dwell": "…without the 5-minute dwell", "ON-regime": "…without the NIFTY regime gate",
             "OFF": "All filters off (repo defaults)"}
    for c, nm in names.items():
        r = R[f"{c}|{mode}|{cap}|{k}|{x}|{m}|s0.0005"]; s = R[f"{c}|{mode}|{cap}|{k}|{x}|{m}|s0.001"]
        rows += (f"<tr><td>{nm}</td><td class='n'>{r['trades']:,}</td><td class='n'>{r['win']:.1f}%</td><td class='n'>{rs(r['exp'])}</td>"
                 f"<td class='n'>{r['pf_net']:.2f}</td><td class='n'>{rs(s['exp'])}</td><td class='n'>₹{r['max_dd']:,}</td></tr>")
    return rows

ksens = ""
for mode in ("FIRST3", "SNAP_0930", "SNAP_0945", "SNAP_1000"):
    for x, xn in (("x1", "2R bracket"), ("x2", "Breakeven + VWAP"), ("x3", "50/50 scale-out")):
        cells = "".join(f"<td class='n'>{R[f'ON|{mode}|uncap|k{k}|{x}|m1|s0.0005']['pf_net']:.2f} / {rs(R[f'ON|{mode}|uncap|k{k}|{x}|m1|s0.0005']['exp'])}</td>" for k in ("0.35", "0.4", "0.5"))
        ksens += f"<tr><td>{mode}</td><td>{xn}</td>{cells}</tr>"

p1 = R["ON|FIRST3|uncap|k0.4|x2|m1|s0.0005"]

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Intraday momentum (MIS) backtest</title>
<style>
:root{{--fg:#0b0b0b;--muted:#52514e;--bg:#f9f9f7;--panel:#fcfcfb;--line:rgba(11,11,11,.10);--ok:#1f8a4c;--bad:#d03b3b;--warn:#c98a00;--grid:#e9e8e2;--bar:#6b8fd6}}
@media (prefers-color-scheme: dark){{:root{{--fg:#ececea;--muted:#a9a8a3;--bg:#1a1a19;--panel:#232322;--line:rgba(255,255,255,.12);--grid:#2f2f2d;--ok:#4cc27e;--bad:#ef6b6b}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
.pg{{max-width:1160px;margin:0 auto;padding:20px 20px 64px}}
h1{{font-size:26px;margin:4px 0 6px}}h2{{font-size:21px;margin:36px 0 8px}}h3{{font-size:16px;margin:20px 0 6px}}
p,li{{color:var(--fg)}}.muted,.small{{color:var(--muted)}}.small{{font-size:13px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}}
.verdict{{border-left:5px solid var(--bad)}}.verdict b.big{{font-size:28px;color:var(--bad);letter-spacing:.5px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:12px 0}}
.tile{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}}.tile b{{display:block;font-size:22px;font-variant-numeric:tabular-nums}}.tile span{{font-size:12px;color:var(--muted)}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}
th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{font-weight:600;color:var(--muted);position:sticky;top:0;background:var(--bg)}}
td.n,th.n{{text-align:right;white-space:nowrap}}.ok{{color:var(--ok);font-weight:600}}.bad{{color:var(--bad);font-weight:600}}
.scroll{{overflow-x:auto}}
.ctl{{display:flex;flex-wrap:wrap;gap:16px;margin:8px 0 10px;font-size:14px}}.ctl label{{margin-right:10px;white-space:nowrap}}
.yb{{display:grid;grid-template-columns:48px 1fr 100px;align-items:center;gap:8px;font-size:13px;font-variant-numeric:tabular-nums;margin:3px 0}}
.track{{position:relative;height:16px;background:linear-gradient(var(--grid),var(--grid)) 50% 0/1px 100% no-repeat}}
.bar{{position:absolute;top:2px;height:12px;border-radius:3px}}.bar.pos{{background:var(--ok)}}.bar.neg{{background:var(--bad)}}.yv{{text-align:right}}
tr.hl td{{background:rgba(107,143,214,.12)}}
</style></head><body><div class="pg">
<h1>Intraday momentum (MIS): 107 F&amp;O stocks, 2016–2026</h1>
<p class="muted">Backtest of the "top setups" momentum scanner: buy stocks rising with their sector, above VWAP, near the day's high on heavy volume (or the mirror image short). 1-minute data, 1 Jan 2016 – 8 Apr 2026, about 1,000–7,600 trades per configuration, 864 configurations in all.</p>

<div class="card verdict"><b class="big">KILL</b>
<p style="margin:6px 0 10px">No configuration comes close. The signal has a <b>small real edge before costs</b> (gross profit factor about 1.2–1.3), but brokerage, taxes and slippage eat half to almost all of it, and the swings are far larger than the margin you'd deploy.
The best of all 864 combinations is <i>{label(best)}</i>:</p>
<table><tr><th>Pass test</th><th class="n">Best configuration</th><th>Result</th></tr>{check_html}</table>
<p class="small">Best Mode 1 (₹2K fixed risk, the spec's primary sizing): <i>{label(best_m1)}</i>: net profit factor {R[best_m1]['pf_net']:.2f}, {rs(R[best_m1]['exp'])} per trade, max drawdown ₹{R[best_m1]['max_dd']:,}.</p></div>

<div class="tiles">
<div class="tile"><b>{p1['pf_gross']:.2f} → {p1['pf_net']:.2f}</b><span>Profit factor before → after costs (spec default: filters on, FIRST3, VWAP trail, ₹2K risk)</span></div>
<div class="tile"><b>₹{p1['exp']:,}</b><span>Average net profit per trade (≈ {p1['exp_R']:+.3f} R)</span></div>
<div class="tile"><b>₹{p1['costs']:,}</b><span>Costs + slippage paid, vs ₹{p1['total_gross']:,} gross profit</span></div>
<div class="tile"><b>₹{p1['max_dd']:,}</b><span>Max drawdown — {p1['dd_pct']:.0f}% of the ₹{p1['deployed']:,} margin used on a typical day</span></div>
<div class="tile"><b>{mpos} / {len(mon)}</b><span>Profitable months</span></div>
</div>

<h2>1. Every configuration</h2>
<p class="small">Pick filters, sizing and slippage; the table shows the 24 combinations of stock-selection mode × sector cap × exit. Stop = 0.40 × ADR (the spec default). Highlighted rows have net profit factor ≥ 1.10.</p>
<div class="ctl">
<span>Filters: <label><input type="radio" name="f" value="ON" checked> on (all five)</label><label><input type="radio" name="f" value="OFF"> off (repo defaults)</label></span>
<span>Sizing: <label><input type="radio" name="m" value="m1" checked> ₹2K fixed risk</label><label><input type="radio" name="m" value="m2"> ₹5L fixed notional</label></span>
<span>Slippage: <label><input type="radio" name="s" value="s0.0005" checked> 0.05% (base)</label><label><input type="radio" name="s" value="s0.001"> 0.10% (stress)</label></span></div>
<div class="scroll"><table id="master"></table></div>

<h2>2. Which filters help?</h2>
<p class="small">Each row removes one filter from the "all on" setup. Net figures at 0.05% slippage; "stress" at 0.10%.</p>
<h3>FIRST3, uncapped, breakeven + VWAP trail, ₹2K risk</h3>
<div class="scroll"><table><tr><th>Filters</th><th class="n">Trades</th><th class="n">Win</th><th class="n">Net / trade</th><th class="n">Net PF</th><th class="n">Stress net / trade</th><th class="n">Max DD</th></tr>{abl('FIRST3|uncap|k0.4|x2|m1')}</table></div>
<h3>SNAP_1000, uncapped, 2R bracket, ₹2K risk</h3>
<div class="scroll"><table><tr><th>Filters</th><th class="n">Trades</th><th class="n">Win</th><th class="n">Net / trade</th><th class="n">Net PF</th><th class="n">Stress net / trade</th><th class="n">Max DD</th></tr>{abl('SNAP_1000|uncap|k0.4|x1|m1')}</table></div>
<p>The <b>NIFTY regime gate</b> is the one filter that clearly matters: without it every version loses money. The <b>5-minute dwell</b> helps a little. The ADR cap, ADR floor and gap cap barely move the result.</p>
<h3>Stop size (k<sub>sl</sub> × ADR), filters on, ₹2K risk — net PF / net per trade</h3>
<div class="scroll"><table><tr><th>Mode</th><th>Exit</th><th class="n">0.35</th><th class="n">0.40</th><th class="n">0.50</th></tr>{ksens}</table></div>
<p class="small">Changing the stop doesn't rescue it; the 09:30 and 09:45 snapshots lose money at every stop size.</p>

<h2>3. Stability and tail risk</h2>
<h3>Net profit by year — filters on, FIRST3, uncapped, breakeven + VWAP trail, ₹2K risk</h3>
<div class="card">{bars}</div>
<p class="small">Good and bad years alternate with no trend: profitable in {sum(v > 0 for v in yr.values())} of {len(yr)} years and {mpos} of {len(mon)} months.
Worst day {rs(p1['worst_day'])} (the −₹6,000 kill switch caps new entries, not open losses); 1-in-20 trading days loses ₹{-p1['p95_day']:,} or more, 1-in-100 loses ₹{-p1['p99_day']:,}.
Stopped-out trades lose ₹{-p1['stop_loss_avg']:,} on average, so the ₹2,000 risk sizing holds (no slippage tail beyond it in 1-minute data).</p>
<h3>Same-sector crowding (filters on, 2R bracket)</h3>
<div class="scroll"><table><tr><th>Mode</th><th>Uncapped</th><th>Max 1 per sector</th></tr>{conc}</table></div>
<p class="small">Without the cap, about a quarter of trading days carry two positions in the same sector. Capping removes that but doesn't improve returns.</p>
<p>Shorts did better than longs: in the main configuration, bear trades averaged ₹+94 net and bull trades ₹−23.</p>

<h2>4. How it was tested</h2>
<ul>
<li><b>Data:</b> 1-minute OHLCV for 107 stocks in today's F&amp;O list (the ones in our Nifty-100 history) plus NIFTY 50, Jan 2015 – 8 Apr 2026. Missing minutes are filled flat at the last price with zero volume.</li>
<li><b>No lookahead:</b> ADR and average volume use the prior 20 completed sessions only. VWAP, intraday %, range position, ADR used, volume pace, alpha vs NIFTY and the sector average use bars completed up to the signal minute. Entry is the <i>next</i> bar's open. If a bar touches both stop and target, the stop counts first. The 15-minute VWAP trail acts only on completed 15-minute candles and exits at the next bar's open. Everything is squared off at the 15:15 open. Spot checks re-derived sampled signals from the raw CSVs and matched.</li>
<li><b>Volume U-curve:</b> the 26-point cumulative-volume curve (09:15–15:30, linear in between) was fitted on 2015 data; the backtest starts 2016, so it's prior information. Share of the day's volume by 09:30: {CURVE['cum_share'][1]:.1%}; by 12:00: {CURVE['cum_share'][11]:.1%}.</li>
<li><b>Survivorship: current-day snapshot, not point-in-time.</b> Stocks that left F&amp;O or the index (and never-listed alternatives) are missing, which usually flatters results. Recent listings join 20 sessions after listing.</li>
<li><b>Sectors:</b> 13 hand-made NSE-style groups (the repo's heatmap_manager.py wasn't available), each with at least two stocks so "other stocks in the sector" is defined.</li>
<li><b>Selection:</b> FIRST3 = first three stocks to qualify after 09:20 (no entries after 15:00). SNAP = rank all qualifiers by score at the 09:30, 09:45 or 10:00 close and take the top three. One trade per stock per day. Regime gate means flat-NIFTY days take no trades.</li>
<li><b>Sizing:</b> Mode 1 risks ₹2,000 per trade: notional = 2,000 ÷ (0.4 × ADR + 0.12%), capped at ₹5L. Mode 2 is always ₹5L notional. Margin = notional ÷ 5. Kill switch: no new entries once realised + open P&amp;L reaches −₹6,000.</li>
<li><b>Costs:</b> brokerage min(₹20, 0.03%) per order, statutory charges about 0.029% of notional, slippage 0.05% (base) or 0.10% (stress) round trip.</li>
<li><b>Limits:</b> prices are not split-adjusted (the gap cap screens those days); 1-minute bars can't show slippage inside a minute; the spec's own repo code wasn't available, so rules were implemented from the written spec.</li>
</ul>
<p class="small">Not SEBI-registered; research only, not advice.</p>
</div>
<script>
const KEYS={json.dumps(keep)};
const D={json.dumps(DATA, separators=(',', ':'))};
const MODES=["FIRST3","SNAP_0930","SNAP_0945","SNAP_1000"],EX={{x1:"2R bracket",x2:"Breakeven + VWAP trail",x3:"50/50 scale-out"}};
const rs=x=>(x<0?"−":"")+"₹"+Math.abs(Math.round(x)).toLocaleString("en-IN");
function draw(){{
  const f=document.querySelector('input[name=f]:checked').value,m=document.querySelector('input[name=m]:checked').value,s=document.querySelector('input[name=s]:checked').value;
  let h='<tr><th>Selection</th><th>Sector cap</th><th>Exit</th><th class="n">Trades</th><th class="n">No-trade days</th><th class="n">Win</th><th class="n">Avg win</th><th class="n">Avg loss</th><th class="n">Net / trade</th><th class="n">R</th><th class="n">PF gross</th><th class="n">PF net</th><th class="n">Max DD</th><th class="n">DD % margin</th><th class="n">Worst day</th><th class="n">Losing streak</th><th class="n">Margin / trade</th><th class="n">Costs paid</th><th class="n">Total net</th></tr>';
  for(const mo of MODES)for(const cap of ["uncap","cap"])for(const x of ["x1","x2","x3"]){{
    const v=D[`${{f}}|${{mo}}|${{cap}}|k0.4|${{x}}|${{m}}|${{s}}`];if(!v)continue;const r=Object.fromEntries(KEYS.map((k,i)=>[k,v[i]]));
    h+=`<tr class="${{r.pf_net>=1.1?'hl':''}}"><td>${{mo}}</td><td>${{cap==='cap'?'Max 1/sector':'None'}}</td><td>${{EX[x]}}</td><td class="n">${{r.trades.toLocaleString('en-IN')}}</td><td class="n">${{r.no_trade_days}}%</td><td class="n">${{r.win}}%</td><td class="n">${{rs(r.avg_win)}}</td><td class="n">${{rs(r.avg_loss)}}</td><td class="n ${{r.exp>0?'ok':'bad'}}">${{rs(r.exp)}}</td><td class="n">${{r.exp_R.toFixed(3)}}</td><td class="n">${{r.pf_gross.toFixed(2)}}</td><td class="n ${{r.pf_net>=1.25?'ok':r.pf_net<1?'bad':''}}">${{r.pf_net.toFixed(2)}}</td><td class="n">${{rs(r.max_dd)}}</td><td class="n">${{r.dd_pct}}%</td><td class="n">${{rs(r.worst_day)}}</td><td class="n">${{r.streak}}</td><td class="n">${{rs(r.margin)}}</td><td class="n">${{rs(r.costs)}}</td><td class="n ${{r.total_net>0?'ok':'bad'}}">${{rs(r.total_net)}}</td></tr>`;}}
  document.getElementById('master').innerHTML=h;}}
document.querySelectorAll('.ctl input').forEach(e=>e.addEventListener('change',draw));draw();
</script></body></html>"""
open("/home/claude/open-labs/momentum_report.html", "w").write(html)
print("best", best, R[best]["pf_net"], "| best m1", best_m1, R[best_m1]["pf_net"], "| size", len(html))
