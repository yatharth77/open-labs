"""Build strangle_split_report.html from research/strangle_split_results.json (+ days csv)."""
import json, pandas as pd
R = pd.DataFrame(json.load(open("research/strangle_split_results.json")))
D = pd.read_csv("research/strangle_split_days.csv")
rs = lambda x: ("−" if x < 0 else "") + "₹" + f"{abs(int(round(x))):,}"
YS = ["09:20", "09:30", "09:45", "10:00", "10:30", "11:00", "12:00", "never"]

def summary_rows(sym, sl):
    out = ""
    for be in sorted(R.be.unique()):
        h = R[(R.sym == sym) & (R.sl == sl) & (R.be == be)]
        a = h[h.X == 100].iloc[0]; b = h[h.X == 0].sort_values("avg", ascending=False).iloc[0]
        m = h[(h.X == 50)].sort_values("avg", ascending=False).iloc[0]
        out += (f"<tr><td>{be:g}%</td><td class='n'>{a.n}</td><td class='n ok'>{rs(a.avg)}</td><td class='n'>{a.win}%</td><td class='n'>{rs(a.worst)}</td><td class='n'>{rs(a.max_dd)}</td>"
                f"<td class='n'>{rs(m.avg)} <span class='small'>(Y {m.Y})</span></td><td class='n'>{rs(b.avg)} <span class='small'>(Y {b.Y}, fills {b.fill_pct:.0f}%)</span></td>"
                f"<td class='n bad'>{rs(b.avg - a.avg)}</td></tr>")
    return out

def adverse(sym, be):
    d = D[(D.sym == sym) & (D.be == be) & (D.sl == "7") & (D.Y == "10:00")]; f = d.b_filled_legs > 0
    return f"{100*d[f].b_stop.mean():.0f}%", f"{100*d[~f].b_stop.mean():.0f}%", f"{100*f.mean():.0f}%"

sec = ""
for sym in ("NIFTY", "SENSEX"):
    s = R[R.sym == sym]; lot = {"NIFTY": 65, "SENSEX": 20}[sym]
    f1, f0, fr = adverse(sym, 2.5)
    sec += f"""<h2>{sym} <span class='small'>({s['first'].min()} – {s['last'].max()}, {int(s.n.max())} expiries)</span></h2>
<p>On days the limit at the 9:15 open <b>did</b> fill by 10:00 ({fr} of days, 2.5% break-even, 7-point stop), the limit part hit its stop-loss on <b>{f1}</b> of them, against <b>{f0}</b> on days it didn't fill.</p>"""
    for sl, lab in (("7", "7-point stop-loss (your rule)"), ("10", "10-point stop-loss"), ("15", "15-point stop-loss"), ("none", "No stop-loss (held to expiry)")):
        sec += f"""<h3>{lab}</h3><div class='scroll'><table><tr><th>Break-even</th><th class='n'>Expiries</th><th class='n'>All at 9:16<br>avg / expiry</th><th class='n'>Win</th><th class='n'>Worst day</th><th class='n'>Max drawdown</th>
<th class='n'>50 / 50 split<br>(best Y)</th><th class='n'>All as limit<br>(best Y)</th><th class='n'>Limit vs 9:16</th></tr>{summary_rows(sym, sl)}</table></div>"""

DATA = {f"{r.sym}|{r.sl}|{r.be:g}|{r.Y}|{r.X}": [r.avg, r.win, r.worst, r.max_dd, r.fill_pct] for r in R.itertuples()}
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Strangle: split entry (9:16 vs limit at the 9:15 open)</title>
<style>
:root{{--fg:#0b0b0b;--muted:#52514e;--bg:#f9f9f7;--panel:#fcfcfb;--line:rgba(11,11,11,.10);--ok:#1f8a4c;--bad:#d03b3b}}
@media (prefers-color-scheme: dark){{:root{{--fg:#ececea;--muted:#a9a8a3;--bg:#1a1a19;--panel:#232322;--line:rgba(255,255,255,.12);--ok:#4cc27e;--bad:#ef6b6b}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}.pg{{max-width:1100px;margin:0 auto;padding:20px 20px 60px}}
h1{{font-size:25px;margin:4px 0}}h2{{font-size:20px;margin:30px 0 6px}}h3{{font-size:15px;margin:16px 0 6px}}.small,.muted{{color:var(--muted);font-size:13px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}}.verdict{{border-left:5px solid var(--ok)}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{color:var(--muted);font-weight:600}}.n{{text-align:right;white-space:nowrap}}.ok{{color:var(--ok);font-weight:600}}.bad{{color:var(--bad);font-weight:600}}.scroll{{overflow-x:auto}}
select{{font:inherit;padding:3px 6px;margin-right:10px}}td.best{{outline:2px solid var(--ok);outline-offset:-2px}}
</style></head><body><div class="pg">
<h1>Short strangle: sell everything at 9:16, or split it?</h1>
<p class="muted">Expiry days, NIFTY 2021–26 and SENSEX 2023–26, 1-minute option data. Strikes picked like the Strangle backtest tab: CE and PE whose break-evens (strike ± total premium) sit 1–3% from the 09:15 index open. Qty 420, ₹80 charges per strangle (+₹40 when the second part trades).</p>
<div class="card verdict"><b style="font-size:20px;color:var(--ok)">Answer: X = 100%. Sell everything at 9:16.</b>
<ul>
<li><b>The split never helped.</b> For every index, break-even (1–3%), stop-loss and time Y, putting part of the quantity on a limit at the 9:15 open earned <b>less</b> on average than selling it all at 9:16.</li>
<li><b>Profit is a straight blend of the two parts,</b> so the best X is always 0% or 100%. Since the limit part is always worse, it's 100%. The split doesn't buy much safety either: in a handful of cases (mostly SENSEX at 2% with a 10-point stop) it trims the worst drawdown by 10–20%, but it gives up 20–35% of the profit to do it.</li>
<li><b>Why the limit loses — 1:</b> it fills only about half the time (45–75% of legs depending on Y). The rest are sold at time Y, after the premium has already decayed.</li>
<li><b>Why the limit loses — 2 (the big one):</b> the option only climbs back to its 9:15 open when the index moves <i>towards</i> that strike. So on SENSEX the limit fills mostly on the days that turn into stop-losses: at 2.5%, the limit part stopped out on 26% of fill days against 5% of no-fill days. On NIFTY this effect is small (6% vs 5%), and the loss comes mainly from reason 1.</li>
<li><b>If you must use a limit anyway,</b> the least-bad fallback time is <b>about 10:00</b> (best Y in most rows), but it still trails the plain 9:16 entry.</li>
</ul></div>
{sec}
<h2>Explore every X and Y</h2>
<p class="small">Average ₹ per expiry. X = % of the quantity sold at 9:16; the rest is a limit at the 9:15 open, sold at market at Y if not filled ("never" = cancel). Green box = best cell. Hover for win rate, worst day, drawdown and fill rate.</p>
<div><select id="s"><option>NIFTY</option><option>SENSEX</option></select><select id="l"><option value="7">7-pt stop</option><option value="10">10-pt stop</option><option value="15">15-pt stop</option><option value="none">No stop</option></select>
<select id="b"><option>1</option><option>1.5</option><option selected>2</option><option>2.5</option><option>3</option></select></div>
<div class="scroll"><table id="grid"></table></div>
<h2>How it was tested</h2>
<ul class="small">
<li>Data: Hugging Face <i>thetrademarkk/india-index-options-1m</i> (1-minute index and option candles), run on GitHub's servers with <code>research/strangle_split.py</code>.</li>
<li>Part A sells at the 9:16 candle's open. Part B places a sell limit at the 9:15 candle's open; it fills in the first minute from 9:16 whose high trades above it, before Y. Otherwise it sells at Y's open, or is cancelled for "never".</li>
<li>Stop-loss: N points above each part's own entry, checked on every minute's high, including the fill minute (conservative). When one leg stops, the other leg of that part is bought back at that minute's close. Otherwise legs are held to expiry and settled on intrinsic value against the index's last-30-minute average.</li>
<li>Limits: 1-minute bars can't show the order of moves inside a minute; real fills may differ slightly. Charges are a flat estimate.</li>
</ul>
<p class="small">Not SEBI-registered; research only, not advice. Short options can lose far more than the premium collected.</p>
</div>
<script>
const D={json.dumps(DATA, separators=(',', ':'))}, YS={json.dumps(YS)}, XS=[0,25,50,75,100];
const rs=x=>(x<0?"−":"")+"₹"+Math.abs(Math.round(x)).toLocaleString("en-IN");
function draw(){{const s=document.getElementById('s').value,l=document.getElementById('l').value,b=document.getElementById('b').value;
 let best=-1e18;for(const y of YS)for(const x of XS){{const v=D[`${{s}}|${{l}}|${{b}}|${{y}}|${{x}}`];if(v&&v[0]>best)best=v[0];}}
 let h='<tr><th>Y \\\\ X</th>'+XS.map(x=>`<th class="n">X = ${{x}}%</th>`).join('')+'</tr>';
 for(const y of YS){{h+=`<tr><td>${{y}}</td>`+XS.map(x=>{{const v=D[`${{s}}|${{l}}|${{b}}|${{y}}|${{x}}`];if(!v)return '<td></td>';
  return `<td class="n ${{v[0]===best?'best':''}} ${{v[0]<0?'bad':''}}" title="win ${{v[1]}}% · worst ${{rs(v[2])}} · max drawdown ${{rs(v[3])}} · limit filled ${{v[4]}}% of legs">${{rs(v[0])}}</td>`}}).join('')+'</tr>';}}
 document.getElementById('grid').innerHTML=h;}}
['s','l','b'].forEach(i=>document.getElementById(i).addEventListener('change',draw));draw();
</script></body></html>"""
open("strangle_split_report.html", "w").write(html)
print(len(html))
