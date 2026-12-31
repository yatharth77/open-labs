"""Build straddle_vwap_report.html from research/straddle_vwap_results.json and straddle_vwap_days.csv."""
import json
import pandas as pd

R = json.load(open("research/straddle_vwap_results.json"))
S = pd.DataFrame(R["summary"])
V = pd.DataFrame(R["variants"])
D = pd.read_csv("research/straddle_vwap_days.csv")
LOT = R["lots"]
SYMS = ["NIFTY", "BANKNIFTY", "SENSEX"]
D["gross_rs"] = D.gross_pts * D.sym.map(LOT)
rs = lambda x: ("−" if x < 0 else "") + "₹" + f"{abs(int(round(x))):,}"
cls = lambda x: "ok" if x > 0 else "bad"


def row(sym, period, variant):
    r = S[(S.sym == sym) & (S.period == period) & (S.variant == variant)]
    return None if r.empty else r.iloc[0]


main = ""
for sym in SYMS:
    for lab, var in (("VWAP rule (your strategy)", "VWAP rule"), ("Plain short straddle 9:20 → 15:15", "Plain short 09:20-15:15")):
        a, p = row(sym, "all", var), row(sym, "post_nov2024", var)
        if a is None:
            continue
        tw = f"{a.trade_win}%" if pd.notna(a.trade_win) else "—"
        main += (f"<tr><td><b>{sym}</b></td><td>{lab}</td><td class='n'>{a.days}</td><td class='n'>{a.trades_per_day:g}</td>"
                 f"<td class='n'>{tw}</td><td class='n'>{a.day_win}%</td><td class='n {cls(a.avg)}'>{rs(a.avg)}</td>"
                 f"<td class='n {cls(p.avg)}'>{rs(p.avg)}</td><td class='n'>{rs(a.worst)}</td><td class='n'>{rs(a.max_dd)}</td>"
                 f"<td class='n'>{a.yrs_pos}</td></tr>")

money = ""
for sym in SYMS:
    g = D[D.sym == sym]
    gross, net = g.gross_rs.mean(), g.net.mean()
    money += (f"<tr><td><b>{sym}</b></td><td class='n'>{LOT[sym]}</td><td class='n'>{g.trades.mean():.1f}</td>"
              f"<td class='n'>{g.prem920.median():,.0f}</td><td class='n {cls(gross)}'>{rs(gross)}</td>"
              f"<td class='n bad'>{rs(-(gross - net))}</td><td class='n {cls(net)}'>{rs(net)}</td></tr>")

fixes = ""
order = ["VWAP rule, 1% buffer", "VWAP rule, 2% buffer", "VWAP rule, 3% buffer", "VWAP rule, first trade only",
         "First trade only, 2% buffer", "VWAP rule on 15-min candles", "15-min candles, 2% buffer"]
for lab in order:
    cells = ""
    for sym in SYMS:
        a = V[(V.sym == sym) & (V.period == "all") & (V.variant == lab)]
        p = V[(V.sym == sym) & (V.period == "post_nov2024") & (V.variant == lab)]
        if a.empty:
            cells += "<td></td><td></td>"; continue
        a, p = a.iloc[0], p.iloc[0]
        cells += (f"<td class='n {cls(a.avg)}'>{rs(a.avg)} <span class='small'>{a.trades_per_day:g}/day · {a.yrs_pos} yrs</span></td>"
                  f"<td class='n {cls(p.avg)}'>{rs(p.avg)}</td>")
    fixes += f"<tr><td>{lab}</td>{cells}</tr>"

dte = ""
for sym in SYMS:
    for b in ("dte0", "dte1", "dte2", "dte3+"):
        a, p = row(sym, b, "VWAP rule"), row(sym, b, "Plain short 09:20-15:15")
        if a is None:
            continue
        name = {"dte0": "Expiry day", "dte1": "1 day before", "dte2": "2 days before", "dte3+": "3+ days before"}[b]
        dte += (f"<tr><td><b>{sym}</b></td><td>{name}</td><td class='n'>{a.days}</td><td class='n {cls(a.avg)}'>{rs(a.avg)}</td>"
                f"<td class='n'>{a.day_win}%</td><td class='n {cls(p.avg)}'>{rs(p.avg)}</td><td class='n'>{rs(p.worst)}</td></tr>")

years = sorted({y for r in S.itertuples() if r.period == "all" for y in r.by_year})
yr = ""
for sym in SYMS:
    for var, lab in (("VWAP rule", "VWAP rule"), ("Plain short 09:20-15:15", "Plain short")):
        a = row(sym, "all", var)
        if a is None:
            continue
        yr += f"<tr><td><b>{sym}</b></td><td>{lab}</td>" + "".join(
            f"<td class='n {cls(a.by_year[y])}'>{rs(a.by_year[y])}</td>" if y in a.by_year else "<td></td>" for y in years) + "</tr>"

curves = []
for sym in SYMS:
    g = D[D.sym == sym].sort_values("date")
    curves.append(dict(name=f"{sym} · VWAP rule", x=g.date.tolist(), y=g.net.cumsum().round().tolist()))
    curves.append(dict(name=f"{sym} · plain short", x=g.date.tolist(), y=g.base.cumsum().round().tolist(), dash="dot"))

n = row("NIFTY", "all", "VWAP rule"); nb = row("NIFTY", "all", "Plain short 09:20-15:15")
gN = D[D.sym == "NIFTY"]
first, last = D.date.min(), D.date.max()

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Straddle on VWAP (combined CE+PE 5-min chart)</title>
<style>
:root{{--fg:#0b0b0b;--muted:#52514e;--bg:#f9f9f7;--panel:#fcfcfb;--line:rgba(11,11,11,.10);--ok:#1f8a4c;--bad:#d03b3b}}
@media (prefers-color-scheme: dark){{:root{{--fg:#ececea;--muted:#a9a8a3;--bg:#1a1a19;--panel:#232322;--line:rgba(255,255,255,.12);--ok:#4cc27e;--bad:#ef6b6b}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}.pg{{max-width:1100px;margin:0 auto;padding:20px 20px 60px}}
h1{{font-size:25px;margin:4px 0}}h2{{font-size:20px;margin:30px 0 6px}}.small,.muted{{color:var(--muted);font-size:13px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}}.verdict{{border-left:5px solid var(--bad)}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{color:var(--muted);font-weight:600}}.n{{text-align:right;white-space:nowrap}}.ok{{color:var(--ok);font-weight:600}}.bad{{color:var(--bad);font-weight:600}}.scroll{{overflow-x:auto}}
</style></head><body><div class="pg">
<h1>Short ATM straddle on VWAP of the combined premium chart</h1>
<p class="muted">Every trading day, nearest weekly expiry, 1-minute option data built into 5-minute candles. NIFTY and BANKNIFTY {first[:7]} – {last[:7]}, SENSEX from Aug 2023. One lot at today's sizes (NIFTY {LOT['NIFTY']}, BANKNIFTY {LOT['BANKNIFTY']}, SENSEX {LOT['SENSEX']}). All ₹ figures are per lot, after costs.</p>

<div class="card verdict"><b style="font-size:20px;color:var(--bad)">Verdict: KILL. The VWAP rule loses money on every index, in almost every year.</b>
<ul>
<li><b>NIFTY: {rs(n.avg)} a day on average</b> ({n.days:,} days, {n.trades_per_day:g} trades a day, only {n.trade_win}% of trades won after costs). Profitable in {n.yrs_pos} years. Over the whole test that adds up to {rs(n.total)} per lot.</li>
<li><b>Before costs it is slightly positive</b> (NIFTY about {rs(gN.gross_rs.mean())} a day), but the premium keeps crossing VWAP, so it trades {n.trades_per_day:g} times a day. Four orders per round trip plus slippage cost about {rs(gN.gross_rs.mean() - gN.net.mean())} a day, about 4× what the signal earns.</li>
<li><b>Fewer trades don't rescue it.</b> A 1–3% buffer around VWAP, one trade a day, or 15-minute candles cut the losses but stay around break-even or below, with no year-to-year consistency.</li>
<li><b>What VWAP does do: it cuts the worst days.</b> NIFTY's worst day is {rs(n.worst)} with the rule vs {rs(nb.worst)} for a plain short straddle held all day, because the exit triggers on a spike. But the plain short is itself only about break-even ({rs(nb.avg)} a day), so neither is a strategy on its own.</li>
</ul></div>

<h2>The rules tested</h2>
<div class="card"><ul>
<li><b>Strike:</b> ATM = the strike nearest the index's 9:15 open, kept all day so the combined chart is one continuous series.</li>
<li><b>Combined 5-minute candle:</b> open, high, low and close = CE + PE for each; volume = CE + PE. <b>VWAP</b> from 9:15 on (high + low + close) / 3. Volume was present on {100 * R['vol_ok_share']:.1f}% of days.</li>
<li><b>Signals at every 5-minute close:</b> close below VWAP → sell the straddle; close above VWAP → buy it back. Orders fill at the <b>next candle's open</b>, so the backtest never uses a price it couldn't have seen. Re-entries are allowed all day. Everything is closed at <b>15:15</b>; no new entry on the 15:10 candle.</li>
<li><b>Costs per round trip:</b> slippage on each leg each side (NIFTY 0.5 pt, BANKNIFTY/SENSEX 1.5 pt), STT 0.1% of the sell premium, exchange + SEBI + GST ≈ 0.06% of premium both ways, ₹80 brokerage (4 orders).</li>
</ul></div>

<h2>Results per lot</h2>
<div class="scroll"><table><tr><th>Index</th><th>Strategy</th><th class="n">Days</th><th class="n">Trades / day</th><th class="n">Trades won</th><th class="n">Days won</th>
<th class="n">Avg / day</th><th class="n">Avg / day<br>since Nov 2024</th><th class="n">Worst day</th><th class="n">Max drawdown</th><th class="n">Years profitable</th></tr>{main}</table></div>
<p class="small">Since 20 Nov 2024 each exchange has one weekly expiry and BANKNIFTY is monthly-only, so those numbers are the closest to what is tradable now. A short straddle needs roughly ₹2 lakh margin per lot (approximate).</p>

<h2>Where the money goes</h2>
<div class="scroll"><table><tr><th>Index</th><th class="n">Lot</th><th class="n">Trades / day</th><th class="n">Median straddle at 9:20 (pts)</th><th class="n">Before costs / day</th><th class="n">Costs / day</th><th class="n">After costs / day</th></tr>{money}</table></div>

<h2>Can it be fixed with fewer trades?</h2>
<p class="muted">Buffer: sell only when the close is that far <i>below</i> VWAP, buy back only when that far <i>above</i>. First trade only: one entry a day.</p>
<div class="scroll"><table><tr><th>Variant</th><th class="n">NIFTY</th><th class="n">since Nov 2024</th><th class="n">BANKNIFTY</th><th class="n">since Nov 2024</th><th class="n">SENSEX</th><th class="n">since Nov 2024</th></tr>{fixes}</table></div>

<h2>By days to expiry</h2>
<div class="scroll"><table><tr><th>Index</th><th>Day</th><th class="n">Days</th><th class="n">VWAP rule / day</th><th class="n">Days won</th><th class="n">Plain short / day</th><th class="n">Plain short worst day</th></tr>{dte}</table></div>

<h2>By year (total ₹ per lot)</h2>
<div class="scroll"><table><tr><th>Index</th><th>Strategy</th>{''.join(f'<th class="n">{y}</th>' for y in years)}</tr>{yr}</table></div>

<h2>Cumulative P&amp;L per lot</h2>
<div id="eq" style="height:420px"></div>

<h2>Caveats</h2>
<div class="card"><ul>
<li>The exit only checks 5-minute closes. Inside a candle the straddle can spike far above VWAP before the exit fires; that's in the results, but a live trader may also get worse fills on fast moves.</li>
<li>Historical option prices are traded prices, not bid/ask quotes. The slippage figures above are the estimate for that gap; the 2× slippage run is even worse.</li>
<li>Today's lot sizes are used for every year so the years compare; actual lots were different in the past.</li>
</ul></div>
<p class="small">Script: research/straddle_vwap.py · data: Hugging Face thetrademarkk/india-index-options-1m · Not SEBI-registered; not advice.</p>
</div>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script>
const C = {json.dumps(curves)};
const col = ["#2a6fdb", "#2a6fdb", "#d07a12", "#d07a12", "#1f8a4c", "#1f8a4c"];
const dark = matchMedia("(prefers-color-scheme: dark)").matches;
Plotly.newPlot("eq", C.map((c, i) => ({{x: c.x, y: c.y, name: c.name, type: "scatter", mode: "lines",
  line: {{width: 2, color: col[i], dash: c.dash || "solid"}}, hovertemplate: "%{{x}}<br>₹%{{y:,.0f}}<extra>" + c.name + "</extra>"}})),
  {{margin: {{l: 70, r: 10, t: 10, b: 40}}, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
   font: {{color: dark ? "#ececea" : "#0b0b0b"}}, yaxis: {{title: "₹ per lot", gridcolor: dark ? "#333" : "#e6e6e3", zerolinecolor: dark ? "#666" : "#999"}},
   xaxis: {{gridcolor: "rgba(0,0,0,0)"}}, legend: {{orientation: "h", y: -0.15}}, hovermode: "x unified"}},
  {{displaylogo: false, responsive: true}});
</script></body></html>"""
open("straddle_vwap_report.html", "w").write(html)
print("wrote straddle_vwap_report.html")
