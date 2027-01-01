"""Build fresh_check_report.html: independent re-check of every rule on fresh Yahoo data (1 Jan 2027)."""
import json
import pandas as pd

F = "/home/claude/fresh/"
P = json.load(open("/home/claude/ol/signals/priors.json"))
LT = pd.read_pickle(F + "long_trades.pkl"); LT = LT[LT.done]
LO = pd.read_pickle(F + "long_trades_old.pkl"); LO = LO[LO.done]
G5 = pd.read_pickle(F + "gf5.pkl"); G1 = pd.read_pickle(F + "gf1.pkl"); O1 = pd.read_pickle(F + "o1.pkl")
OLD_CLAIM_GF = {"win": 46.5, "avg": 0.21}   # 11-year file, 1% stop, cover 14:20 (gf_hist.csv.gz)


def st(x):
    return (len(x), round(100 * (x > 0).mean()), round(x.mean(), 2)) if len(x) else (0, None, None)


def cell(t, good=None):
    n, w, a = t
    if not n:
        return "<td class='n'>—</td><td class='n'></td><td class='n'></td>"
    cls = "" if good is None else ("ok" if a > 0 else "bad")
    return f"<td class='n'>{n}</td><td class='n'>{w}%</td><td class='n {cls}'>{a:+.2f}%</td>"


rows_code = ""
for r, lab in (("B4", "B4 · 52-week-high breakout, hold 63 days"), ("S9", "S9 · confirmed breakout, hold 63 days"),
               ("A2", "A2 · dip in uptrend, hold 21 days"), ("A5", "A5 · dip in uptrend, +5% / −10% / 21 days"),
               ("O2~", "O2 · falls with a weak market, sell next close")):
    k = r.rstrip("~"); p = P[k]
    a = LO[(LO.rule == r) & (LO.sig < "2025-01-01")].ret
    rows_code += (f"<tr><td>{lab}</td><td class='n'>{p['win']}%</td><td class='n'>{p['avg']:+.2f}%</td>"
                  f"{cell(st(a))}</tr>")

verdict = {"B4": ("Weak lately", "bad"), "S9": ("Too few trades", ""), "A2": ("Weaker", "bad"),
           "A5": ("Holds", "ok"), "O2~": ("Holds", "ok")}
rows_fresh = ""
for r, lab in (("B4", "B4"), ("S9", "S9"), ("A2", "A2"), ("A5", "A5"), ("O2~", "O2")):
    k = r.rstrip("~"); p = P[k]
    all_ = LT[LT.rule == r].ret; l12 = LT[(LT.rule == r) & (LT.sig >= "2026-01-01")].ret
    v, c = verdict[r]
    rows_fresh += (f"<tr><td><b>{lab}</b></td><td class='n'>{p['win']}% / {p['avg']:+.2f}%</td>{cell(st(all_), True)}"
                   f"{cell(st(l12), True)}<td class='{c}'><b>{v}</b></td></tr>")
gf14 = st(G5["s1.0_14:20"]); gf1 = st(G1["14:20"]); o1 = st(O1.ret)
rows_fresh += (f"<tr><td><b>9:20 short (GF)</b>, 5-min data, no volume filter</td><td class='n'>{OLD_CLAIM_GF['win']}% / +{OLD_CLAIM_GF['avg']:.2f}%</td>"
               f"{cell(gf14, True)}<td colspan=3 class='small'>Oct–Dec 2026 only (Yahoo keeps 60 days of 5-min bars)</td><td class='ok'><b>Holds</b></td></tr>"
               f"<tr><td><b>9:20 short (GF)</b>, 1-min data, full rule</td><td class='n'>{OLD_CLAIM_GF['win']}% / +{OLD_CLAIM_GF['avg']:.2f}%</td>"
               f"{cell(gf1, True)}<td colspan=3 class='small'>Nov–Dec 2026 (the Mac's saved files)</td><td class='ok'><b>Holds</b></td></tr>"
               f"<tr><td><b>O1</b> · up ≥5% at 15:00 on ≥3× volume, sell next open</td><td class='n'>{P['O1']['win']}% / {P['O1']['avg']:+.2f}%</td>"
               f"{cell(o1, True)}<td colspan=3 class='small'>Oct–Dec 2026, 5-min data (volume scaled, approximate)</td><td class='bad'><b>Doesn't hold</b></td></tr>")

years = ""
for r in ("B4", "A2", "S9"):
    g = LO[LO.rule == r]; y = g.groupby(g.sig.str[:4]).ret.mean()
    years += f"<tr><td><b>{r}</b></td>" + "".join(
        f"<td class='n {'ok' if v > 0 else 'bad'}'>{v:+.1f}%</td>" for v in y.values) + "</tr>"
yhead = "".join(f"<th class='n'>{y}</th>" for y in sorted(LO.sig.str[:4].unique()))

gf_rows = "".join(f"<tr><td>{lab}</td>{cell(st(G5[c]), True)}</tr>" for c, lab in (
    ("s1.0_10:20", "1% stop, cover 10:20"), ("s1.0_14:20", "1% stop, cover 14:20"), ("s1.0_15:15", "1% stop, cover 15:15"),
    ("s1.5_10:20", "1.5% stop, cover 10:20 (the board's rule until 30 Dec)"), ("s1.5_14:20", "1.5% stop, cover 14:20"),
    ("board", "Board's current rule (each stock's own cover time, 1% stop)")))
mo = G5.assign(m=G5.day.str[:7]).groupby("m")["s1.0_14:20"].agg(["count", "mean"])
mo_rows = "".join(f"<tr><td>{k}</td><td class='n'>{int(r['count'])}</td><td class='n {'ok' if r['mean'] > 0 else 'bad'}'>{r['mean']:+.2f}%</td></tr>" for k, r in mo.iterrows())

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fresh-data check of every rule (Jan 2027)</title>
<style>
:root{{--fg:#0b0b0b;--muted:#52514e;--bg:#f9f9f7;--panel:#fcfcfb;--line:rgba(11,11,11,.10);--ok:#1f8a4c;--bad:#d03b3b}}
@media (prefers-color-scheme: dark){{:root{{--fg:#ececea;--muted:#a9a8a3;--bg:#1a1a19;--panel:#232322;--line:rgba(255,255,255,.12);--ok:#4cc27e;--bad:#ef6b6b}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}.pg{{max-width:1050px;margin:0 auto;padding:20px 20px 60px}}
h1{{font-size:25px;margin:4px 0}}h2{{font-size:20px;margin:30px 0 6px}}.small,.muted{{color:var(--muted);font-size:13px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{color:var(--muted);font-weight:600}}.n{{text-align:right;white-space:nowrap}}.ok{{color:var(--ok)}}.bad{{color:var(--bad)}}.scroll{{overflow-x:auto}}
</style></head><body><div class="pg">
<h1>Fresh-data check of every rule</h1>
<p class="muted">1 Jan 2027. New data pulled from Yahoo by the Mac (daily bars Jan 2024 – Dec 2026, 5-minute bars Oct – Dec 2026) plus the Mac's saved 1-minute files, for the 111 large caps the board scans (≈ NIFTY 100). Every rule was re-written from scratch from the board's definitions, not copied from the old scripts. Returns are per trade, after costs.</p>

<div class="card"><b style="font-size:18px">Summary</b><ul>
<li><b>The old 11-year data is correct.</b> It matches Yahoo on 99.4% of 59,061 stock-days (2024 – Apr 2026) to within 1%; volumes match (ratio 1.00).</li>
<li><b>The old analysis was computed correctly.</b> The new code, run on the old data for 2016–2024, reproduces every claimed win rate and average within a few points.</li>
<li><b>Yahoo's recent daily bars had errors</b> (31 Dec missing for 32 stocks; 30 Dec closes matching no real price for 43). Fixed on the board today: those bars are now rebuilt from the Mac's minute files. The nine long-term calls made since 15 Dec were re-checked on the repaired data and are all valid.</li>
<li><b>What works on fresh data:</b> the 9:20 short (+0.31% / +0.34% a trade), O2 and A5.</li>
<li><b>What doesn't right now:</b> B4 (51% won, +0.05% over 87 trades; −2.9% in 2026), A2 (negative in 2026), O1 (44% won, −0.02%). S9 has too few trades to judge. B4 and A2 had bad stretches before (2018, 2022), so this may be the market, not a broken rule, but the live evidence is against them today.</li>
</ul></div>

<h2>1 · Is the old data right?</h2>
<div class="card"><ul>
<li><b>Old 11-year file vs Yahoo daily</b>, Jan 2024 – Apr 2026: close within 0.5% on 96.0% of stock-days, within 1% on 99.4% (median gap 0.11%, because the old file uses the last trade and Yahoo the official close). Volume ratio 1.00. One bad day: 18 Mar 2025, where 84 stocks disagree by more than 1%.</li>
<li><b>Yahoo's own problems:</b> its most recent daily bars can be wrong or missing (above); its first 5-minute bar of each day always shows zero volume; split/bonus adjustments differ between sources (BOSCHLTD, SIEMENS, TMPV, TRENT).</li>
</ul></div>

<h2>2 · Was the old analysis computed right?</h2>
<p class="muted">New code, old data, signals 2016–2024, compared with the figures the board has been using.</p>
<div class="scroll"><table><tr><th>Rule</th><th class="n">Claimed win</th><th class="n">Claimed avg</th><th class="n">New code: trades</th><th class="n">won</th><th class="n">avg</th></tr>{rows_code}</table></div>

<h2>3 · Which rules work on fresh data?</h2>
<p class="muted">Daily rules: signals Feb 2025 – Dec 2026 on fresh Yahoo data (finished trades only). “Last 12 months” = signals from Jan 2026.</p>
<div class="scroll"><table><tr><th>Rule</th><th class="n">Claimed won / avg</th><th class="n">Fresh: trades</th><th class="n">won</th><th class="n">avg</th><th class="n">Last 12m: trades</th><th class="n">won</th><th class="n">avg</th><th>Verdict</th></tr>{rows_fresh}</table></div>
<p class="small">The board logs a dip rule (A2/A5) again on each day the condition holds; counting only the first day of each dip: A2 59% won +1.8%, A5 76% won +1.9%.</p>

<h2>4 · Bad years are not new for the long-term rules</h2>
<p class="muted">Average per trade by signal year, new code on the old data. 2025–26 are partial (the old file ends Apr 2026, and 63-day trades need 3 more months); fresh data for 2026 is in section 3.</p>
<div class="scroll"><table><tr><th>Rule</th>{yhead}</tr>{years}</table></div>

<h2>5 · The 9:20 short in detail (5-minute data, Oct – Dec 2026)</h2>
<div class="scroll"><table><tr><th>Version</th><th class="n">Trades</th><th class="n">Won</th><th class="n">Avg</th></tr>{gf_rows}</table></div>
<div class="scroll" style="max-width:360px"><table><tr><th>Month</th><th class="n">Trades</th><th class="n">Avg (1% stop, 14:20)</th></tr>{mo_rows}</table></div>
<p class="small">Yahoo's first 5-minute bar has no volume, so this version skips the volume condition; the 1-minute version (Nov–Dec, full rule) gave {gf1[0]} trades, {gf1[1]}% won, {gf1[2]:+.2f}%. The 1% stop beat 1.5% here too. December was negative, matching the board's losing run.</p>

<h2>Limits</h2>
<div class="card"><ul>
<li>One to two years is short for 63-day rules: B4 has 87 finished trades, S9 only 15. Intraday checks cover 2–3 months.</li>
<li>O1 and the 5-minute 9:20 test use scaled or missing volume, so they are approximate.</li>
<li>The 9:20 fades (OFL/OFS) were not re-tested: they need 1-minute windows and fire too rarely for two months of data.</li>
</ul></div>
<p class="small">Scripts: research/fresh_check/ · data: signals/fresh/ (pulled by the Mac) · Not SEBI-registered; not advice.</p>
</div></body></html>"""
open("/home/claude/ol/fresh_check_report.html", "w").write(html)
print("ok")
