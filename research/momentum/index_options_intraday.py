"""Intraday index-option trades on expiry sessions (claude_data export of thetrademarkk/india-index-options-1m).
Prices are last trades at fixed snapshots (px_0920 ... px_1515), so stops can only be tested on the 09:15 entry
(slX_hit_time columns). ATM = closest out-of-the-money strike to the 09:15 open (0-0.5% away).
Costs per unit: slippage (NIFTY 0.5 pt/side, BANKNIFTY & SENSEX 1.5 pt/side), STT 0.1% of sell premium,
exchange+SEBI+GST ~0.06% of premium both legs, ₹40 brokerage per round trip per lot.
"""
import pandas as pd, numpy as np, json
LOT = {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20}
SLIP = {"NIFTY": 0.5, "BANKNIFTY": 1.5, "SENSEX": 1.5}
out = {}


def cost(sym, buy_px, sell_px):
    return 2 * SLIP[sym] + 0.001 * sell_px + 0.0006 * (buy_px + sell_px) + 40 / LOT[sym]


for sym in LOT:
    S = pd.read_csv(f"/home/claude/open-labs/claude_data/{sym}_expiry_strikes.csv")
    E = pd.read_csv(f"/home/claude/open-labs/claude_data/{sym}_expiry_days.csv").set_index("session")
    S = S[(S.dist_pct >= 0) & (S.dist_pct <= 0.5)]
    atm = S.sort_values("dist_pct").groupby(["session", "type"]).head(1).set_index(["session", "type"])
    rows = []
    for sess in sorted(set(atm.index.get_level_values(0))):
        if (sess, "CE") not in atm.index or (sess, "PE") not in atm.index or sess not in E.index: continue
        ce, pe = atm.loc[(sess, "CE")], atm.loc[(sess, "PE")]
        gap = E.loc[sess, "gap_pct"]
        r = dict(session=sess, gap=gap, year=sess[:4])
        for leg, x in (("ce", ce), ("pe", pe)):
            for ex in ("px_1000", "px_1100", "px_1300", "px_1515"):
                a, b = x["px_0920"], x[ex]
                if pd.isna(a) or pd.isna(b) or a <= 0: continue
                tag = ex[3:]
                r[f"buy_{leg}_{tag}"] = (b - a) - cost(sym, a, b)
                r[f"sell_{leg}_{tag}"] = (a - b) - cost(sym, b, a)
            # 09:15 short with a fixed-point stop (stop timing known to the minute)
            m = x["entry_mid_0915"]
            for sl in (20, 30):
                t = x.get(f"sl{sl}_hit_time")
                hit = isinstance(t, str) and t <= "15:15"
                b = m + sl if hit else x["px_1515"]
                if not pd.isna(b): r[f"sell_{leg}_0915_sl{sl}"] = (m - b) - cost(sym, b, m)
            r[f"prem_{leg}"] = x["px_0920"]
        if "sell_ce_1515" in r and "sell_pe_1515" in r:
            r["straddle_1515"] = r["sell_ce_1515"] + r["sell_pe_1515"]
        rows.append(r)
    T = pd.DataFrame(rows)

    def st(col, mask=None):
        x = T[col] if mask is None else T.loc[mask, col]
        x = x.dropna() * LOT[sym]
        if len(x) < 5: return None
        eq = x.cumsum(); dd = float((eq.cummax() - eq).max())
        yrs = x.groupby(T.loc[x.index, "year"]).sum()
        return dict(n=len(x), win=round(100 * (x > 0).mean(), 1), avg=round(x.mean()), total=round(x.sum()),
                    worst=round(x.min()), max_dd=round(dd), yrs=f"{(yrs > 0).sum()}/{len(yrs)}",
                    prem=round(float(T.loc[x.index, "prem_ce" if "_ce" in col or col.startswith("str") else "prem_pe"].median()), 1))
    res = {}
    for col in ("buy_pe_1515", "buy_pe_1100", "buy_ce_1515", "buy_ce_1100", "sell_ce_1515", "sell_ce_1100",
                "sell_pe_1515", "straddle_1515", "sell_ce_0915_sl20", "sell_ce_0915_sl30", "sell_pe_0915_sl30"):
        if col in T: res[col] = st(col)
    for col in ("buy_pe_1515", "sell_ce_1515"):
        res[col + "|gapup"] = st(col, T.gap >= 0.3)
        res[col + "|gapdown"] = st(col, T.gap <= -0.3)
        res[col + "|flat"] = st(col, T.gap.abs() < 0.3)
    out[sym] = dict(sessions=len(T), first=T.session.min(), last=T.session.max(), lot=LOT[sym], res=res)

json.dump(out, open("/home/claude/mom/index_options.json", "w"), indent=1)
for sym, v in out.items():
    print(f"== {sym}: {v['sessions']} expiry sessions {v['first']}..{v['last']}, lot {v['lot']} (₹ per lot, after costs)")
    for k, r in v["res"].items():
        if r: print(f"  {k:24s} n{r['n']:4d} win {r['win']:5.1f}% avg ₹{r['avg']:6d} total ₹{r['total']:9d} worst ₹{r['worst']:7d} maxDD ₹{r['max_dd']:8d} yrs+ {r['yrs']} prem~{r['prem']}")
