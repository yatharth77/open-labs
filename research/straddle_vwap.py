"""Short ATM straddle traded on VWAP of the combined (CE + PE) 5-minute chart, every trading day, one lot.

Rules (user's spec, 31 Dec 2026):
  * Each day: ATM strike = the strike nearest the index's 09:15 open, nearest weekly expiry (BANKNIFTY: nearest
    expiry, monthly-only after Nov 2024). Strike stays fixed all day so the combined chart is continuous.
  * Combined 5-minute candle = CE + PE: open = Oce + Ope, high = Hce + Hpe, low = Lce + Lpe, close = Cce + Cpe,
    volume = Vce + Vpe. VWAP anchored at 09:15 on typical price (H + L + C) / 3.
  * At each 5-minute close: flat and close < VWAP -> SELL the straddle; short and close > VWAP -> BUY it back.
    Orders fill at the next candle's open (no look-ahead). Many trades a day are allowed. Everything is closed
    at 15:15. No new entry on the 15:10 candle (it would be closed 5 minutes later anyway).
Variants:  'close' = fill at the signal candle's own close (optimistic);  'base' = plain short straddle sold at
           09:20 and bought back at 15:15 with no VWAP rule (does VWAP add anything?).
Costs per round trip per lot: slippage per leg per side (NIFTY 0.5 pt, BANKNIFTY/SENSEX 1.5 pt), STT 0.1% of the
  sell premium, exchange + SEBI + GST ~0.06% of premium on both sides, Rs 20 brokerage x 4 orders = Rs 80.
Lots (current): NIFTY 65, BANKNIFTY 30, SENSEX 20, applied to all years so results compare.
Writes research/straddle_vwap_days.csv (one row per index-day) and research/straddle_vwap_results.json.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from options_lab import list_files, fetch, load_index, norm_opt, FIRST_TOD, CLOSE_TOD

SYMS = ["NIFTY", "BANKNIFTY", "SENSEX"]
LOT = {"NIFTY": 65, "BANKNIFTY": 30, "SENSEX": 20}
SLIP = {"NIFTY": 0.5, "BANKNIFTY": 1.5, "SENSEX": 1.5}
BROK, STT, CHG = 80.0, 0.001, 0.0006
EXIT_TOD = 15 * 60 + 15
OUT = Path(__file__).resolve().parent
M = np.arange(FIRST_TOD, CLOSE_TOD)            # 375 minutes, 09:15 .. 15:29


def leg_bars(g):
    x = g.groupby("tod").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                             close=("close", "last"), volume=("volume", "sum")).reindex(M)
    x["close"] = x.close.ffill()
    x["open"] = x.open.fillna(x.close.shift(1)).fillna(x.close)
    x["high"] = x.high.fillna(x[["open", "close"]].max(axis=1))
    x["low"] = x.low.fillna(x[["open", "close"]].min(axis=1))
    x["volume"] = x.volume.fillna(0)
    return x


def cost_pts(entry, exit_, slip):
    """per-unit costs of one round trip (both legs), excluding the fixed Rs 80 brokerage"""
    return 4 * slip + STT * entry + CHG * (entry + exit_)


def simulate(o1, c5, vw5, ends, slip, fill="next", buf=0.0, maxn=99, tf=5):
    """o1: combined 1-minute open by tod; c5/vw5: candle close / VWAP; ends: candle end tod.
    buf: enter only below VWAP*(1-buf), exit only above VWAP*(1+buf). maxn: max entries a day.
    -> list of (entry, exit) combined premiums"""
    trades, pos, e, n = [], False, 0.0, 0
    for k, t in enumerate(ends):
        if t >= EXIT_TOD:
            if pos:
                trades.append((e, o1[EXIT_TOD] if fill == "next" else c5[k - 1])); pos = False
            break
        px = o1[t] if fill == "next" else c5[k]
        if not pos and n < maxn and c5[k] < vw5[k] * (1 - buf) and t < EXIT_TOD - tf:
            pos, e, n = True, px, n + 1
        elif pos and c5[k] > vw5[k] * (1 + buf):
            trades.append((e, px)); pos = False
    if pos:
        trades.append((e, o1[EXIT_TOD]))
    return trades


VARIANTS = {5: [("b1", 0.01, 99), ("b2", 0.02, 99), ("b3", 0.03, 99), ("one", 0.0, 1), ("one_b2", 0.02, 1)],
            15: [("m15", 0.0, 99), ("m15_b2", 0.02, 99)]}


def candles(cb, ce, pe, tf):
    """combined candles of tf minutes -> (close, VWAP, end tod)"""
    grp = (cb.index - FIRST_TOD) // tf
    cl = cb.close.groupby(grp).last()
    h = ce.high.groupby(grp).max() + pe.high.groupby(grp).max()
    lo = ce.low.groupby(grp).min() + pe.low.groupby(grp).min()
    v = cb.volume.groupby(grp).sum().values
    w = v if (v.sum() > 0 and (v > 0).mean() > 0.8) else np.ones_like(v)
    vw = np.cumsum(((h + lo + cl) / 3).values * w) / np.maximum(np.cumsum(w), 1e-9)
    return cl.values, vw, FIRST_TOD + tf * (cl.index.values + 1)


def process(sym, exp, prev, path, spot):
    opt = norm_opt(pd.read_parquet(path))
    sdays = sorted(spot.day.unique())
    sess = [d for d in sdays if prev < d <= exp]           # sessions on which this contract was the nearest expiry
    if not sess:
        return []
    rows = []
    for d in sess:
        dte = len([x for x in sess if x > d])
        sp = spot[(spot.day == d) & (spot.tod >= FIRST_TOD)]
        o = opt[(opt.day == d) & (opt.tod >= FIRST_TOD) & (opt.tod < CLOSE_TOD)]
        if sp.empty or o.empty or sp.tod.iloc[0] != FIRST_TOD:
            continue
        S = float(sp.open.iloc[0])
        first = o[o.tod <= FIRST_TOD + 4]
        both = set(first[first.option_type == "CE"].strike) & set(first[first.option_type == "PE"].strike)
        if not both:
            continue
        K = min(both, key=lambda k: (abs(k - S), k))
        if abs(K - S) / S > 0.01:
            continue
        ce = leg_bars(o[(o.strike == K) & (o.option_type == "CE")])
        pe = leg_bars(o[(o.strike == K) & (o.option_type == "PE")])
        cb = ce[["open", "high", "low", "close", "volume"]] + pe[["open", "high", "low", "close", "volume"]]
        if cb.close.isna().any():
            continue
        lot, slip = LOT[sym], SLIP[sym]
        o1 = dict(zip(cb.index, cb.open.values))
        extra = {}
        for tf in (5, 15):
            cl, vwx, en = candles(cb, ce, pe, tf)
            for name, buf, mx in VARIANTS[tf]:
                tr = simulate(o1, cl, vwx, en, slip, "next", buf, mx, tf)
                extra[f"net_{name}"] = round(sum((e - x - cost_pts(e, x, slip)) * lot - BROK for e, x in tr), 1)
                extra[f"tr_{name}"] = len(tr)
                extra[f"gross_{name}"] = round(sum(e - x for e, x in tr) * lot, 1)
        grp = (cb.index - FIRST_TOD) // 5
        c5 = cb.groupby(grp).agg(open=("open", "first"), high=("high", "sum"), low=("low", "sum"),
                                 close=("close", "last"), volume=("volume", "sum"))
        # 5-minute high/low of the combined chart = 5-min high of CE + 5-min high of PE (as specified)
        h5 = ce.high.groupby(grp).max() + pe.high.groupby(grp).max()
        l5 = ce.low.groupby(grp).min() + pe.low.groupby(grp).min()
        tp = (h5 + l5 + c5.close) / 3
        v = c5.volume.values
        vol_ok = v.sum() > 0 and (v > 0).mean() > 0.8
        w = v if vol_ok else np.ones_like(v)                # no volume in the data -> time-weighted average
        vw = np.cumsum(tp.values * w) / np.maximum(np.cumsum(w), 1e-9)
        ends = FIRST_TOD + 5 * (c5.index.values + 1)
        cl5 = c5.close.values
        out = {}
        for name, fill in (("main", "next"), ("close", "close")):
            tr = simulate(o1, cl5, vw, ends, slip, fill)
            gross = sum(e - x for e, x in tr)
            net = sum((e - x - cost_pts(e, x, slip)) * lot - BROK for e, x in tr)
            net2 = sum((e - x - cost_pts(e, x, 2 * slip)) * lot - BROK for e, x in tr)
            out[name] = (tr, gross, net, net2)
        tr, gross, net, net2 = out["main"]
        be, bx = o1[FIRST_TOD + 5], o1[EXIT_TOD]
        base = (be - bx - cost_pts(be, bx, slip)) * lot - BROK
        rows.append(dict(sym=sym, date=pd.Timestamp(d).date().isoformat(), expiry=pd.Timestamp(exp).date().isoformat(),
                         dte=dte, spot=round(S, 2), strike=K, prem920=round(be, 2), trades=len(tr),
                         won=sum(1 for e, x in tr if e - x - cost_pts(e, x, slip) - BROK / lot > 0),
                         gross_pts=round(gross, 2), net=round(net, 1), net_slip2=round(net2, 1),
                         net_close=round(out["close"][2], 1), base=round(base, 1),
                         vol_ok=bool(vol_ok), day_range_pts=round(float(cb.close.max() - cb.close.min()), 2), **extra))
    return rows


def max_dd(x):
    eq = np.cumsum(x)
    return float((np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq).max()) if len(x) else 0.0


def streak(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v < 0 else 0; best = max(best, cur)
    return best


def summarise(g, col):
    x = g[col].values
    yrs = g.groupby(g.date.str[:4])[col].sum()
    return dict(days=len(g), trades=int(g.trades.sum()) if col != "base" else len(g),
                trades_per_day=round(g.trades.mean(), 2) if col != "base" else 1.0,
                trade_win=round(100 * g.won.sum() / max(1, g.trades.sum()), 1) if col == "net" else None,
                day_win=round(100 * (x > 0).mean(), 1), avg=round(x.mean()), median=round(float(np.median(x))),
                total=round(x.sum()), worst=round(x.min()), best=round(x.max()), p5=round(float(np.percentile(x, 5))),
                max_dd=round(max_dd(x)), lose_streak=streak(x), yrs_pos=f"{(yrs > 0).sum()}/{len(yrs)}",
                by_year={k: round(v) for k, v in yrs.items()}, first=g.date.min(), last=g.date.max())


if __name__ == "__main__":
    files = list_files(None)
    rows = []
    for sym in SYMS:
        spot = load_index(sym, files, None)
        if spot is None:
            print(sym, "no index file"); continue
        ef = {}
        for f in files:
            if f.startswith(f"options/{sym}/"):
                try: ef[pd.Timestamp(Path(f).stem)] = f
                except Exception: pass
        exps = sorted(ef)
        prev = {e: (exps[i - 1] if i else e - pd.Timedelta(days=7)) for i, e in enumerate(exps)}
        print(sym, len(exps), "expiries", flush=True)
        with ThreadPoolExecutor(6) as ex:
            futs = {ex.submit(fetch, ef[e], None): e for e in exps}
            for n, fu in enumerate(as_completed(futs), 1):
                e = futs[fu]
                try: rows += process(sym, e, prev[e], fu.result(), spot)
                except Exception as err: print("  !", sym, e.date(), err)
                if n % 50 == 0: print(f"  {n}/{len(exps)}", flush=True)
    R = pd.DataFrame(rows).sort_values(["sym", "date"])
    R.to_csv(OUT / "straddle_vwap_days.csv", index=False)
    res = {"generated": pd.Timestamp.now().isoformat(timespec="minutes"), "lots": LOT, "slip": SLIP, "summary": []}
    for sym, g in R.groupby("sym"):
        for period, gg in (("all", g), ("post_nov2024", g[g.date >= "2024-11-20"]), ("2025_26", g[g.date >= "2025-01-01"])):
            if gg.empty: continue
            for col, label in (("net", "VWAP rule"), ("net_slip2", "VWAP rule, 2x slippage"),
                               ("net_close", "VWAP rule, fill at signal close"), ("base", "Plain short 09:20-15:15")):
                res["summary"].append(dict(sym=sym, period=period, variant=label, **summarise(gg, col)))
        for dte_b, gg in g.assign(b=g.dte.clip(upper=3)).groupby("b"):
            res["summary"].append(dict(sym=sym, period=f"dte{int(dte_b)}{'+' if dte_b == 3 else ''}", variant="VWAP rule",
                                       **summarise(gg, "net")))
            res["summary"].append(dict(sym=sym, period=f"dte{int(dte_b)}{'+' if dte_b == 3 else ''}",
                                       variant="Plain short 09:20-15:15", **summarise(gg, "base")))
    vlab = {"b1": "VWAP rule, 1% buffer", "b2": "VWAP rule, 2% buffer", "b3": "VWAP rule, 3% buffer",
            "one": "VWAP rule, first trade only", "one_b2": "First trade only, 2% buffer",
            "m15": "VWAP rule on 15-min candles", "m15_b2": "15-min candles, 2% buffer"}
    res["variants"] = []
    for sym, g in R.groupby("sym"):
        for period, gg in (("all", g), ("post_nov2024", g[g.date >= "2024-11-20"])):
            for k, lab in vlab.items():
                x = gg[f"net_{k}"]; yrs = x.groupby(gg.date.str[:4]).sum()
                res["variants"].append(dict(sym=sym, period=period, variant=lab, days=len(gg),
                                            trades_per_day=round(gg[f"tr_{k}"].mean(), 2),
                                            gross=round(gg[f"gross_{k}"].mean()), avg=round(x.mean()),
                                            day_win=round(100 * (x > 0).mean(), 1), worst=round(x.min()),
                                            max_dd=round(max_dd(x.values)), yrs_pos=f"{(yrs > 0).sum()}/{len(yrs)}"))
    res["vol_ok_share"] = round(float(R.vol_ok.mean()), 3)
    json.dump(res, open(OUT / "straddle_vwap_results.json", "w"))
    print("done", len(R), "index-days; volume present on", res["vol_ok_share"])
