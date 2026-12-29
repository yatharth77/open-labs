"""Split-entry short strangle on expiry days (extends the 'Strangle backtest' tab, options_lab.py).

Strikes: same rule as the lab's break-even strangles. On each expiry session the CE and PE are picked from
the 09:15 one-minute candles so that strike +/- total premium (candle mids) sits b% from the index's 09:15 open.

Entry, per leg:
  part A (X% of the quantity)  sell at market at 09:16 = the 09:16 candle's open (last 09:15 close if no trade)
  part B (100-X%)              sell limit at the 09:15 candle's OPEN. Fills at that price in the first minute
                               from 09:16 whose high is above it (a sell limit fills only if it trades higher),
                               before time Y. If not filled by Y, sell at market at Y (the Y candle's open).
                               Y = 'never' cancels the unfilled order instead.
Stop-loss: N points above each part's own entry, checked on every 1-minute high from the fill minute
(a fill minute that also reaches the stop counts as stopped). When one leg of a part stops, the other leg of
that part is bought back at that minute's close ('exit both', the lab's default). Otherwise held to expiry
and settled on intrinsic value vs the index's mean close of the last 30 minutes (as in the lab).
Charges: ₹80 per strangle (lab default) plus ₹40 when part B is also traded (two more orders). Qty 420.
P&L is linear in X, so the average is maximised at X = 0% or 100%; mixes only change risk.
Writes research/strangle_split_results.json and research/strangle_split_days.csv.
"""
import json, math, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from options_lab import list_files, fetch, load_index, norm_opt, expiry_session, FIRST_TOD, CLOSE_TOD

SYMS = ["NIFTY", "SENSEX"]
BES = [1.0, 1.5, 2.0, 2.5, 3.0]
SLS = [7.0, 10.0, 15.0, math.inf]
YS = {"09:20": 9 * 60 + 20, "09:30": 9 * 60 + 30, "09:45": 9 * 60 + 45, "10:00": 600, "10:30": 630,
      "11:00": 660, "12:00": 720, "never": None}
XS = [0, 25, 50, 75, 100]
QTY, CHG, CHG_B, TOL, MINP = 420, 80.0, 40.0, 0.25, 0.3
OUT = Path(__file__).resolve().parent


def bars(g):
    m = np.arange(FIRST_TOD, CLOSE_TOD)
    x = g.groupby("tod").agg(open=("open", "first"), high=("high", "max"), close=("close", "last")).reindex(m)
    x["close"] = x.close.ffill(); x["open"] = x.open.fillna(x.close.shift(1)).fillna(x.close)
    x["high"] = x.high.fillna(x.close)
    return x                                        # index = tod


def leg_entry(b, part, ytod):
    """-> (entry price, entry minute) or (None, None) if part B is cancelled."""
    if part == "A":
        return float(b.loc[FIRST_TOD + 1, "open"]), FIRST_TOD + 1
    L = float(b.loc[FIRST_TOD, "open"])
    end = ytod if ytod is not None else CLOSE_TOD
    w = b.loc[FIRST_TOD + 1:end - 1]
    hit = w.index[w.high.values > L]
    if len(hit):
        return L, int(hit[0])
    if ytod is None:
        return None, None
    return float(b.loc[ytod, "open"]), ytod


def sim_part(legs, sl, settle):
    """legs: list of (cp, strike, entry, start_tod, bars). Exit-both on the first stop. -> pnl points per unit."""
    live = [l for l in legs if l[2] is not None]
    if not live: return 0.0, False
    hits = []
    for cp, k, e, t0, b in live:
        if math.isinf(sl): hits.append(None); continue
        w = b.loc[t0:CLOSE_TOD - 1]
        idx = w.index[w.high.values >= e + sl]
        hits.append(int(idx[0]) if len(idx) else None)
    first = min([h for h in hits if h is not None], default=None)
    pnl = 0.0
    for (cp, k, e, t0, b), h in zip(live, hits):
        if first is not None and h == first:
            pnl += -sl
        elif first is not None and t0 <= first:
            pnl += e - float(b.loc[first, "close"])
        elif first is not None and t0 > first:
            pnl += 0.0                               # never entered: the part was closed before this leg filled
        else:
            pnl += e - (max(0.0, settle - k) if cp == "CE" else max(0.0, k - settle))
    return pnl, first is not None


def process(sym, e, path, spot):
    opt = norm_opt(pd.read_parquet(path))
    d, why = expiry_session(e, opt, spot)
    if d is None: return []
    sp = spot[(spot.day == d) & (spot.tod >= FIRST_TOD)]
    o = opt[(opt.day == d) & (opt.tod >= FIRST_TOD)]
    if sp.empty or not (o.tod == FIRST_TOD).any(): return []
    S = float(sp.open.iloc[0]); last30 = sp[sp.tod >= CLOSE_TOD - 30]
    settle = float(last30.close.mean()) if len(last30) else float(sp.close.iloc[-1])
    f = o[o.tod == FIRST_TOD].groupby(["strike", "option_type"]).agg(open=("open", "first"), high=("high", "max"),
                                                                       low=("low", "min")).reset_index()
    f["mid"] = (f.high + f.low) / 2
    ce = f[(f.option_type == "CE") & (f.strike > S) & (f.mid >= MINP)]; pe = f[(f.option_type == "PE") & (f.strike < S) & (f.mid >= MINP)]
    if ce.empty or pe.empty: return []
    kc, mc = ce.strike.values[:, None], ce.mid.values[:, None]; kp, mp = pe.strike.values[None, :], pe.mid.values[None, :]
    up = ((kc + mc + mp) / S - 1) * 100; dn = (1 - (kp - mc - mp) / S) * 100
    grp = {k: g for k, g in o.groupby(["strike", "option_type"])}
    rows = []
    for be in BES:
        err = np.abs(up - be) + np.abs(dn - be); i, j = np.unravel_index(int(err.argmin()), err.shape)
        if abs(up[i, j] - be) > TOL or abs(dn[i, j] - be) > TOL: continue
        L = [("CE", float(ce.strike.iloc[i])), ("PE", float(pe.strike.iloc[j]))]
        B = {cp: bars(grp[(k, cp)]) for cp, k in L}
        for sl in SLS:
            a_legs = [(cp, k, *leg_entry(B[cp], "A", None), B[cp]) for cp, k in L]
            pa, sa = sim_part(a_legs, sl, settle)
            for yl, yt in YS.items():
                b_legs = [(cp, k, *leg_entry(B[cp], "B", yt), B[cp]) for cp, k in L]
                pb, sb = sim_part(b_legs, sl, settle)
                filled = sum(1 for l in b_legs if l[2] is not None and l[2] == float(B[l[0]].loc[FIRST_TOD, "open"]))
                rows.append(dict(sym=sym, date=d.date().isoformat(), be=be, sl="none" if math.isinf(sl) else f"{sl:g}", Y=yl,
                                 A=round(pa, 2), Bp=round(pb, 2), a_stop=sa, b_stop=sb, b_filled_legs=filled,
                                 b_legs=sum(1 for l in b_legs if l[2] is not None),
                                 premA=round(sum(l[2] for l in a_legs), 2),
                                 premB=round(sum(l[2] for l in b_legs if l[2] is not None), 2)))
    return rows


def max_dd(x):
    eq = np.cumsum(x); return float((np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq).max()) if len(x) else 0.0


if __name__ == "__main__":
    files = list_files(None); rows = []
    for sym in SYMS:
        spot = load_index(sym, files, None)
        ef = {}
        for f in files:
            if f.startswith(f"options/{sym}/"):
                try: ef[pd.Timestamp(Path(f).stem)] = f
                except Exception: pass
        print(sym, len(ef), "expiries", flush=True)
        with ThreadPoolExecutor(6) as ex:
            futs = {ex.submit(fetch, ef[e], None): e for e in sorted(ef)}
            for n, fu in enumerate(as_completed(futs), 1):
                try: rows += process(sym, futs[fu], fu.result(), spot)
                except Exception as err: print("  !", futs[fu].date(), err)
                if n % 25 == 0: print(f"  {n}/{len(ef)}", flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / "strangle_split_days.csv", index=False)
    res = []
    for (sym, be, sl, yl), g in R.groupby(["sym", "be", "sl", "Y"]):
        g = g.sort_values("date")
        for X in XS:
            x = X / 100
            pnl = (x * g.A + (1 - x) * g.Bp) * QTY - CHG - (CHG_B if X < 100 else 0)
            yrs = pnl.groupby(g.date.str[:4]).sum()
            res.append(dict(sym=sym, be=be, sl=sl, Y=yl, X=X, n=len(g), avg=round(pnl.mean()), total=round(pnl.sum()),
                            win=round(100 * (pnl > 0).mean(), 1), worst=round(pnl.min()), max_dd=round(max_dd(pnl.values)),
                            yrs_pos=f"{(yrs > 0).sum()}/{len(yrs)}", fill_pct=round(100 * (g.b_filled_legs / 2).mean(), 1),
                            premA=round(g.premA.median(), 2), premB=round(g.premB.median(), 2),
                            stopA=round(100 * g.a_stop.mean(), 1), stopB=round(100 * g.b_stop.mean(), 1),
                            first=g.date.min(), last=g.date.max()))
    json.dump(res, open(OUT / "strangle_split_results.json", "w"))
    print("done", len(R), "rows,", len(res), "configs")
