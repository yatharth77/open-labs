#!/usr/bin/env python3
"""
Weekly rebuild of the per-stock profiles the signal board uses (signals/stock_profiles.json).
Runs on the Mac (standard library only) every weekend via mac/agent.py, after a backfill of missing days.

9:20 failed gap-up short (GF):
  history  = signals/gf_hist.csv.gz  - every setup 2015-03 .. 2026-04-08 from the 11-year minute file,
             with the net result (% after 0.1% costs) for each cover time 10:20 .. 15:15 and the 1% stop (history recomputed with 1% on 31 Dec 2026)
  new days = nifty-data-live/YYYY/MM/*.csv.gz  (collected daily by the Mac) - same rules, recomputed here
  For each stock: its own result at every cover time, blended toward the all-stock figure when it has few
  setups (own weight = n / (n + 15)); its cover time = the best of those; its target = its median win.
Other rules (B4, S9, A5, A2, O1, O2, OFL, OFS): history per stock from priors.json; new results come from the
  board's own finished calls, which engine.py adds live (calls dated after data_end).

    python signals/profiles.py
"""
import csv
import glob
import gzip
import json
import os
import statistics as st
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import engine as E  # noqa: E402  (universe, midcap list)

K_GF, K_LONG, COST = 15, 10, 0.1
EXITS = {"10:20": 65, "11:20": 125, "12:20": 185, "13:20": 245, "14:20": 305, "15:15": 360}  # bar index (0 = 9:15)
EXIT_IDX = {k: (v - 1) for k, v in EXITS.items()}  # last bar held, as engine.score uses it
HIST_END = "2026-04-08"


def load_hist():
    rows = []
    with gzip.open(os.path.join(HERE, "gf_hist.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            rows.append(dict(sym=r["sym"], day=r["day"], gap=float(r["gap"]), mid=False,
                             **{k: float(r[k]) for k in EXITS}))
    return rows


def load_live():
    """{day: {sym: {minute_idx: (o,h,l,c,v)}}} from the Mac's daily files"""
    out = {}
    for p in sorted(glob.glob(os.path.join(REPO, "nifty-data-live", "*", "*", "*.csv.gz"))):
        day = os.path.basename(p)[:10]
        if day <= HIST_END:
            continue
        d = out.setdefault(day, {})
        with gzip.open(p, "rt") as f:
            for r in csv.DictReader(f):
                t = r["date"]
                i = int(t[11:13]) * 60 + int(t[14:16]) - (9 * 60 + 15)
                if 0 <= i < 375:
                    d.setdefault(r["sym"], {})[i] = (float(r["open"]), float(r["high"]), float(r["low"]),
                                                     float(r["close"]), float(r["volume"] or 0))
    return out


def weekdays_between(a, b):
    a, b = date.fromisoformat(a), date.fromisoformat(b)
    return sum(1 for k in range(1, (b - a).days) if date.fromordinal(a.toordinal() + k).weekday() < 5)


def bar_at(bars, i):
    """bar i, or the latest earlier bar if that minute is missing"""
    for j in range(i, -1, -1):
        if j in bars:
            return bars[j]
    return None


def live_setups(live):
    days = sorted(live)
    prev_close, vol_hist, rows = {}, {}, []
    for n, day in enumerate(days):
        ok_prev = n > 0 and weekdays_between(days[n - 1], day) <= 1  # <=1 missing weekday = a holiday
        cands = []
        for sym, bars in live[day].items():
            v4 = sum(bars[i][4] for i in range(1, 5) if i in bars)   # 9:16-9:19 (Yahoo's 9:15 volume is 0)
            hist = vol_hist.get(sym, [])[-20:]
            pc = prev_close.get(sym) if ok_prev else None
            if pc and 0 in bars and 4 in bars and len(hist) >= 3:
                base = st.mean(hist)
                O, E5 = bars[0][0], bars[4][3]
                gap, drop = O / pc - 1, E5 / O - 1
                rv = v4 / base if base else 0
                if gap >= 0.01 and drop <= -0.004 and rv >= 1.2:
                    stop = E5 * (1 + E.GF_STOP)
                    hit = next((i for i in range(5, 360) if i in bars and bars[i][1] >= stop), 10 ** 6)
                    r = dict(sym=sym, day=day, gap=round(gap * 100, 4), mid=sym in E.MID_SET)
                    for k, j in EXITS.items():
                        if hit < j:
                            pnl = -E.GF_STOP * 100
                        else:
                            b = bar_at(bars, j) if j == 360 else bar_at(bars, j - 1)
                            px = b[0] if (j == 360 and 360 in bars) else b[3]
                            pnl = -(px / E5 - 1) * 100
                        r[k] = round(pnl - COST, 4)
                    cands.append(r)
            vol_hist.setdefault(sym, []).append(v4)
            last = max(bars)
            prev_close[sym] = bars[last][3]
        # same daily cap as the board: top 3 by gap, large caps and midcaps ranked separately
        for grp in (False, True):
            g = sorted((r for r in cands if r["mid"] == grp), key=lambda r: -r["gap"])[:3]
            rows.extend(g)
    return rows, (days[-1] if days else HIST_END)


def mean(x):
    return sum(x) / len(x) if x else 0.0


def build():
    P = json.load(open(os.path.join(HERE, "priors.json")))
    hist = load_hist()
    new, end = live_setups(load_live())
    rows = hist + new
    core = [r for r in rows if not r["mid"]]
    pool = {k: mean([r[k] for r in core]) for k in EXITS}
    poolwin = {k: 100 * mean([r[k] > 0 for r in core]) for k in EXITS}
    poolmed = {k: st.median([r[k] for r in core if r[k] > 0]) for k in EXITS}
    best = max(pool, key=pool.get)
    out = {"built": E.now_ist().strftime("%Y-%m-%d %H:%M"), "K": {"GF": K_GF, "other": K_LONG},
           "data_end": {"GF": end}, "pool": {},
           "GF_pool": {"exit": best, "curve": {k: round(v, 3) for k, v in pool.items()},
                       "win": round(poolwin[best], 1), "avg": round(pool[best], 3), "n": len(core),
                       "new_setups": len(new), "new_days_through": end},
           "rules": {}}
    out["pool"]["GF"] = {"win": round(poolwin[best], 1), "avg": round(pool[best], 3)}
    by = {}
    for r in rows:
        by.setdefault(r["sym"], []).append(r)
    gf = {}
    for s, g in by.items():
        n = len(g)
        w = n / (n + K_GF)
        curve = {k: w * mean([r[k] for r in g]) + (1 - w) * pool[k] for k in EXITS}
        ex = max(curve, key=curve.get)
        x = [r[ex] for r in g]
        wins = [v for v in x if v > 0]
        own_win, own_avg = 100 * len(wins) / n, mean(x)
        med = st.median(wins) if wins else poolmed[ex]
        gf[s] = dict(n=n, n_new=sum(r["day"] > HIST_END for r in g), exit=ex, exit_idx=EXIT_IDX[ex],
                     own_win=round(own_win, 1), own_avg=round(own_avg, 2),
                     win=round(w * own_win + (1 - w) * poolwin[ex], 1), avg=round(curve[ex], 2),
                     target_pct=round(w * med + (1 - w) * poolmed[ex], 2),
                     pool_win=round(poolwin[ex], 1), pool_avg=round(pool[ex], 3),
                     curve={k: round(v, 2) for k, v in curve.items()})
    out["rules"]["GF"] = gf
    for r in ("S9", "A2", "A5", "B4", "OFL", "OFS", "O1", "O2"):
        pw, pa = float(P[r]["win"]), float(P[r]["avg"])
        out["pool"][r] = {"win": pw, "avg": pa}
        out["data_end"][r] = HIST_END
        d = {}
        for s, (n, win, avg) in P[r]["by_stock"].items():
            w = n / (n + K_LONG)
            d[s] = dict(n=n, own_win=win, own_avg=avg, win=round(w * win + (1 - w) * pw, 1),
                        avg=round(w * avg + (1 - w) * pa, 2), pool_win=pw, pool_avg=pa)
        out["rules"][r] = d
    tmp = os.path.join(HERE, "stock_profiles.json.tmp")
    json.dump(out, open(tmp, "w"), separators=(",", ":"))
    os.replace(tmp, os.path.join(HERE, "stock_profiles.json"))
    print(f"profiles rebuilt: {len(hist)} history + {len(new)} new 9:20 setups (live data through {end}); "
          f"all-stock best cover {best}")


if __name__ == "__main__":
    build()
