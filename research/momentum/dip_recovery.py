"""Intraday dip-and-recovery in a daily uptrend (long only). Lookahead-free, 1-minute bars, 2016+.

Daily uptrend (known at the open): prev close > SMA50 and > SMA200, and SMA50 above its value 10 sessions earlier.
Dip: the day's low since 09:15 falls >= DIP% below the open (low must happen before the trigger).
Trigger (first bar 09:20-11:00 that closes with):
  vwap   : close >= VWAP after the dip
  half   : close >= VWAP and recovered >= 50% of the dip
  full   : close >= the day's open (dip fully recovered)
Entry = next bar open. Stop = dip low x 0.9995 (stop first if a bar touches both).
Exits: 30 min, 60 min, or 15:15; 0.1% round-trip cost.
"""
import json, os
import numpy as np, pandas as pd
ARR = "/home/claude/mom/arr"
days = json.load(open("/home/claude/mom/days.json"))
syms = sorted(f[:-4] for f in os.listdir(ARR) if f != "NIFTY50.npz")
C = 0.001
rows = []
for s in syms:
    z = np.load(f"{ARR}/{s}.npz")
    o, h, l, c, v = (z[k] for k in "ohlcv"); has = z["has"]
    idx = np.nonzero(has)[0]
    cl = pd.Series(c[idx, -1])
    s50 = cl.rolling(50).mean(); s200 = cl.rolling(200).mean()
    upk = ((cl > s50) & (cl > s200) & (s50 > s50.shift(10))).values
    up_prev = np.zeros(len(days), bool); up_prev[idx[1:]] = upk[:-1]       # yesterday's close decides today
    prevc = np.full(len(days), np.nan); prevc[idx[1:]] = cl.values[:-1]
    M = np.arange(4, 105)
    for d in idx:
        if days[d] < "2016-01-01" or not up_prev[d]: continue
        O = o[d, 0]
        if not O > 0: continue
        cv = np.cumsum(v[d]); tp = (h[d] + l[d] + c[d]) / 3
        vw = np.where(cv > 0, np.cumsum(v[d] * tp) / np.where(cv > 0, cv, 1), c[d])
        lowrun = np.fmin.accumulate(l[d]); cm = c[d, M]; lo = lowrun[M]; vm = vw[M]
        for dip in (0.007, 0.015):
            dipped = lo <= O * (1 - dip)
            if not dipped.any(): continue
            for trig in ("vwap", "half", "full"):
                if trig == "vwap": ok = dipped & (cm >= vm) & (cm > lo)
                elif trig == "half": ok = dipped & (cm >= vm) & ((cm - lo) >= 0.5 * (O - lo))
                else: ok = dipped & (cm >= O)
                if not ok.any(): continue
                k = int(np.argmax(ok)); m = int(M[k]); L = float(lo[k])
                E = o[d, m + 1]; stop = L * 0.9995
                if not E > stop: continue
                res = {}
                for name, H in (("r30", 30), ("r60", 60), ("eod", 10 ** 4)):
                    end = min(m + 1 + H, 360)
                    hit = np.nonzero(l[d, m + 1:end] <= stop)[0]
                    res[name] = (stop / E - 1) if len(hit) else (o[d, 360] / E - 1) if end == 360 else (c[d, end - 1] / E - 1)
                rows.append((s, days[d], trig, dip, m, (O - L) / O * 100, (E - stop) / E * 100,
                             (O / prevc[d] - 1) * 100, res["r30"], res["r60"], res["eod"]))
T = pd.DataFrame(rows, columns="sym day trig dip m dip_pct risk gap r30 r60 eod".split())
T.to_pickle("/home/claude/mom/dip_recovery.pkl"); print(len(T))
