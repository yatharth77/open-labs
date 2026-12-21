"""Stage 1: align every stock's 1-minute bars to a (day x minute) grid, lookahead-free daily baselines.

Output (per symbol) in OUT/<sym>.npz:
  o,h,l,c,v      float32 [D, 375]  minute bars 09:15..15:29 (missing minutes forward-filled, v=0)
  has            bool    [D]       stock traded that day
  prev_close     float32 [D]       previous session close
  adr20          float32 [D]       mean((H-L)/C*100) over the PRIOR 20 sessions (t-20..t-1)
  vol20          float32 [D]       mean daily volume over the PRIOR 20 sessions
  ready          bool    [D]       >= 20 prior sessions
Calendar = days present in the NIFTY 50 file.
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
warnings.filterwarnings("ignore")

SRC = "/home/claude/open-labs/nifty-data"
OUT = "/home/claude/mom/arr"
NM = 375  # minutes 09:15 .. 15:29


def load(path):
    df = pd.read_csv(path, usecols=["date", "open", "high", "low", "close", "volume"])
    df["d"] = df.date.str[:10]
    hh = df.date.str[11:13].astype(int); mm = df.date.str[14:16].astype(int)
    df["m"] = (hh - 9) * 60 + mm - 15
    return df[(df.m >= 0) & (df.m < NM)]


def calendar():
    n = load(f"{SRC}/NIFTY 50_minute.csv")
    days = sorted(n.d.unique())
    return days


def build(args):
    sym, fname, days = args
    di = {d: i for i, d in enumerate(days)}
    D = len(days)
    df = load(f"{SRC}/{fname}")
    df = df[df.d.isin(di)]
    A = {k: np.full((D, NM), np.nan, np.float32) for k in "ohlcv"}
    r = df.d.map(di).values; m = df.m.values
    for k, col in zip("ohlcv", ["open", "high", "low", "close", "volume"]):
        A[k][r, m] = df[col].values
    has = ~np.all(np.isnan(A["c"]), axis=1)
    # a day needs the 09:15 bar to be usable
    has &= ~np.isnan(A["o"][:, 0])
    # forward-fill missing minutes inside a day (flat bar at last close, zero volume)
    c = pd.DataFrame(A["c"]).ffill(axis=1).values.astype(np.float32)
    miss = np.isnan(A["c"])
    for k in "ohl":
        A[k] = np.where(miss, c, A[k])
    A["c"] = c
    A["v"] = np.where(miss, 0, A["v"]).astype(np.float32)
    for k in "ohlcv":
        A[k][~has] = np.nan
    # daily aggregates
    dh = np.nanmax(A["h"], 1); dl = np.nanmin(A["l"], 1); dc = A["c"][:, -1]; dv = np.nansum(A["v"], 1)
    rng = (dh - dl) / dc * 100
    prev_close = np.full(D, np.nan, np.float32); adr20 = np.full(D, np.nan, np.float32)
    vol20 = np.full(D, np.nan, np.float32); ready = np.zeros(D, bool)
    hist_r, hist_v, last_c = [], [], np.nan
    for i in range(D):
        if has[i]:
            prev_close[i] = last_c
            if len(hist_r) >= 20:
                adr20[i] = np.mean(hist_r[-20:]); vol20[i] = np.mean(hist_v[-20:]); ready[i] = True
            hist_r.append(rng[i]); hist_v.append(dv[i]); last_c = dc[i]
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{sym}.npz", **A, has=has, prev_close=prev_close, adr20=adr20, vol20=vol20, ready=ready)
    return sym, int(has.sum()), days[int(np.argmax(has))] if has.any() else None


if __name__ == "__main__":
    days = calendar()
    os.makedirs("/home/claude/mom", exist_ok=True)
    json.dump(days, open("/home/claude/mom/days.json", "w"))
    lots = json.load(open("/home/claude/open-labs/signals/data/lots.json"))["lot"]
    files = {f.replace("_minute.csv", ""): f for f in os.listdir(SRC) if f.endswith("_minute.csv")}
    files["M&M"] = "MM_minute.csv"
    jobs = [(s, files[s], days) for s in sorted(lots) if s in files]
    jobs.append(("NIFTY50", "NIFTY 50_minute.csv", days))
    with Pool(2) as p:
        for sym, n, first in p.imap_unordered(build, jobs):
            print(sym, n, first, flush=True)
