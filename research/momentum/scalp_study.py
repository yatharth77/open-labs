"""Small-target scalp study: does any chart condition make '+tp% target vs -sl% stop' pay after costs?

Decision at the close of bar m (every 15 min, 09:30 .. 14:45 closes), entry at the open of bar m+1.
Outcome: first touch of target or stop (stop wins if a bar touches both); else exit at the 15:15 open.
Long and short, (tp, sl) in {(0.25,0.25), (0.35,0.35), (0.25,0.50), (0.35,0.50)} %.
Features use only bars <= m and prior-session baselines. 2016+ only (U-curve fitted on 2015).
Output: /home/claude/mom/scalp.parquet
"""
import json, os
import numpy as np, pandas as pd
from multiprocessing import Pool
ARR = "/home/claude/mom/arr"
days = json.load(open("/home/claude/mom/days.json")); D = len(days)
DEC = list(range(14, 330, 15))                       # bar index whose close we decide on (09:29 bar closes 09:30)
PAIRS = [(0.0025, 0.0025), (0.0035, 0.0035), (0.0025, 0.005), (0.0035, 0.005)]
curve = json.load(open("/home/claude/mom/feat/_curve.json"))
frac = np.interp(np.arange(1, 376), curve["points_min"], curve["cum_share"])
nz = np.load(f"{ARR}/NIFTY50.npz"); N_o0 = nz["o"][:, :1]; N_c = nz["c"]
N_ip = (N_c / np.where(N_o0 > 0, N_o0, np.nan) - 1) * 100
EVAL = np.array([d >= "2016-01-01" for d in days])


def first_hit(mask):
    any_ = mask.any(1); idx = mask.argmax(1)
    return np.where(any_, idx, 10 ** 6)


def run(sym):
    z = np.load(f"{ARR}/{sym}.npz")
    o, h, l, c, v = (z[k] for k in "ohlcv")
    has = z["has"] & z["ready"] & EVAL & (o[:, 0] > 0)
    o0 = o[:, :1]; adr = z["adr20"]; vol20 = z["vol20"]; pc = z["prev_close"]
    cumv = np.cumsum(v, 1); tp_ = (h + l + c) / 3
    vwap = np.where(cumv > 0, np.cumsum(v * tp_, 1) / np.where(cumv > 0, cumv, 1), c)
    dh = np.fmax.accumulate(h, 1); dl = np.fmin.accumulate(l, 1)
    # daily trend from completed sessions
    dc = np.where(z["has"], c[:, -1], np.nan); idx = np.nonzero(z["has"])[0]
    s50 = pd.Series(dc[idx]).rolling(50).mean().values
    trend = np.full(D, np.nan); trend[idx[1:]] = (dc[idx[:-1]] > s50[:-1]).astype(float)
    prevret = np.full(D, np.nan); prevret[idx[2:]] = (dc[idx[1:-1]] / dc[idx[:-2]] - 1) * 100
    out = []
    rows = np.nonzero(has)[0]
    if not len(rows): return None
    for m in DEC:
        r = rows
        E = o[r, m + 1]
        F = dict(
            sym=np.full(len(r), sym), day=np.array(days)[r], m=np.full(len(r), m),
            ip=(c[r, m] / o0[r, 0] - 1) * 100, vwapd=(c[r, m] / vwap[r, m] - 1) * 100,
            rp=np.where(dh[r, m] > dl[r, m], (c[r, m] - dl[r, m]) / np.maximum(dh[r, m] - dl[r, m], 1e-9) * 100, 50),
            mom1=(c[r, m] / o[r, m] - 1) * 100, mom5=(c[r, m] / c[r, m - 5] - 1) * 100, mom15=(c[r, m] / c[r, m - 14] - 1) * 100,
            pace=cumv[r, m] / (vol20[r] * frac[m]), rvol5=v[r, m - 4:m + 1].sum(1) / (vol20[r] * (frac[m] - frac[m - 5])),
            adr=adr[r], used=((dh[r, m] - dl[r, m]) / o0[r, 0] * 100) / adr[r], gap=(o0[r, 0] / pc[r] - 1) * 100,
            n_ip=N_ip[r, m], n_mom15=(N_c[r, m] / N_c[r, m - 14] - 1) * 100, trend=trend[r], prevret=prevret[r],
            px=E)
        fut_h = h[r, m + 1:360]; fut_l = l[r, m + 1:360]; ex = o[r, 360] / E - 1
        for tp, sl in PAIRS:
            up = first_hit(fut_h >= (E * (1 + tp))[:, None]); dn = first_hit(fut_l <= (E * (1 - sl))[:, None])
            F[f"L_{tp*1e4:.0f}_{sl*1e4:.0f}"] = np.where((dn <= up) & (dn < 10 ** 6), -sl, np.where(up < 10 ** 6, tp, ex)).astype(np.float32)
            up2 = first_hit(fut_l <= (E * (1 - tp))[:, None]); dn2 = first_hit(fut_h >= (E * (1 + sl))[:, None])
            F[f"S_{tp*1e4:.0f}_{sl*1e4:.0f}"] = np.where((dn2 <= up2) & (dn2 < 10 ** 6), -sl, np.where(up2 < 10 ** 6, tp, -ex)).astype(np.float32)
        out.append(pd.DataFrame(F))
    return pd.concat(out)


if __name__ == "__main__":
    syms = sorted(f[:-4] for f in os.listdir(ARR) if f != "NIFTY50.npz")
    with Pool(2) as p:
        parts = [x for x in p.imap_unordered(run, syms) if x is not None]
    T = pd.concat(parts, ignore_index=True)
    for col in T.columns:
        if T[col].dtype == np.float64: T[col] = T[col].astype(np.float32)
    T = T.replace([np.inf, -np.inf], np.nan)
    T.to_parquet("/home/claude/mom/scalp.parquet")
    print(len(T), T.columns.tolist())
