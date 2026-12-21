"""Stage 2: lookahead-free signal features at every minute close (bar m ends at 09:16+m).

Per stock -> FEAT/<sym>.npz:
  bull, bear   bool    [D, M]  core rules 1-9 (repo-default adr_used 0.20-1.05), evaluated at bar close m
  score_b/s    float16 [D, M]  score for bull / bear
  adr_used     float16 [D, M]
  adr20, gap   float32 [D]
Also FEAT/_nifty.npz: nifty intraday % [D, M]; FEAT/_curve.json: U-curve.
M = 360 minutes (09:15 .. 15:14 bars; last signal bar ends 15:15).
Only bars up to m are used for any value at m; daily baselines are prior-20-session (stage 1).
"""
import json, os
import numpy as np
from sectors import SECTOR_OF

ARR = "/home/claude/mom/arr"; FEAT = "/home/claude/mom/feat"
M = 360
days = json.load(open("/home/claude/mom/days.json"))
D = len(days)
syms = sorted(f[:-4] for f in os.listdir(ARR) if f != "NIFTY50.npz")
assert all(s in SECTOR_OF for s in syms), [s for s in syms if s not in SECTOR_OF]
os.makedirs(FEAT, exist_ok=True)

# --- U-curve: cumulative share of daily volume at 15-minute points (26 points 09:15..15:30),
#     estimated on 2015 only; the backtest starts 2016-01-01, so the curve is strictly prior information.
pts = np.arange(0, 376, 15); pts[-1] = 375
fr = []
y2015 = np.array([d < "2016-01-01" for d in days])
for s in syms:
    z = np.load(f"{ARR}/{s}.npz"); v = z["v"][y2015 & z["has"]]
    if not len(v): continue
    cv = np.nancumsum(v, 1); tot = cv[:, -1:]
    ok = tot[:, 0] > 0
    f = np.concatenate([np.zeros((ok.sum(), 1)), cv[ok][:, pts[1:] - 1] / tot[ok]], 1)
    fr.append(f)
curve = np.median(np.concatenate(fr), 0)
json.dump({"points_min": pts.tolist(), "cum_share": [round(x, 4) for x in curve]}, open(f"{FEAT}/_curve.json", "w"))
frac = np.interp(np.arange(1, M + 1), pts, curve)          # expected share at end of bar m (minute m+1)

# --- intraday % for everyone (needed for sector averages) + nifty
def ip_of(z):
    o0 = z["o"][:, :1].copy(); o0[~(o0 > 0)] = np.nan          # bad/zero opens -> NaN, never inf
    x = (z["c"][:, :M] / o0 - 1) * 100
    x[~np.isfinite(x)] = np.nan
    return x
IP = np.full((len(syms), D, M), np.nan, np.float32)
for i, s in enumerate(syms):
    IP[i] = ip_of(np.load(f"{ARR}/{s}.npz"))
nz = np.load(f"{ARR}/NIFTY50.npz"); NIFTY = ip_of(nz).astype(np.float32)
np.savez(f"{FEAT}/_nifty.npz", ip=NIFTY, has=nz["has"])

sec_sum, sec_cnt = {}, {}
for i, s in enumerate(syms):
    k = SECTOR_OF[s]; x = IP[i]
    sec_sum[k] = sec_sum.get(k, 0) + np.nan_to_num(x); sec_cnt[k] = sec_cnt.get(k, 0) + (~np.isnan(x)).astype(np.int16)

for i, s in enumerate(syms):
    z = np.load(f"{ARR}/{s}.npz")
    o, h, l, c, v = (z[k][:, :M] for k in "ohlcv")
    o0 = o[:, :1]; adr20 = z["adr20"]; vol20 = z["vol20"]; ready = z["ready"] & z["has"]
    ip = IP[i]
    k = SECTOR_OF[s]
    n_oth = sec_cnt[k] - (~np.isnan(ip))
    sec = np.where(n_oth > 0, (sec_sum[k] - np.nan_to_num(ip)) / np.maximum(n_oth, 1), np.nan)
    cumv = np.cumsum(v, 1); tp = (h + l + c) / 3
    vwap = np.where(cumv > 0, np.cumsum(v * tp, 1) / np.where(cumv > 0, cumv, 1), c)
    dh = np.fmax.accumulate(h, 1); dl = np.fmin.accumulate(l, 1)
    rp = np.where(dh > dl, (c - dl) / np.where(dh > dl, dh - dl, 1) * 100, 50.0)
    adr_used = ((dh - dl) / o0 * 100) / adr20[:, None]
    pace = cumv / (vol20[:, None] * frac[None, :])
    alpha = ip - NIFTY
    elapsed_ok = (np.arange(M) >= 4)[None, :]                      # bar 09:19 closes at 09:20
    base = (ready[:, None] & (o0 > 0) & (c > 0) & (adr20[:, None] > 0) & elapsed_ok
            & (cumv / vol20[:, None] >= 0.05) & (pace >= 1.5)
            & (adr_used >= 0.20) & (adr_used <= 1.05) & ~np.isnan(sec) & ~np.isnan(alpha))
    bull = base & (sec > 0) & (ip >= 0.5) & (alpha > 0) & (c >= vwap) & (rp >= 70)
    bear = base & (sec < 0) & (ip <= -0.5) & (alpha < 0) & (c <= vwap) & (rp <= 30)
    common = pace * (1 + np.abs(sec) * 0.25) * np.maximum(0.2, 1.2 - adr_used)
    np.savez_compressed(f"{FEAT}/{s}.npz", bull=bull, bear=bear,
                        score_b=np.where(bull, common * rp / 100, 0).astype(np.float32),
                        score_s=np.where(bear, common * (100 - rp) / 100, 0).astype(np.float32),
                        adr_used=np.clip(np.nan_to_num(adr_used, nan=9, posinf=9), 0, 9).astype(np.float16),
                        vwap=vwap.astype(np.float32),
                        adr20=adr20, gap=(z["o"][:, 0] / z["prev_close"] - 1) * 100)
    print(s, int(bull.sum()), int(bear.sum()), flush=True)
print("curve", [round(x, 3) for x in curve])
