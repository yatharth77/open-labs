"""Per-stock profiles for the live signal board.
Each stock's numbers come from its OWN past signals; stocks with few past signals are blended toward the
all-stock number (shrinkage: own weight = n/(n+K)), so 4-out-of-4 does not read as 100%.
GF (9:20 failed gap-up short): picks each stock's own best cover time from 10:20..15:15.
Input: /home/claude/mom/gf_exits.pkl (built from 1-minute data 2015-2026, same rules/costs as the board),
       signals/priors.json by_stock (other rules). Output: signals/stock_profiles.json"""
import json, numpy as np, pandas as pd, os
HERE = os.path.dirname(os.path.abspath(__file__)); SIG = os.path.join(HERE, "..", "..", "signals")
K_GF, K_LONG = 15, 10
EXITS = {"10:20": 64, "11:20": 124, "12:20": 184, "13:20": 244, "14:20": 304, "15:15": 359}  # last bar held
P = json.load(open(os.path.join(SIG, "priors.json")))
T = pd.read_pickle("/home/claude/mom/gf_exits.pkl")
T["sym"] = T["sym"].replace({"MM": "M&M"})  # file-safe name -> NSE symbol
pool = {k: float(T[k].mean() * 100) for k in EXITS}
poolwin = {k: float((T[k] > 0).mean() * 100) for k in EXITS}
poolmed = {k: float(T.loc[T[k] > 0, k].median() * 100) for k in EXITS}
best_pool = max(pool, key=pool.get)
out = {"built": pd.Timestamp.now().strftime("%Y-%m-%d"), "K": {"GF": K_GF, "other": K_LONG},
       "GF_pool": {"exit": best_pool, "curve": {k: round(v, 3) for k, v in pool.items()},
                   "win": round(poolwin[best_pool], 1), "avg": round(pool[best_pool], 3), "n": len(T)},
       "rules": {}}
gf = {}
for s, g in T.groupby("sym"):
    n = len(g); w = n / (n + K_GF)
    curve = {k: w * g[k].mean() * 100 + (1 - w) * pool[k] for k in EXITS}
    ex = max(curve, key=curve.get)
    x = g[ex] * 100
    own_win, own_avg = float((x > 0).mean() * 100), float(x.mean())
    med = float(x[x > 0].median()) if (x > 0).any() else poolmed[ex]
    gf[s] = dict(n=n, exit=ex, exit_idx=EXITS[ex], own_win=round(own_win, 1), own_avg=round(own_avg, 2),
                 win=round(w * own_win + (1 - w) * poolwin[ex], 1), avg=round(curve[ex], 2),
                 target_pct=round(w * med + (1 - w) * poolmed[ex], 2),
                 curve={k: round(v, 2) for k, v in curve.items()})
out["rules"]["GF"] = gf
for r in ("S9", "A2", "A5", "B4", "OFL", "OFS", "O1", "O2"):
    pw, pa = float(P[r]["win"]), float(P[r]["avg"]); d = {}
    for s, (n, win, avg) in P[r]["by_stock"].items():
        w = n / (n + K_LONG)
        d[s] = dict(n=n, own_win=win, own_avg=avg, win=round(w * win + (1 - w) * pw, 1), avg=round(w * avg + (1 - w) * pa, 2))
    out["rules"][r] = d
json.dump(out, open(os.path.join(SIG, "stock_profiles.json"), "w"), separators=(",", ":"))
ex = pd.Series({s: v["exit"] for s, v in gf.items()}).value_counts()
print("pool best", best_pool, {k: round(v, 3) for k, v in pool.items()}); print("per-stock exits:", ex.to_dict())
for s in ("SOLARINDS", "HDFCBANK", "RELIANCE", "TATAMOTORS"):
    print(s, gf.get(s))
neg = [s for s, v in gf.items() if v["avg"] <= 0]; print("GF stocks with blended avg<=0:", len(neg), neg[:15])
