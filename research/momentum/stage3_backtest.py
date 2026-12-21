"""Stage 3: selection x exits x sizing x costs for the intraday momentum spec. Writes /home/claude/mom/results.json.

Lookahead rules enforced here:
  - signal evaluated on bar m's close (features built only from bars <= m, baselines from prior 20 sessions)
  - entry = open of bar m+1
  - if one bar touches both stop and target, the stop is assumed hit first
  - 15-minute VWAP trail: a 15-min candle is complete at bar j when (j+1) % 15 == 0; exit at the next bar's open
  - square-off at the 15:15 bar's open
Backtest window: 2016-01-01 .. last day in the data (U-curve is fitted on 2015 only).
"""
import json, os, sys, time
import numpy as np
from sectors import SECTOR_OF

ARR = "/home/claude/mom/arr"; FEAT = "/home/claude/mom/feat"; OUTP = "/home/claude/mom"
M = 360; SQ = 360                       # last held bar 15:14; square off at the 15:15 bar's open
days = json.load(open(f"{OUTP}/days.json")); D = len(days)
syms = sorted(f[:-4] for f in os.listdir(FEAT) if not f.startswith("_"))
N = len(syms); SEC = np.array([SECTOR_OF[s] for s in syms])
t0 = time.time()

# ---------------- load
F = {k: [] for k in ("bull", "bear", "score_b", "score_s", "adr_used", "vwap")}
ADR = np.zeros((N, D), np.float32); GAP = np.zeros((N, D), np.float32)
P = {k: [] for k in "ohlc"}
for s in syms:
    z = np.load(f"{FEAT}/{s}.npz")
    for k in F: F[k].append(z[k])
    ADR[len(P["o"])] = z["adr20"]; GAP[len(P["o"])] = z["gap"]
    a = np.load(f"{ARR}/{s}.npz")
    for k in "ohlc": P[k].append(a[k])
NIF = np.load(f"{FEAT}/_nifty.npz")["ip"]
EVAL = np.array([d >= "2016-01-01" for d in days]) & np.load(f"{FEAT}/_nifty.npz")["has"]
print("loaded", round(time.time() - t0), "s", flush=True)

FILTERS = ("adr_cap", "adr_min", "gap_cap", "dwell", "regime")


def passes(i, flt):
    """bull/bear pass matrices [D, M] for stock i under a set of hygiene filters."""
    b, s = F["bull"][i].copy(), F["bear"][i].copy()
    au = F["adr_used"][i].astype(np.float32)
    ok = np.ones((D, M), bool)
    if "adr_cap" in flt: ok &= au <= 0.65
    if "adr_min" in flt: ok &= (ADR[i] >= 1.8)[:, None]
    if "gap_cap" in flt: ok &= (np.abs(np.nan_to_num(GAP[i], nan=99)) <= 4.0)[:, None]
    b &= ok; s &= ok
    if "regime" in flt:
        b &= NIF >= 0.20; s &= NIF <= -0.20
    if "dwell" in flt:                      # all rules held for 5 consecutive minute closes (m-4..m)
        def dw(x):
            cs = np.cumsum(x, 1, dtype=np.int16); y = cs.copy(); y[:, 5:] = cs[:, 5:] - cs[:, :-5]
            y[:, :4] = 0
            return y >= 5
        b, s = dw(b), dw(s)
    b[~EVAL] = False; s[~EVAL] = False
    return b, s


def pass_all(flt):
    PB, PS = zip(*(passes(i, flt) for i in range(N)))
    return np.stack(PB), np.stack(PS)                        # [N, D, M]


def select(PB, PS, mode, sector_cap):
    """-> list of trades (day, stock, signal minute, dir)"""
    trades = []
    if mode.startswith("SNAP"):
        m = {"SNAP_0930": 14, "SNAP_0945": 29, "SNAP_1000": 44}[mode]
        for d in np.nonzero(EVAL)[0]:
            cand = []
            for i in np.nonzero(PB[:, d, m] | PS[:, d, m])[0]:
                dr = 1 if PB[i, d, m] else -1
                sc = float(F["score_b"][i][d, m] if dr == 1 else F["score_s"][i][d, m])
                cand.append((-sc, i, dr))
            cand.sort(); taken = set(); k = 0
            for _, i, dr in cand:
                if sector_cap and SEC[i] in taken: continue
                trades.append((d, i, m, dr)); taken.add(SEC[i]); k += 1
                if k == 3: break
    else:                                    # FIRST3: first three stocks chronologically after 09:20
        anyp = PB | PS
        anyp[:, :, 345:] = False             # no new entries after 15:00
        first = np.where(anyp.any(2), anyp.argmax(2), 10 ** 6)  # [N, D]
        for d in np.nonzero(EVAL)[0]:
            order = [(first[i, d], -float(F["score_b"][i][d, first[i, d]] + F["score_s"][i][d, first[i, d]]), i)
                     for i in np.nonzero(first[:, d] < 10 ** 6)[0]]
            order.sort(); taken = set(); k = 0
            for m, _, i in order:
                if sector_cap and SEC[i] in taken: continue
                trades.append((d, i, int(m), 1 if PB[i, d, m] else -1)); taken.add(SEC[i]); k += 1
                if k == 3: break
    return trades


def simulate(t, k_sl, ex):
    """One trade -> dict(E, sl, legs=[(fraction, price, bar)], stop_hit) ; ex in 1,2,3 (3 = 50/50 scale-out)."""
    d, i, m, s = t
    o, h, l, c = (P[k][i][d] for k in "ohlc"); vw = F["vwap"][i][d]
    j0 = m + 1; E = float(o[j0]); A = float(ADR[i, d]); sl = k_sl * A / 100
    stop = E * (1 - s * sl); tgt = E * (1 + s * 2 * sl); arm = E * (1 + s * 0.005 * A); be = E * (1 + s * 0.0012)
    armed = False; part = False; legs = []; rem = 1.0; stop_hit = False

    def worse(px, lvl):   # fill at the level, or at the bar open if it already gapped through
        return min(px, lvl) if s == 1 else max(px, lvl)

    def better(px, lvl):
        return max(px, lvl) if s == 1 else min(px, lvl)

    for j in range(j0, SQ):
        op = float(o[j]); hi = float(h[j]); lo = float(l[j])
        adverse = lo if s == 1 else hi; fav = hi if s == 1 else lo
        # 1) stop first (also on the entry bar, after the open)
        if (adverse <= stop) if s == 1 else (adverse >= stop):
            px = worse(op, stop) if j > j0 else stop
            legs.append((rem, px, j)); stop_hit = not (armed or part); return dict(E=E, sl=sl, legs=legs, stop_hit=stop_hit)
        if ex == 1 or (ex == 3 and not part):
            if (fav >= tgt) if s == 1 else (fav <= tgt):
                px = better(op, tgt) if j > j0 else tgt
                if ex == 1:
                    legs.append((1.0, px, j)); return dict(E=E, sl=sl, legs=legs, stop_hit=False)
                legs.append((0.5, px, j)); rem = 0.5; part = True; stop = be      # new stop from next bar
                continue
        if ex == 2 and not armed and ((fav >= arm) if s == 1 else (fav <= arm)):
            armed = True; stop = be
        trail = (ex == 2 and armed) or (ex == 3 and part)
        if trail and (j + 1) % 15 == 0 and j + 1 < SQ:
            if (c[j] < vw[j]) if s == 1 else (c[j] > vw[j]):
                legs.append((rem, float(o[j + 1]), j + 1)); return dict(E=E, sl=sl, legs=legs, stop_hit=False)
    legs.append((rem, float(o[SQ]), SQ))
    return dict(E=E, sl=sl, legs=legs, stop_hit=False)


def costs(qty_legs, E, legs, slip):
    """brokerage per order + statutory ~0.029% + slippage, all on notional."""
    q = sum(qty_legs); en = q * E
    br = min(20, 0.0003 * en) + sum(min(20, 0.0003 * ql * px) for ql, (_, px, _) in zip(qty_legs, legs))
    return br + 0.00029 * en + slip * en


def run(trades, sims1, sims_x, sizing, slip, k_sl):
    """apply sizing, exit-3 qty fallback, costs, kill switch -> per-trade rows"""
    rows = []
    byday = {}
    for t, a, a1 in zip(trades, sims_x, sims1):
        byday.setdefault(t[0], []).append((t, a, a1))
    for d, lst in byday.items():
        lst.sort(key=lambda x: x[0][2]); done = []
        for t, a, a1 in lst:
            _, i, m, s = t; E = a["E"]
            if sizing == 1:
                notional = min(2000.0 / (a["sl"] + 0.0012), 500000.0)
            else:
                notional = 500000.0
            qty = int(notional // E)
            if qty == 0: continue
            if len(a["legs"]) == 2 and qty < 2: a = a1          # exit 3 needs >= 2 shares
            # kill switch: realised + open P&L at the close of the bar before this entry
            tm = m + 1; pnl_now = 0.0
            for r in done:
                for (fq, px, j), ql in zip(r["legs"], r["qlegs"]):
                    if j <= tm - 1: pnl_now += r["s"] * ql * (px - r["E"])
                    else:
                        cl = float(P["c"][r["i"]][d][tm - 1]); pnl_now += r["s"] * ql * (cl - r["E"])
                pnl_now -= r["cost"]
            if pnl_now <= -6000: continue
            ql = [int(qty * f) for f, _, _ in a["legs"]]
            if len(ql) == 2: ql = [qty // 2, qty - qty // 2]
            else: ql = [qty]
            gross = sum(s * q * (px - E) for q, (_, px, _) in zip(ql, a["legs"]))
            cst = costs(ql, E, a["legs"], slip)
            risk = qty * E * (a["sl"] + 0.0012)
            r = dict(d=d, i=i, s=s, E=E, legs=a["legs"], qlegs=ql, gross=gross, cost=cst, net=gross - cst,
                     R=(gross - cst) / risk, margin=qty * E / 5, stop_hit=a["stop_hit"], exit_bar=a["legs"][-1][2], m=m)
            done.append(r); rows.append(r)
    return rows


def metrics(rows):
    n = len(rows); ev_days = int(EVAL.sum())
    if n == 0: return dict(trades=0)
    net = np.array([r["net"] for r in rows]); gross = np.array([r["gross"] for r in rows]); cst = np.array([r["cost"] for r in rows])
    daily = np.zeros(D); marg = np.zeros(D)
    for r in rows: daily[r["d"]] += r["net"]; marg[r["d"]] += r["margin"]
    tdays = np.nonzero(marg > 0)[0]
    eq = np.cumsum(daily[EVAL]); dd = float(np.max(np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq)) if len(eq) else 0
    streak = best = 0
    for x in net:
        streak = streak + 1 if x < 0 else 0; best = max(best, streak)
    win = net > 0
    pf = lambda x: float(x[x > 0].sum() / -x[x < 0].sum()) if (x < 0).any() else float("inf")
    dep = float(marg[tdays].mean())
    stopped = [r["net"] for r in rows if r["stop_hit"]]
    dl = daily[tdays]
    return dict(trades=n, no_trade_days=round(100 * (1 - len(tdays) / ev_days), 1), win=round(100 * win.mean(), 1),
                avg_win=round(float(net[win].mean()) if win.any() else 0), avg_loss=round(float(net[~win].mean()) if (~win).any() else 0),
                exp=round(float(net.mean())), exp_R=round(float(np.mean([r["R"] for r in rows])), 3),
                pf_gross=round(pf(gross), 3), pf_net=round(pf(net), 3), max_dd=round(dd), dd_pct=round(100 * dd / dep, 1),
                worst_day=round(float(dl.min())), streak=best, margin=round(float(np.mean([r["margin"] for r in rows]))),
                deployed=round(dep), costs=round(float(cst.sum())), total_net=round(float(net.sum())), total_gross=round(float(gross.sum())),
                stop_loss_avg=round(float(np.mean(stopped))) if stopped else None, stop_loss_p5=round(float(np.percentile(stopped, 5))) if stopped else None,
                p95_day=round(float(np.percentile(dl, 5))), p99_day=round(float(np.percentile(dl, 1))))


MODES = ("FIRST3", "SNAP_0930", "SNAP_0945", "SNAP_1000")
ON = set(FILTERS)
CONFIGS = {"ON": ON, "OFF": set()}
for f in FILTERS: CONFIGS[f"ON-{f}"] = ON - {f}

if __name__ == "__main__":
    res = {}; trade_dump = {}
    for cname, flt in CONFIGS.items():
        PB, PS = pass_all(flt)
        for mode in MODES:
            for cap in (False, True):
                tr = select(PB, PS, mode, cap)
                ks = (0.35, 0.40, 0.50) if cname == "ON" else (0.40,)
                for k in ks:
                    s1 = [simulate(t, k, 1) for t in tr]
                    for ex in (1, 2, 3):
                        sx = s1 if ex == 1 else [simulate(t, k, ex) for t in tr]
                        for sizing in (1, 2):
                            for slip in (0.0005, 0.0010):
                                key = f"{cname}|{mode}|{'cap' if cap else 'uncap'}|k{k}|x{ex}|m{sizing}|s{slip}"
                                rows = run(tr, s1, sx, sizing, slip, k)
                                res[key] = metrics(rows)
                                if cname == "ON" and k == 0.40 and slip == 0.0005:
                                    trade_dump[key] = [(days[r["d"]], syms[r["i"]], r["s"], r["m"], round(r["net"], 1), round(r["gross"], 1), SEC[r["i"]]) for r in rows]
                print(cname, mode, cap, len(tr), round(time.time() - t0), "s", flush=True)
    json.dump(res, open(f"{OUTP}/results.json", "w"))
    json.dump(trade_dump, open(f"{OUTP}/trades_on.json", "w"))
    print("done", len(res))
