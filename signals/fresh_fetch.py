#!/usr/bin/env python3
"""One-off data pull for an independent re-check of every rule (requested 1 Jan 2027).
Downloads from Yahoo, for the 111 large caps + NIFTY: daily bars (3 years) and 5-minute bars (60 days, the most
Yahoo keeps). Writes signals/fresh/daily.csv.gz and signals/fresh/m5.csv.gz (sym, t, o, h, l, c, v)."""
import csv, gzip, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E  # noqa: E402

OUT = os.path.join(HERE, "fresh")
os.makedirs(OUT, exist_ok=True)
syms = list(E.CORE) + [E.NIFTY]
y = E.Yahoo()
for name, fn in (("daily", y.daily), ("m5", y.m5)):
    data = E.fetch_all(fn, syms)
    n = 0
    with gzip.open(os.path.join(OUT, f"{name}.csv.gz"), "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sym", "t", "o", "h", "l", "c", "v"])
        for s in syms:
            for b in data.get(s) or []:
                w.writerow([s, b["t"].isoformat(), round(b["o"], 4), round(b["h"], 4), round(b["l"], 4), round(b["c"], 4), b["v"]])
                n += 1
    print(f"{name}: {n} bars, {sum(1 for s in syms if data.get(s))}/{len(syms)} symbols")
print("errors:", y.errors[:10])
