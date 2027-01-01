#!/usr/bin/env python3
"""Permanent price archive in the repo, so data is fetched once and kept (Yahoo only keeps 60 days of 5-minute and
2 years of hourly bars).

    nifty-data-archive/daily/YYYY.csv.gz   daily bars, all symbols (Yahoo's official open/close)
    nifty-data-archive/1h/YYYY.csv.gz      hourly bars
    nifty-data-archive/5m/YYYY-MM.csv.gz   5-minute bars
    columns: sym, t (ISO, IST), o, h, l, c, v

Symbols: the board's universe (111 large caps + NIFTY Midcap 150) + NIFTY 50 and BANK NIFTY indices.
    python signals/archive.py --full     one-time: daily since listing, 2 years hourly, 60 days 5-minute
    python signals/archive.py            weekly top-up (run by mac/agent.py on weekends)
New bars are merged in; a (sym, t) already stored is overwritten only by a newer download. Completed daily bars
that disagree >1% with the Mac's minute files are rebuilt from them (engine.repair_daily), because Yahoo's most
recent daily candles are sometimes wrong or missing. Only files whose contents changed are rewritten.
"""
import csv
import gzip
import io
import os
import sys
from datetime import timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import engine as E  # noqa: E402

ROOT = os.path.join(REPO, "nifty-data-archive")
SYMS = list(E.UNIVERSE) + [E.NIFTY, "^NSEBANK"]
COLS = ["sym", "t", "o", "h", "l", "c", "v"]
KIND = {  # name: (interval, range on --full, range on top-up, file key from ISO time)
    "daily": ("1d", "all", "3mo", lambda t: t[:4]),
    "1h": ("60m", "730d", "60d", lambda t: t[:4]),
    "5m": ("5m", "60d", "60d", lambda t: t[:7]),
}


def read(path):
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt") as f:
        return {(r["sym"], r["t"]): r for r in csv.DictReader(f)}


def write(path, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    for k in sorted(rows):
        w.writerow(rows[k])
    data = buf.getvalue().encode()
    if os.path.exists(path):
        with gzip.open(path, "rb") as f:
            if f.read() == data:
                return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as f:   # mtime=0: identical data -> identical file (no git churn)
        f.write(data)
    return True


def main(full):
    y = E.Yahoo()
    today = E.now_ist().date()
    summary = []
    for name, (interval, rng_full, rng_up, key) in KIND.items():
        rng = rng_full if full else rng_up
        data = E.fetch_all(lambda s: y.chart(s, interval, rng), SYMS)
        if name == "daily":
            try:
                E.repair_daily(data, today)
            except Exception as e:
                print("repair skipped:", e)
        groups = {}
        n_new = 0
        for s, bars in data.items():
            for b in bars or []:
                if name == "daily" and b["t"].date() >= today:
                    continue  # today's daily bar is still forming
                if name != "daily" and b["t"].date() >= today and E.now_ist().hour < 16:
                    continue  # today's intraday bars are incomplete until the close
                t = b["t"].isoformat()
                groups.setdefault(key(t), {})[(s, t)] = dict(sym=s, t=t, o=round(b["o"], 4), h=round(b["h"], 4),
                                                           l=round(b["l"], 4), c=round(b["c"], 4), v=int(b["v"] or 0))
                n_new += 1
        changed = 0
        if full:   # drop files the new download no longer produces (e.g. old monthly-bar years)
            for f in os.listdir(os.path.join(ROOT, name)) if os.path.isdir(os.path.join(ROOT, name)) else []:
                if f.endswith(".csv.gz") and f[:-7] not in groups:
                    os.remove(os.path.join(ROOT, name, f))
        for k, rows in groups.items():
            path = os.path.join(ROOT, name, f"{k}.csv.gz")
            old = {} if full else read(path)   # --full rebuilds files from scratch
            old.update(rows)
            changed += write(path, old)
        got = sum(1 for s in SYMS if data.get(s))
        summary.append(f"{name}: {n_new} bars from {got}/{len(SYMS)} symbols, {changed} file(s) changed")
    print("; ".join(summary))
    if y.errors:
        print("errors:", y.errors[:8])


if __name__ == "__main__":
    main("--full" in sys.argv)
