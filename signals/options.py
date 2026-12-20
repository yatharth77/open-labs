"""Options context for the live tracker (no orders, no live option prices).

For every stock that has a signal on the page, the scanner adds:
  lot  - NSE lot size
  iv   - volatility estimate (average of 20- and 60-day historical volatility), used by the page
         to estimate option premiums with Black-Scholes
  exp  - listed monthly expiries -> available strikes (only strikes within +-30% of the price)

Lot sizes, expiries and strikes come from Zerodha's public instrument list
(https://api.kite.trade/instruments/NFO, no login). It is downloaded at most once a day and
cached outside the repo. If the download fails, the last cache is used; if there is none, the
page falls back to signals/data/lots.json and computed expiries/strikes.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import urllib.request
from pathlib import Path

NFO_URL = "https://api.kite.trade/instruments/NFO"
CACHE = Path(os.environ.get("OPENLABS_CACHE", Path.home() / ".openlabs-signals")) / "nfo_meta.json"


def _download(ssl_ctx):
    req = urllib.request.Request(NFO_URL, headers={"User-Agent": "open-labs-signals/1.0"})
    with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as r:
        return r.read().decode("utf-8", "replace")


def parse_nfo(text, names):
    """CSV text -> {name: {"lot": int, "exp": {"YYYY-MM-DD": [strikes]}}} for stock options in `names`."""
    names = set(names)
    meta = {}
    for row in csv.DictReader(io.StringIO(text)):
        if row.get("instrument_type") != "CE" or row.get("segment") != "NFO-OPT":
            continue
        n = row["name"].strip('"')
        if n not in names:
            continue
        m = meta.setdefault(n, {"lot": int(float(row["lot_size"])), "exp": {}})
        m["exp"].setdefault(row["expiry"], set()).add(float(row["strike"]))
    for m in meta.values():
        m["exp"] = {e: sorted(v) for e, v in sorted(m["exp"].items())}
    return meta


def nfo_meta(names, today, ssl_ctx, errors=None):
    """Lot sizes/expiries/strikes, refreshed once a day; stale cache if the download fails."""
    cache = {}
    try:
        cache = json.loads(CACHE.read_text())
    except Exception:
        pass
    if cache.get("date") == str(today) and cache.get("meta"):
        return cache["meta"]
    try:
        meta = parse_nfo(_download(ssl_ctx), names)
        if len(meta) < 20:
            raise ValueError(f"only {len(meta)} stocks in the instrument list")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps({"date": str(today), "meta": meta}, separators=(",", ":")))
        return meta
    except Exception as e:
        if errors is not None:
            errors.append(f"options instrument list: {e}"[:160])
        return cache.get("meta", {})


def hist_vol(bars):
    """Annualised volatility: mean of 20- and 60-session close-to-close volatility, clamped 15-80%."""
    c = [b["c"] for b in bars if b.get("c")]
    r = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i - 1] > 0 and c[i] > 0]
    vols = []
    for n in (20, 60):
        x = r[-n:]
        if len(x) >= max(10, n // 2):
            m = sum(x) / len(x)
            vols.append(math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)) * math.sqrt(250))
    if not vols:
        return None
    return round(min(0.80, max(0.15, sum(vols) / len(vols))), 4)


def options_block(signals, daily, meta, today):
    """{sym: {lot, iv, exp}} for the stocks shown on the page."""
    out = {}
    for sym in sorted({s["sym"] for s in signals}):
        m = meta.get(sym)
        bars = daily.get(sym) or []
        px = bars[-1]["c"] if bars else None
        entry = dict(iv=hist_vol(bars))
        if m:
            entry["lot"] = m["lot"]
            ref = px or next((s["entry"] for s in signals if s["sym"] == sym), None)
            entry["exp"] = {e: [k for k in ks if not ref or 0.7 * ref <= k <= 1.3 * ref]
                            for e, ks in m["exp"].items() if e >= str(today)}
        out[sym] = entry
    return out
