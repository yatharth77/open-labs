# Handoff: full index-options intraday test (start a new chat with this file)

**Paste this file into a new chat and say: "Run this."**
The new chat must be able to reach `huggingface.co`. It was allowed in settings on 23 Dec 2026, and the setting only applies to new chats.

## Who / context
- User: Yatharth (Bangalore). Trades on Zerodha. Learning options.
- Repo: `yatharth77/open-labs` (GitHub Pages research site plus the Live Signals dashboard).
  - Read `CONTEXT.md` in the repo first; it holds all past decisions.
  - Clone the repo and attach it in the new chat.
- Rules that always apply:
  - Claude never places, changes or cancels orders. It only scans and explains.
  - Every finance answer ends with: *Not SEBI-registered; not advice.*
  - Never commit `.env` or secrets.
  - Personal positions stay out of the public repo.

## What's already known (don't redo)
1. **Daytime-down drift.** Over 2015–2026, NIFTY 50 open→close compounded to −87%, while close→open compounded to +2,094%.
   - Across 107 F&O large caps: −0.11% per day intraday, +0.17% per day overnight. 105 of 107 stocks have a negative intraday drift.
   - On the 2021–26 index data: NIFTY −56% / +261%, BANKNIFTY −41% / +183%, SENSEX −36% / +106% (intraday vs overnight).
2. **Intraday stock ideas tested and rejected:**
   - Spike fade.
   - Rise then red candles.
   - Early-drop continuation.
   - Dip-and-recover in an uptrend: 31–37% won, every version loses.
   - Momentum MIS scanner spec: 864 configurations, verdict KILL, best net PF 1.12.
   - Small-target scalps (+0.25% / +0.35%), 5.5M simulated entries: no condition is profitable after 0.05% costs. Even the ML model's top 0.2% only breaks even on 2022–26.
   - Scripts are in `research/momentum/`. Raw arrays were in `/home/claude/mom/` in the old chat and are not in the repo.
3. **Index options on expiry days only** (from the compact export in `claude_data/`; script `research/momentum/index_options_intraday.py`). ATM = the closest OTM strike to the 09:15 open. ₹ per lot after costs.
   - **Buying options loses** everywhere. Example: NIFTY buy PE 09:20→15:15 averages −₹231 per lot with 34% wins.
   - **Selling the ATM CE at 09:15 with a fixed +20-point stop wins in every year**:

     | Index | Avg per lot | Max drawdown | Years profitable |
     |---|---|---|---|
     | NIFTY | +₹576 | ₹9.9k | 6/6 |
     | BANKNIFTY | +₹773 | — | 6/6 |
     | SENSEX | +₹527 | — | 4/4 |

   - With stop fills 50% worse, NIFTY still makes +₹274 per lot.
   - Selling the PE does much worse: NIFTY +₹139, 4/6 years.
   - Limits of that test:
     - It covers **expiry sessions only**.
     - Snapshot prices only (`px_0920` … `px_1515`).
     - Stops are timed from the `slX_hit_time` columns, which apply to the 09:15 entry only.

## The task
Use the full 1-minute Hugging Face dataset `thetrademarkk/india-index-options-1m` (index plus option candles for NIFTY, BANKNIFTY and SENSEX). How to download and load it is already worked out in `options_lab.py` (`hf_hub_download`, `REPO = "thetrademarkk/india-index-options-1m"`, `norm_opt`). Install `huggingface_hub` and `pyarrow` with `pip install --break-system-packages`.

Test on **every trading day**, not just expiry days, using minute-by-minute option prices:

1. **Strategies:** enter at 09:15 (mid of the 09:15 candle) and at 09:20 (close); exit at 11:00, 13:00, 15:15, or on the stop.
   - Sell ATM CE (and 0.5% / 1% OTM).
   - Sell ATM PE (as the control).
   - Short straddle.
   - Buy ATM PE; buy ATM CE (control).
   - Sell CE only after a gap-up ≥ 0.3% (this matches the 9:20 gap-fade short on stocks).
2. **Stops, checked on every minute's high:**
   - Fixed points: NIFTY 10/20/30, BANKNIFTY and SENSEX 30/50/80.
   - Premium multiples: 1.5× and 2×.
   - If a bar crosses the stop, fill at max(stop, bar open). Also run with an extra +25% and +50% stop slippage.
3. **Expiry distance:** always trade the nearest weekly expiry. Split the results by days-to-expiry (0, 1, 2, 3+), because expiry-day theta is very different from Monday theta.
4. **Costs per unit:**
   - Slippage: NIFTY 0.5 pt per side; BANKNIFTY and SENSEX 1.5 pt per side.
   - STT 0.1% of sell premium.
   - Exchange + SEBI + GST ≈ 0.06% of premium on both legs.
   - ₹40 brokerage per round trip per lot.
   - Current lots: NIFTY 65, BANKNIFTY 30, SENSEX 20.
5. **Rule regimes:** split before and after **20 Nov 2024**, when SEBI cut weekly expiries to one per exchange and BANKNIFTY moved to monthly-only. Report the post-Nov-2024 numbers separately, since those are what's tradable today.
6. **Report per strategy:**
   - Trades, win %, average ₹ per lot, total, worst day.
   - Max drawdown (₹ per lot), longest losing streak.
   - Years profitable; 2025–26 only.
   - P95 / P99 worst day.
   - Margin needed (an approximate SPAN figure is fine: ~₹1–1.5 lakh per NIFTY lot for a short ATM option).
   - Return on margin per year.
7. **Verdict per strategy: TRADE / SIMPLIFY / KILL.** Default to KILL unless:
   - average > 0 after +50% stop slippage, **and**
   - profitable in ≥ 75% of years and post-Nov-2024, **and**
   - max drawdown < 25% of margin, **and**
   - ≥ 300 trades.

## Deliverable
- A new tab on the research site: `index_options_intraday_report.html`, added with `python add_report_tab.py <file> "Index options intraday"`.
- Commit and push to `yatharth77/open-labs` (the user has approved pushes to their own repo).
- Also commit the analysis script under `research/momentum/`.
- In chat, give a short summary: what works, what doesn't, and the honest risks:
  - NSE allows only SL-limit orders on options, not SL-market, so a fast spike can jump a stop.
  - A short call's loss has no cap.
- Put "Not SEBI-registered; not advice" at the end.
