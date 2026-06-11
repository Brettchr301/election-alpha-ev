#!/usr/bin/env python
"""
ACQUISITION: kalshi-historical
Pull Kalshi HISTORICAL political/election market data via the PUBLIC (no-auth)
historical API tier:  https://external-api.kalshi.com/trade-api/v2/historical/...

WHY THIS WORKS NOW (vs the prior NULL probe in collector_b_kalshi_predictit.py):
  The earlier probe hit the LIVE endpoints (api.elections.kalshi.com .../markets,
  .../candlesticks) which PURGE settled election market objects -> 0 rows.
  Kalshi has since exposed a separate HISTORICAL tier: data older than a rolling
  ~3-month live window moves to /historical/* endpoints, which DO return the
  settled markets, their per-trade fills, and 1-minute candlesticks. No auth.

  Live-window cutoff (from /historical/cutoff): printed at runtime. As of 2026-06-05
  it is 2026-04-06 (i.e. ~2 months back; "target window for live data is 3 months").
  Anything settled on/before the cutoff is in the historical tier and reachable here.

WHAT WE GRAB (capped ~20 matched election series):
  per series  -> /historical/markets?series_ticker=...   (settled market objects + result)
  per market  -> /historical/markets/{ticker}/candlesticks  period_interval=1 (1-MINUTE)
  per market  -> /historical/trades?ticker=...              (TRADE/FILL level, paginated)

OUTPUT (single tidy parquet, long form, both candlesticks + trades stacked):
  data/kalshi_hist_sample.parquet
  rec_type='candle' rows carry as_of/yes_price/yes_bid/yes_ask/volume/open_interest
  rec_type='trade'  rows carry as_of/yes_price/count/taker_side
  every row carries the resolved label (result) + close_time -> leakage-safe joinable.

HONESTY: no fabrication. Endpoints probed live; failures logged per series. Partial OK.
"""
from __future__ import annotations
import requests, json, time, sys, io
from pathlib import Path
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(r".")
OUT  = HERE / "data" / "kalshi_hist_sample.parquet"
LOG  = HERE / "data" / "kalshi_hist_acquire_log.json"

EXT = "https://external-api.kalshi.com/trade-api/v2"

S = requests.Session()
S.headers.update({"User-Agent": "election-alpha-research/1.0"})

# ~20 matched political/ELECTION series (diverse: state pres winners, margins,
# chamber control, intl elections). All confirmed to have historical settled markets.
SERIES = [
    # presidential state winners (2024)
    "PRESPARTYPA", "PRESPARTYMI", "PRESPARTYNC", "PRESPARTYAZ", "PRESPARTYNE2", "PRESPARTYME2",
    # presidential national
    "PRES", "PRESPARTYFULL", "POPVOTE",
    # margin-of-victory (swing states)
    "POPVOTEMOVPA", "POPVOTEMOVNV", "POPVOTEMOVGA", "POPVOTEMOVWI", "POPVOTEMOVNC", "POPVOTEMOVFL",
    # chamber control / margins
    "SENATEMOV", "HOUSEMOV",
    # international elections
    "KXCANADAPARTY", "KXGERMANYPARTY", "KXIRELANDPARTY", "KXAUSTRALIA",
]

def get(url, params=None, tries=4):
    last = None
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2.0 * (i + 1)); last = "429"; continue
            return r
        except Exception as e:
            last = str(e); time.sleep(1.5 * (i + 1))
    print(f"  [warn] GET failed {url} params={params} :: {last}", flush=True)
    return None

def f(x):
    try: return float(x)
    except Exception: return None

def main():
    print("=" * 70); print("KALSHI HISTORICAL ACQUISITION (public /historical tier)"); print("=" * 70)

    # 1) cutoff (live-window boundary)
    rc = get(EXT + "/historical/cutoff")
    cutoff = rc.json() if (rc and rc.ok) else {}
    print("CUTOFF (live-window boundary):", json.dumps(cutoff))
    market_cutoff = cutoff.get("market_settled_ts")

    rows = []
    series_report = []

    for tk in SERIES:
        rep = {"series": tk, "settled_markets": 0, "candle_rows": 0, "trade_rows": 0,
               "earliest_candle": None, "result_dist": {}, "note": ""}
        rm = get(EXT + "/historical/markets", params={"series_ticker": tk, "limit": 200})
        mks = rm.json().get("markets", []) if (rm and rm.ok) else []
        settled = [m for m in mks if m.get("result") in ("yes", "no")]
        rep["settled_markets"] = len(settled)
        if not settled:
            rep["note"] = f"no settled historical markets (status={rm.status_code if rm else 'ERR'})"
            series_report.append(rep); print(f"[{tk}] {rep['note']}"); continue

        s_candles = s_trades = 0
        earliest = None
        for m in settled:
            mt = m.get("ticker")
            result = m.get("result")
            close_time = m.get("close_time")
            open_time = m.get("open_time")
            close_dt = pd.to_datetime(close_time, errors="coerce", utc=True)
            rep["result_dist"][result] = rep["result_dist"].get(result, 0) + 1

            # ---- 1-MINUTE candlesticks ----
            # API caps each 1-min request at 500 candlesticks == 500-minute range.
            # Chunk across the market's open->close window in 500-min (30000s) windows.
            # Safety cap on chunks/market so a multi-month market can't explode the run.
            open_ts = int(pd.to_datetime(open_time, errors="coerce", utc=True).timestamp()) \
                if pd.notna(pd.to_datetime(open_time, errors="coerce", utc=True)) else (int(time.time()) - 200 * 86400)
            close_ts = int(close_dt.timestamp()) if pd.notna(close_dt) else int(time.time())
            WIN = 500 * 60  # 30000s == 500 one-minute candles (the hard API max)
            cands = []
            cur = open_ts; chunks = 0
            while cur < close_ts and chunks < 600:
                cc = get(EXT + f"/historical/markets/{mt}/candlesticks",
                         params={"start_ts": cur, "end_ts": min(cur + WIN, close_ts), "period_interval": 1})
                if cc and cc.ok:
                    cands.extend(cc.json().get("candlesticks", []))
                cur += WIN; chunks += 1
                time.sleep(0.05)
            for c in cands:
                ts = pd.to_datetime(c.get("end_period_ts"), unit="s", errors="coerce", utc=True)
                if pd.isna(ts): continue
                # leakage-safe: drop candle ending at/after market close (resolution)
                if pd.notna(close_dt) and ts >= close_dt: continue
                px = c.get("price", {}) or {}
                yb = c.get("yes_bid", {}) or {}
                ya = c.get("yes_ask", {}) or {}
                yes_close = f(px.get("close"))
                rows.append({
                    "rec_type": "candle", "platform": "kalshi", "is_play_money": False,
                    "series_ticker": tk, "market_ticker": mt, "question": m.get("title") or m.get("subtitle") or "",
                    "as_of": ts, "close_time": close_dt, "open_time": pd.to_datetime(open_time, errors="coerce", utc=True),
                    "result": result, "yes_label": 1 if result == "yes" else 0,
                    "yes_price": yes_close, "yes_bid": f(yb.get("close")), "yes_ask": f(ya.get("close")),
                    "yes_mean": f(px.get("mean")), "volume": f(c.get("volume")),
                    "open_interest": f(c.get("open_interest")),
                    "count": None, "taker_side": None, "trade_id": None,
                })
                s_candles += 1
                if earliest is None or ts < earliest: earliest = ts
            time.sleep(0.15)

            # ---- TRADE / FILL level (paginated) ----
            cursor = None; pages = 0
            while pages < 60:  # safety cap per market
                params = {"ticker": mt, "limit": 1000}
                if cursor: params["cursor"] = cursor
                rt = get(EXT + "/historical/trades", params=params)
                if not (rt and rt.ok): break
                tj = rt.json()
                trades = tj.get("trades", [])
                for t in trades:
                    ts = pd.to_datetime(t.get("created_time"), errors="coerce", utc=True)
                    if pd.isna(ts): continue
                    if pd.notna(close_dt) and ts >= close_dt: continue  # leakage-safe
                    rows.append({
                        "rec_type": "trade", "platform": "kalshi", "is_play_money": False,
                        "series_ticker": tk, "market_ticker": mt, "question": m.get("title") or m.get("subtitle") or "",
                        "as_of": ts, "close_time": close_dt, "open_time": pd.to_datetime(open_time, errors="coerce", utc=True),
                        "result": result, "yes_label": 1 if result == "yes" else 0,
                        "yes_price": f(t.get("yes_price_dollars")), "yes_bid": None, "yes_ask": None,
                        "yes_mean": None, "volume": None, "open_interest": None,
                        "count": f(t.get("count_fp")), "taker_side": t.get("taker_side"),
                        "trade_id": t.get("trade_id"),
                    })
                    s_trades += 1
                    if earliest is None or ts < earliest: earliest = ts
                cursor = tj.get("cursor")
                pages += 1
                if not cursor or not trades: break
                time.sleep(0.1)
            time.sleep(0.1)

        rep["candle_rows"] = s_candles
        rep["trade_rows"] = s_trades
        rep["earliest_candle"] = str(earliest) if earliest is not None else None
        series_report.append(rep)
        print(f"[{tk}] settled={len(settled)} candles={s_candles} trades={s_trades} "
              f"earliest={rep['earliest_candle']} results={rep['result_dist']}", flush=True)

    # ---- assemble + integrity gates ----
    df = pd.DataFrame(rows)
    if not df.empty:
        # leakage gate: no row at/after resolution
        bad = df["close_time"].notna() & (df["as_of"] >= df["close_time"])
        assert not bad.any(), f"LOOKAHEAD LEAK: {int(bad.sum())} rows as_of>=close_time"
        # price sanity 0..1
        df.loc[df["yes_price"].notna() & (df["yes_price"] > 1), "yes_price"] /= 100.0
        df.to_parquet(OUT, index=False)

    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cutoff_live_window": cutoff,
        "series_attempted": len(SERIES),
        "series_with_data": sum(1 for r in series_report if r["candle_rows"] or r["trade_rows"]),
        "total_rows": len(df),
        "candle_rows": int((df["rec_type"] == "candle").sum()) if not df.empty else 0,
        "trade_rows": int((df["rec_type"] == "trade").sum()) if not df.empty else 0,
        "unique_markets": int(df["market_ticker"].nunique()) if not df.empty else 0,
        "earliest_as_of": str(df["as_of"].min()) if not df.empty else None,
        "latest_as_of": str(df["as_of"].max()) if not df.empty else None,
        "per_series": series_report,
    }
    LOG.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 70 + "\nRESULTS\n" + "=" * 70)
    print(f"OUTPUT: {OUT}")
    print(f"live-window cutoff (market_settled_ts): {market_cutoff}")
    print(f"total rows={report['total_rows']:,}  candles={report['candle_rows']:,}  trades={report['trade_rows']:,}")
    print(f"unique markets={report['unique_markets']}  series_with_data={report['series_with_data']}/{len(SERIES)}")
    print(f"earliest as_of={report['earliest_as_of']}  latest as_of={report['latest_as_of']}")
    print(f"log: {LOG}")

if __name__ == "__main__":
    main()
