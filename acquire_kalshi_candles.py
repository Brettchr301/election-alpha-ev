#!/usr/bin/env python
"""
Candlestick-only companion to acquire_kalshi_hist.py.
Trades were already pulled into data/kalshi_hist_sample.parquet (497K rows). This
pass adds 1-MINUTE candlesticks for the SAME settled markets and merges them in,
so we don't re-pull the large trade set. 1-min candles require 500-min chunked
requests (API hard max = 500 candlesticks/request). Leakage-safe (drop >= close).
"""
from __future__ import annotations
import requests, json, time, sys, io
from pathlib import Path
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
HERE = Path(r".")
OUT  = HERE / "data" / "kalshi_hist_sample.parquet"
LOG  = HERE / "data" / "kalshi_hist_acquire_log.json"
EXT  = "https://external-api.kalshi.com/trade-api/v2"

S = requests.Session(); S.headers.update({"User-Agent": "election-alpha-research/1.0"})

def get(url, params=None, tries=4):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429: time.sleep(2.0 * (i + 1)); continue
            return r
        except Exception: time.sleep(1.2 * (i + 1))
    return None

def f(x):
    try: return float(x)
    except Exception: return None

def main():
    existing = pd.read_parquet(OUT)
    print(f"existing rows={len(existing):,} (trades={int((existing['rec_type']=='trade').sum()):,})")
    # per-market ACTIVE window from the trades we already have -> bound candle scan
    # to where trading actually happened (avoids hundreds of empty pre-open chunks).
    tr = existing[existing["rec_type"] == "trade"]
    act = tr.groupby("market_ticker")["as_of"].agg(["min", "max"]).rename(
        columns={"min": "first_trade", "max": "last_trade"})
    markets = (existing[["series_ticker", "market_ticker", "question", "close_time", "open_time",
                         "result", "yes_label"]]
               .drop_duplicates("market_ticker")
               .merge(act, on="market_ticker", how="left").to_dict("records"))
    print(f"settled markets to fetch 1-min candles for: {len(markets)}")

    rows = []
    WIN = 500 * 60
    for i, m in enumerate(markets):
        mt = m["market_ticker"]
        close_dt = pd.to_datetime(m["close_time"], utc=True)
        open_dt = pd.to_datetime(m["open_time"], utc=True)
        ft = pd.to_datetime(m.get("first_trade"), utc=True)
        lt = pd.to_datetime(m.get("last_trade"), utc=True)
        # start candle scan ~1 day before first trade (or open), end ~1h after last trade (or close)
        start_dt = open_dt
        if pd.notna(ft):
            cand_start = ft - pd.Timedelta(days=1)
            start_dt = max(open_dt, cand_start) if pd.notna(open_dt) else cand_start
        end_dt = close_dt
        if pd.notna(lt):
            cand_end = lt + pd.Timedelta(hours=1)
            end_dt = min(close_dt, cand_end) if pd.notna(close_dt) else cand_end
        open_ts = int(start_dt.timestamp()) if pd.notna(start_dt) else int(time.time()) - 200 * 86400
        close_ts = int(end_dt.timestamp()) if pd.notna(end_dt) else int(time.time())
        cur = open_ts; chunks = 0; got = 0
        while cur < close_ts and chunks < 700:
            cc = get(EXT + f"/historical/markets/{mt}/candlesticks",
                     params={"start_ts": cur, "end_ts": min(cur + WIN, close_ts), "period_interval": 1})
            if cc and cc.ok:
                for c in cc.json().get("candlesticks", []):
                    ts = pd.to_datetime(c.get("end_period_ts"), unit="s", utc=True)
                    if pd.isna(ts) or (pd.notna(close_dt) and ts >= close_dt): continue
                    px = c.get("price", {}) or {}; yb = c.get("yes_bid", {}) or {}; ya = c.get("yes_ask", {}) or {}
                    rows.append({
                        "rec_type": "candle", "platform": "kalshi", "is_play_money": False,
                        "series_ticker": m["series_ticker"], "market_ticker": mt, "question": m["question"],
                        "as_of": ts, "close_time": close_dt, "open_time": open_dt,
                        "result": m["result"], "yes_label": m["yes_label"],
                        "yes_price": f(px.get("close")), "yes_bid": f(yb.get("close")), "yes_ask": f(ya.get("close")),
                        "yes_mean": f(px.get("mean")), "volume": f(c.get("volume")),
                        "open_interest": f(c.get("open_interest")),
                        "count": None, "taker_side": None, "trade_id": None,
                    })
                    got += 1
            cur += WIN; chunks += 1
            time.sleep(0.04)
        if (i + 1) % 10 == 0 or got:
            print(f"  [{i+1}/{len(markets)}] {mt} candles={got}", flush=True)

    cdf = pd.DataFrame(rows)
    print(f"new candle rows={len(cdf):,}")
    if not cdf.empty:
        cdf.loc[cdf["yes_price"].notna() & (cdf["yes_price"] > 1), "yes_price"] /= 100.0
        merged = pd.concat([existing, cdf], ignore_index=True)
        bad = merged["close_time"].notna() & (merged["as_of"] >= merged["close_time"])
        assert not bad.any(), f"LOOKAHEAD LEAK: {int(bad.sum())}"
        merged.to_parquet(OUT, index=False)
        print(f"MERGED total rows={len(merged):,}  candles={int((merged['rec_type']=='candle').sum()):,}  "
              f"trades={int((merged['rec_type']=='trade').sum()):,}")
        # update log
        try:
            rep = json.loads(LOG.read_text(encoding="utf-8"))
            rep["candle_rows"] = int((merged["rec_type"] == "candle").sum())
            rep["trade_rows"] = int((merged["rec_type"] == "trade").sum())
            rep["total_rows"] = len(merged)
            rep["earliest_as_of"] = str(merged["as_of"].min())
            rep["latest_as_of"] = str(merged["as_of"].max())
            LOG.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        except Exception as e:
            print("log update skipped:", e)

if __name__ == "__main__":
    main()
