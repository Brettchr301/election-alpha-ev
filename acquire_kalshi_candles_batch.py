#!/usr/bin/env python
"""
RESUMABLE batched 1-min candlestick puller. Processes markets in small batches,
writing each batch's candles to data/_kalshi_candles_parts/<market>.parquet so a
killed run loses nothing and re-runs skip finished markets. Final merge step folds
all parts + the trade parquet into data/kalshi_hist_sample.parquet.

Usage:
  python acquire_kalshi_candles_batch.py fetch    # idempotent, run repeatedly till done
  python acquire_kalshi_candles_batch.py merge    # fold parts into the sample parquet
"""
from __future__ import annotations
import requests, sys, time, json
from pathlib import Path
import pandas as pd

HERE = Path(r".")
OUT  = HERE / "data" / "kalshi_hist_sample.parquet"
PARTS = HERE / "data" / "_kalshi_candles_parts"
PARTS.mkdir(parents=True, exist_ok=True)
EXT = "https://external-api.kalshi.com/trade-api/v2"
S = requests.Session(); S.headers.update({"User-Agent": "election-alpha-research/1.0"})

def get(url, params=None, tries=4):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429: time.sleep(2.0 * (i + 1)); continue
            return r
        except Exception: time.sleep(1.0 * (i + 1))
    return None

def f(x):
    try: return float(x)
    except Exception: return None

def market_windows():
    ex = pd.read_parquet(OUT, columns=["rec_type","series_ticker","market_ticker","question",
                                       "close_time","open_time","result","yes_label","as_of"])
    tr = ex[ex["rec_type"] == "trade"]
    act = tr.groupby("market_ticker")["as_of"].agg(["min","max"]).rename(
        columns={"min":"first_trade","max":"last_trade"})
    mk = (ex[["series_ticker","market_ticker","question","close_time","open_time","result","yes_label"]]
          .drop_duplicates("market_ticker").merge(act, on="market_ticker", how="left"))
    return mk.to_dict("records")

def fetch():
    markets = market_windows()
    done = {p.stem for p in PARTS.glob("*.parquet")}
    todo = [m for m in markets if m["market_ticker"] not in done]
    print(f"markets total={len(markets)} done={len(done)} todo={len(todo)}", flush=True)
    WIN = 500 * 60
    for m in todo:
        mt = m["market_ticker"]
        close_dt = pd.to_datetime(m["close_time"], utc=True)
        open_dt = pd.to_datetime(m["open_time"], utc=True)
        ft = pd.to_datetime(m.get("first_trade"), utc=True)
        lt = pd.to_datetime(m.get("last_trade"), utc=True)
        # End at last trade (+1h) or close. Start: bound to the FINAL active window
        # to keep 1-min candle volume tractable -> max LOOKBACK_DAYS before end, but
        # never before first trade or open. This captures the price-discovery window
        # (where any micro-edge would live) at 1-min granularity without unbounded scans.
        LOOKBACK_DAYS = 7
        end_dt = min(close_dt, lt + pd.Timedelta(hours=1)) if pd.notna(lt) and pd.notna(close_dt) else (close_dt if pd.notna(close_dt) else lt)
        floor_dt = max([d for d in [open_dt, ft] if pd.notna(d)], default=end_dt - pd.Timedelta(days=LOOKBACK_DAYS))
        start_dt = max(floor_dt, end_dt - pd.Timedelta(days=LOOKBACK_DAYS))
        open_ts = int(start_dt.timestamp()); close_ts = int(end_dt.timestamp())
        rows = []; cur = open_ts; chunks = 0
        while cur < close_ts and chunks < 120:
            cc = get(EXT + f"/historical/markets/{mt}/candlesticks",
                     params={"start_ts": cur, "end_ts": min(cur + WIN, close_ts), "period_interval": 1})
            if cc and cc.ok:
                for c in cc.json().get("candlesticks", []):
                    ts = pd.to_datetime(c.get("end_period_ts"), unit="s", utc=True)
                    if pd.isna(ts) or (pd.notna(close_dt) and ts >= close_dt): continue
                    px = c.get("price", {}) or {}; yb = c.get("yes_bid", {}) or {}; ya = c.get("yes_ask", {}) or {}
                    rows.append({
                        "rec_type":"candle","platform":"kalshi","is_play_money":False,
                        "series_ticker":m["series_ticker"],"market_ticker":mt,"question":m["question"],
                        "as_of":ts,"close_time":close_dt,"open_time":open_dt,
                        "result":m["result"],"yes_label":m["yes_label"],
                        "yes_price":f(px.get("close")),"yes_bid":f(yb.get("close")),"yes_ask":f(ya.get("close")),
                        "yes_mean":f(px.get("mean")),"volume":f(c.get("volume")),
                        "open_interest":f(c.get("open_interest")),
                        "count":None,"taker_side":None,"trade_id":None})
            cur += WIN; chunks += 1
        pd.DataFrame(rows).to_parquet(PARTS / f"{mt}.parquet", index=False)
        print(f"  {mt} candles={len(rows)} chunks={chunks}", flush=True)
    print("FETCH_DONE", flush=True)

def merge():
    parts = list(PARTS.glob("*.parquet"))
    cdfs = [pd.read_parquet(p) for p in parts]
    cdfs = [c for c in cdfs if len(c)]
    cdf = pd.concat(cdfs, ignore_index=True) if cdfs else pd.DataFrame()
    ex = pd.read_parquet(OUT)
    ex = ex[ex["rec_type"] != "candle"]  # drop any prior candles to avoid dupes
    if len(cdf):
        cdf.loc[cdf["yes_price"].notna() & (cdf["yes_price"] > 1), "yes_price"] /= 100.0
    merged = pd.concat([ex, cdf], ignore_index=True) if len(cdf) else ex
    bad = merged["close_time"].notna() & (merged["as_of"] >= merged["close_time"])
    assert not bad.any(), f"LOOKAHEAD {int(bad.sum())}"
    merged.to_parquet(OUT, index=False)
    print(f"MERGED rows={len(merged):,} candles={int((merged['rec_type']=='candle').sum()):,} "
          f"trades={int((merged['rec_type']=='trade').sum()):,} parts={len(parts)}", flush=True)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    (fetch if mode == "fetch" else merge)()
