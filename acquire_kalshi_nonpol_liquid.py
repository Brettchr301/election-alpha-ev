#!/usr/bin/env python
"""
ACQUISITION: kalshi-nonpol-liquid (cross-domain liquid subset)
Pull 1-min candlesticks (yes_bid / yes_ask = the fillable quote) for a tractable,
high-liquidity subset of NON-political Kalshi markets so the cross-domain
calibration-transfer signal can be scored against ACHIEVABLE two-sided books.

Target = settled non-political markets with a two-sided snapshot book
(yes_bid>0 & yes_ask<1) AND volume >= 75th pct (1,716 markets / 240 series in
data/kalshi_allcat_resolved.parquet). These are the liquid markets where any
tradeable edge could actually be executed.

Resumable: each market -> data/_nonpol_candle_parts/<ticker>.parquet (skip done,
sentinel for empty). Leakage-safe: drop candles with as_of >= close_time.

Usage:
  python acquire_kalshi_nonpol_liquid.py fetch   # idempotent, re-run till done
  python acquire_kalshi_nonpol_liquid.py select  # just print the target subset size
"""
from __future__ import annotations
import requests, sys, time, json, io
from pathlib import Path
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

HERE = Path(r".")
ALLCAT = HERE / "data" / "kalshi_allcat_resolved.parquet"
PARTS = HERE / "data" / "_nonpol_candle_parts"
PARTS.mkdir(parents=True, exist_ok=True)
EXT = "https://external-api.kalshi.com/trade-api/v2"
S = requests.Session(); S.headers.update({"User-Agent": "election-alpha-research/1.0"})

VOL_PCTL = 0.75
LOOKBACK_DAYS = 7


def get(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2.0 * (i + 1)); continue
            return r
        except Exception:
            time.sleep(1.2 * (i + 1))
    return None


def f(x):
    try: return float(x)
    except Exception: return None


def target_markets():
    df = pd.read_parquet(ALLCAT)
    df["vol"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    df["yb"] = pd.to_numeric(df["yes_bid"], errors="coerce")
    df["ya"] = pd.to_numeric(df["yes_ask"], errors="coerce")
    nonpol = df[~df["category"].isin(["Politics", "Elections"])].copy()
    cand = nonpol[(nonpol["yb"] > 0) & (nonpol["ya"] < 1) & (nonpol["vol"] > 0)].copy()
    thr = cand["vol"].quantile(VOL_PCTL)
    top = cand[cand["vol"] >= thr].copy()
    # one row per market_ticker
    top = top.drop_duplicates("market_ticker")
    return top


def fetch():
    top = target_markets()
    done = {p.stem for p in PARTS.glob("*.parquet")}
    todo = top[~top["market_ticker"].isin(done)]
    print(f"NONPOL liquid target={len(top)} done={len(done)} todo={len(todo)}", flush=True)
    WIN = 500 * 60
    t0 = time.time()
    recs = todo.to_dict("records")
    for k, m in enumerate(recs):
        mt = m["market_ticker"]
        close_dt = pd.to_datetime(m.get("close_time"), errors="coerce", utc=True)
        open_dt = pd.to_datetime(m.get("open_time"), errors="coerce", utc=True)
        if pd.isna(close_dt):
            pd.DataFrame([{"rec_type": "candle", "market_ticker": mt, "as_of": pd.NaT, "_empty": True}]).to_parquet(PARTS / f"{mt}.parquet", index=False)
            continue
        end_dt = close_dt
        floor = open_dt if pd.notna(open_dt) else end_dt - pd.Timedelta(days=LOOKBACK_DAYS)
        start_dt = max(floor, end_dt - pd.Timedelta(days=LOOKBACK_DAYS))
        curts = int(start_dt.timestamp()); close_ts = int(end_dt.timestamp())
        rows = []; chunks = 0
        while curts < close_ts and chunks < 120:
            cc = get(EXT + f"/historical/markets/{mt}/candlesticks",
                     params={"start_ts": curts, "end_ts": min(curts + WIN, close_ts), "period_interval": 1})
            if cc and cc.ok:
                for c in cc.json().get("candlesticks", []):
                    ts = pd.to_datetime(c.get("end_period_ts"), unit="s", utc=True)
                    if pd.isna(ts) or (pd.notna(close_dt) and ts >= close_dt):
                        continue
                    px = c.get("price", {}) or {}; yb = c.get("yes_bid", {}) or {}; ya = c.get("yes_ask", {}) or {}
                    rows.append({
                        "rec_type": "candle", "platform": "kalshi", "is_play_money": False,
                        "series_ticker": m.get("series_ticker"), "category": m.get("category"),
                        "market_ticker": mt, "question": m.get("title", ""),
                        "as_of": ts, "close_time": close_dt, "open_time": open_dt,
                        "result": m.get("result"), "yes_label": m.get("yes_label"),
                        "yes_price": f(px.get("close")), "yes_bid": f(yb.get("close")),
                        "yes_ask": f(ya.get("close")),
                        "volume": f(c.get("volume")), "open_interest": f(c.get("open_interest")),
                    })
            curts += WIN; chunks += 1
        df = pd.DataFrame(rows)
        if df.empty:
            df = pd.DataFrame([{"rec_type": "candle", "market_ticker": mt, "as_of": pd.NaT, "_empty": True}])
        df.to_parquet(PARTS / f"{mt}.parquet", index=False)
        if (k + 1) % 25 == 0 or (k + 1) == len(recs):
            rate = (k + 1) / max(time.time() - t0, 1e-6)
            print(f"  nonpol {k+1}/{len(recs)} (last {mt} rows={len(rows)}) {rate:.2f} mk/s", flush=True)
    print("NONPOL_FETCH_DONE", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if cmd == "select":
        t = target_markets()
        print("target markets:", len(t), "series:", t["series_ticker"].nunique())
        print(t["category"].value_counts().to_dict())
    else:
        fetch()
