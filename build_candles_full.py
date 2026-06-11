#!/usr/bin/env python
"""
MERGE: build data/kalshi_candles_full.parquet -- the unified 1-min ACHIEVABLE-BOOK
table keyed by (market_ticker, minute). Carries the fillable quote (yes_bid,
yes_ask), yes_close, volume, open_interest, plus close_time / result / yes_label.

Sources (all leakage-safe; we re-assert as_of < close_time):
  1. data/_deep_candle_parts/*.parquet       (political deep, resumable)
  2. data/_nonpol_candle_parts/*.parquet      (liquid non-political subset)
  3. data/_kalshi_candles_parts/*.parquet     (original 152-market sample candles)

A "real two-sided book" minute = yes_bid>0 & yes_ask<1 (both quotes present and
inside-the-spread), i.e. an actually fillable quote rather than a settled/last px.

Usage: python build_candles_full.py
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(r".")
OUT = HERE / "data" / "kalshi_candles_full.parquet"
REPORT = HERE / "data" / "kalshi_candles_full_report.json"
SRC_DIRS = [
    HERE / "data" / "_deep_candle_parts",
    HERE / "data" / "_nonpol_candle_parts",
    HERE / "data" / "_kalshi_candles_parts",
]

KEEP = ["market_ticker", "series_ticker", "category", "question", "as_of",
        "minute", "close_time", "open_time", "result", "yes_label",
        "yes_bid", "yes_ask", "yes_close", "yes_price", "volume", "open_interest"]


def load_parts(d: Path):
    frames = []
    for p in d.glob("*.parquet"):
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if "_empty" in df.columns:
            df = df[df.get("_empty") != True]
        if "rec_type" in df.columns:
            df = df[df["rec_type"] == "candle"]
        if not len(df):
            continue
        frames.append(df)
    return frames


def main():
    frames = []
    per_src = {}
    for d in SRC_DIRS:
        fr = load_parts(d)
        per_src[d.name] = sum(len(x) for x in fr)
        frames += fr
    if not frames:
        print("NO candle parts found"); return
    df = pd.concat(frames, ignore_index=True)

    # normalize columns
    for c in ["series_ticker", "category", "question", "open_time"]:
        if c not in df.columns:
            df[c] = None
    df["as_of"] = pd.to_datetime(df["as_of"], errors="coerce", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], errors="coerce", utc=True)
    df = df[df["as_of"].notna()]

    for c in ["yes_bid", "yes_ask", "yes_price", "volume", "open_interest", "yes_label"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["yes_close"] = df.get("yes_price")

    # LEAKAGE GUARD: only pre-resolution minutes
    mask = df["close_time"].isna() | (df["as_of"] < df["close_time"])
    leaked = int((~mask).sum())
    df = df[mask].copy()

    df["minute"] = df["as_of"].dt.floor("min")
    # dedupe on (market_ticker, minute): prefer the row with a real two-sided book,
    # then highest volume
    df["_two_sided"] = ((df["yes_bid"] > 0) & (df["yes_ask"] < 1)).astype(int)
    df["_vol"] = df["volume"].fillna(0)
    df = df.sort_values(["_two_sided", "_vol"], ascending=False)
    df = df.drop_duplicates(["market_ticker", "minute"], keep="first")

    for c in KEEP:
        if c not in df.columns:
            df[c] = None
    out = df[KEEP].sort_values(["market_ticker", "minute"]).reset_index(drop=True)
    out.to_parquet(OUT, index=False)

    # ---- report ----
    out["two_sided"] = (out["yes_bid"] > 0) & (out["yes_ask"] < 1)
    by_mkt = out.groupby("market_ticker").agg(
        any_two_sided=("two_sided", "any"),
        minutes=("minute", "size"),
        cat=("category", "first"),
        series=("series_ticker", "first"),
    )
    two_sided_mkts = by_mkt[by_mkt["any_two_sided"]]
    spreads = (out.loc[out["two_sided"], "yes_ask"] - out.loc[out["two_sided"], "yes_bid"])
    rep = {
        "out_file": str(OUT),
        "candle_minutes_total": int(len(out)),
        "unique_markets": int(out["market_ticker"].nunique()),
        "unique_series_clusters": int(out["series_ticker"].nunique()),
        "markets_with_real_two_sided_book": int(len(two_sided_mkts)),
        "two_sided_book_minutes": int(out["two_sided"].sum()),
        "frac_markets_two_sided": round(len(two_sided_mkts) / max(out["market_ticker"].nunique(), 1), 3),
        "frac_minutes_two_sided": round(float(out["two_sided"].mean()), 3),
        "median_two_sided_spread": (round(float(spreads.median()), 4) if len(spreads) else None),
        "p25_two_sided_spread": (round(float(spreads.quantile(.25)), 4) if len(spreads) else None),
        "leaked_rows_dropped": leaked,
        "rows_per_source_dir": per_src,
        "earliest_minute": str(out["minute"].min()),
        "latest_minute": str(out["minute"].max()),
        "two_sided_markets_by_category": {k: int(v) for k, v in
            two_sided_mkts["cat"].value_counts().items()},
        "two_sided_series_clusters": int(two_sided_mkts["series"].nunique()),
    }
    REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
