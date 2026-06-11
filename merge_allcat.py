#!/usr/bin/env python
"""Merge data/_allcat_parts/*.parquet -> data/kalshi_allcat_resolved.parquet
and emit the acquisition report. Standalone resume path (the acquire run was
killed during final merge; all per-series part files are on disk)."""
from __future__ import annotations
import json, time, sys, io
from pathlib import Path
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(r".")
OUT  = HERE / "data" / "kalshi_allcat_resolved.parquet"
LOG  = HERE / "data" / "kalshi_allcat_acquire_log.json"
PARTS = HERE / "data" / "_allcat_parts"

POLITICAL = {"Politics", "Elections", "World"}

frames = []
nparts = 0
for p in PARTS.glob("*.parquet"):
    nparts += 1
    try:
        d = pd.read_parquet(p)
        if len(d) and "market_ticker" in d.columns and d["market_ticker"].notna().any():
            frames.append(d)
    except Exception as e:
        print("skip", p.name, e)

print(f"part files: {nparts}, non-empty: {len(frames)}")
df = pd.concat(frames, ignore_index=True)
print("raw rows:", len(df))
df = df.drop_duplicates(subset=["market_ticker"]).reset_index(drop=True)
print("after dedup on market_ticker:", len(df))

for c in ["settle_price", "last_price", "yes_bid", "yes_ask", "mid"]:
    m = df[c].notna() & (df[c] > 1.0)
    df.loc[m, c] = df.loc[m, c] / 100.0

df.to_parquet(OUT, index=False)

pol_mask = df["category"].isin(POLITICAL | {"Elections"})
cat_dist = df["category"].value_counts().to_dict()
n_series = int(df["series_ticker"].nunique())
n_events = int(df["event_ticker"].nunique())
pol_series = int(df.loc[pol_mask, "series_ticker"].nunique())
pol_events = int(df.loc[pol_mask, "event_ticker"].nunique())

# price-band availability: a row is "usable" for favorite-longshot if it has
# SOME pre-resolution price (mid OR last_price) + an outcome.
df["price_band"] = df["mid"]
df.loc[df["price_band"].isna(), "price_band"] = df.loc[df["price_band"].isna(), "last_price"]
usable = int(df["price_band"].notna().sum())

report = {
    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "status": "acquired",
    "source": "kalshi-allcat-resolved (public /historical tier, no auth)",
    "part_files": nparts,
    "total_resolved_markets": int(len(df)),
    "political_resolved_markets": int(pol_mask.sum()),
    "other_resolved_markets": int((~pol_mask).sum()),
    "resolved_markets_per_category": cat_dist,
    "independent_clusters": {
        "distinct_series_all": n_series,
        "distinct_events_all": n_events,
        "distinct_series_political": pol_series,
        "distinct_events_political": pol_events,
    },
    "yes_rate": float(df["yes_label"].mean()),
    "rows_with_settle_price": int(df["settle_price"].notna().sum()),
    "rows_with_mid": int(df["mid"].notna().sum()),
    "rows_with_last_price": int(df["last_price"].notna().sum()),
    "rows_with_price_band": usable,
    "earliest_close": str(pd.to_datetime(df["close_time"], errors="coerce", utc=True).min()),
    "latest_close": str(pd.to_datetime(df["close_time"], errors="coerce", utc=True).max()),
    "output": str(OUT),
}
LOG.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nOUTPUT:", OUT)
print("total resolved markets:", len(df))
print("  political:", int(pol_mask.sum()), " other:", int((~pol_mask).sum()))
print("independent clusters: series_all=%d events_all=%d series_pol=%d events_pol=%d"
      % (n_series, n_events, pol_series, pol_events))
print("yes_rate=%.3f  with_price_band=%d  with_settle=%d  with_mid=%d"
      % (report["yes_rate"], usable, report["rows_with_settle_price"], report["rows_with_mid"]))
print("close range:", report["earliest_close"], "..", report["latest_close"])
print("category dist:", json.dumps(cat_dist))
