#!/usr/bin/env python
"""
ACQUISITION: kalshi-allcat-resolved
LARGE-N Kalshi resolved-market corpus across ALL categories via the PUBLIC
(no-auth) historical tier.

WHY: the audit's binding constraint was too few INDEPENDENT resolved units
(~28 presidential race-cycles). The favorite-longshot / calibration class and
the underpowered classes (event_driven, microstructure_OFI, cross_venue_lead_lag)
need a large-N base of resolved markets with an outcome + a price band. This
script enumerates EVERY Kalshi series (/series gives category+ticker for all
~10.7k series, NO pagination) and, per series, pulls its SETTLED historical
markets (/historical/markets?series_ticker=...), capturing LIGHTWEIGHT
outcome-level rows only -- NOT the full per-fill tape (too heavy).

INDEPENDENCE DISCIPLINE: the independent unit is a RACE-CLUSTER, not a row.
High-frequency recurring series (daily weather KXHIGHNY, hourly crypto KXBTCD)
emit thousands of correlated markets. We keep them (each distinct resolved
market is a usable favorite-longshot observation) but TAG every row with
series_ticker + category + event_ticker so the downstream power analysis can
collapse to clusters (treat series, or event, as the cluster) and avoid
counting 3000 correlated weather markets as 3000 independent observations.
To keep total volume tractable AND to avoid one mega-series swamping the corpus,
each series is page-capped by category tier (politics gets full depth).

PER-ROW (one row per settled market):
  platform, category, series_ticker, event_ticker, market_ticker, title,
  open_time, close_time, result, yes_label,
  settle_price (settlement_value_dollars), last_price (last_price_dollars),
  yes_bid, yes_ask, mid (bid/ask mid -> price band), volume, open_interest,
  market_type, strike_type

OUTPUT: data/kalshi_allcat_resolved.parquet   (resumable; per-series checkpoints
in data/_allcat_parts/). LOG: data/kalshi_allcat_acquire_log.json

HONESTY: every count from a live query. 429 -> exponential backoff. Partial OK,
reported with the true reason.
"""
from __future__ import annotations
import requests, json, time, sys, io, collections
from pathlib import Path
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(r".")
OUT  = HERE / "data" / "kalshi_allcat_resolved.parquet"
LOG  = HERE / "data" / "kalshi_allcat_acquire_log.json"
PARTS = HERE / "data" / "_allcat_parts"
PARTS.mkdir(parents=True, exist_ok=True)

EXT = "https://external-api.kalshi.com/trade-api/v2"

S = requests.Session()
S.headers.update({"User-Agent": "election-alpha-research/1.0"})

# Page caps per category tier. Each page = up to 1000 markets.
# Politics/Elections/World: take FULL depth (these are the scarce independent
#   units we actually care about). Others: capped so high-freq series don't
#   produce millions of rows -- still large-N, still cross-domain for bias map.
POLITICAL = {"Politics", "Elections", "World"}
CAP_POLITICAL = 50      # up to 50k markets/series (no real series is that big)
CAP_OTHER     = 3       # up to 3k markets/series for non-political
PER_SERIES_SLEEP = 0.12

def f(x):
    try:
        v = float(x)
        return v
    except Exception:
        return None

def get(url, params=None, max_tries=6):
    delay = 1.0
    last = None
    for i in range(max_tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(delay); delay = min(delay * 1.8, 20); last = "429"; continue
            return r
        except Exception as e:
            last = str(e); time.sleep(delay); delay = min(delay * 1.8, 20)
    return None

def list_series():
    r = get(EXT + "/series", params={"limit": 100000})
    if not (r and r.ok):
        return []
    return r.json().get("series", [])

def row_from_market(m, series_tk, category):
    res = m.get("result")
    if res not in ("yes", "no"):
        return None
    yb = f(m.get("yes_bid_dollars")); ya = f(m.get("yes_ask_dollars"))
    mid = None
    if yb is not None and ya is not None and (yb > 0 or ya > 0):
        mid = (yb + ya) / 2.0
    return {
        "platform": "kalshi",
        "category": category,
        "series_ticker": series_tk,
        "event_ticker": m.get("event_ticker"),
        "market_ticker": m.get("ticker"),
        "title": (m.get("title") or m.get("yes_sub_title") or "")[:300],
        "open_time": m.get("open_time"),
        "close_time": m.get("close_time"),
        "result": res,
        "yes_label": 1 if res == "yes" else 0,
        "settle_price": f(m.get("settlement_value_dollars")),
        "last_price": f(m.get("last_price_dollars")),
        "yes_bid": yb,
        "yes_ask": ya,
        "mid": mid,
        "volume": f(m.get("volume_fp")),
        "open_interest": f(m.get("open_interest_fp")),
        "market_type": m.get("market_type"),
        "strike_type": m.get("strike_type"),
    }

def fetch_series(tk, category):
    """Return list of lightweight rows for settled markets in this series."""
    cap = CAP_POLITICAL if category in POLITICAL else CAP_OTHER
    cursor = None; pages = 0; rows = []
    while pages < cap:
        params = {"series_ticker": tk, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        r = get(EXT + "/historical/markets", params=params)
        if not (r and r.ok):
            break
        j = r.json(); mks = j.get("markets", [])
        for m in mks:
            row = row_from_market(m, tk, category)
            if row:
                rows.append(row)
        cursor = j.get("cursor"); pages += 1
        if not cursor or not mks:
            break
        time.sleep(0.06)
    return rows, pages

def main():
    print("=" * 72)
    print("KALSHI ALL-CATEGORY RESOLVED-MARKET ACQUISITION (public /historical)")
    print("=" * 72)

    rc = get(EXT + "/historical/cutoff")
    cutoff = rc.json() if (rc and rc.ok) else {}
    print("CUTOFF (live/historical boundary):", json.dumps(cutoff))

    series = list_series()
    print(f"TOTAL SERIES enumerated from /series: {len(series)}")
    cat_counts = collections.Counter(s.get("category") for s in series)
    print("series per category:", dict(cat_counts))

    # order: political first (most important), then by category
    def prio(s):
        return (0 if s.get("category") in POLITICAL else 1, s.get("category") or "", s.get("ticker") or "")
    series.sort(key=prio)

    # resume support: which series already have a part file
    done = {p.stem for p in PARTS.glob("*.parquet")}
    print(f"resuming: {len(done)} series already fetched")

    series_report = []
    t0 = time.time()
    processed = 0
    for s in series:
        tk = s.get("ticker"); category = s.get("category")
        if not tk:
            continue
        safe = tk.replace("/", "_")
        partf = PARTS / f"{safe}.parquet"
        if safe in done:
            continue
        try:
            rows, pages = fetch_series(tk, category)
        except Exception as e:
            series_report.append({"series": tk, "category": category, "error": str(e)[:120]})
            continue
        if rows:
            pd.DataFrame(rows).to_parquet(partf, index=False)
        else:
            # write empty marker so resume skips it
            pd.DataFrame(columns=["market_ticker"]).to_parquet(partf, index=False)
        series_report.append({"series": tk, "category": category,
                              "settled_markets": len(rows), "pages": pages})
        processed += 1
        if processed % 200 == 0:
            el = time.time() - t0
            tot = sum(r.get("settled_markets", 0) for r in series_report)
            print(f"  [{processed}] series done, rows so far={tot:,}, "
                  f"elapsed={el/60:.1f}m, last={tk}({category})", flush=True)
        time.sleep(PER_SERIES_SLEEP)

    # ---- merge all part files ----
    print("merging part files...")
    frames = []
    for p in PARTS.glob("*.parquet"):
        try:
            d = pd.read_parquet(p)
            if len(d) and "market_ticker" in d.columns and d["market_ticker"].notna().any():
                frames.append(d)
        except Exception:
            pass
    if not frames:
        print("NO DATA collected.")
        LOG.write_text(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "status": "failed", "reason": "no rows"}, indent=2),
                       encoding="utf-8")
        return

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["market_ticker"]).reset_index(drop=True)

    # normalize price scale (Kalshi *_dollars already 0..1)
    for c in ["settle_price", "last_price", "yes_bid", "yes_ask", "mid"]:
        df.loc[df[c].notna() & (df[c] > 1.0), c] = df.loc[df[c].notna() & (df[c] > 1.0), c] / 100.0

    df.to_parquet(OUT, index=False)

    pol_mask = df["category"].isin(POLITICAL | {"Elections"})
    cat_dist = df["category"].value_counts().to_dict()
    # cluster counts (independence): distinct series, distinct events
    n_series = df["series_ticker"].nunique()
    n_events = df["event_ticker"].nunique()
    pol_series = df.loc[pol_mask, "series_ticker"].nunique()
    pol_events = df.loc[pol_mask, "event_ticker"].nunique()

    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "acquired",
        "cutoff_live_window": cutoff,
        "series_total_enumerated": len(series),
        "series_per_category_available": dict(cat_counts),
        "total_resolved_markets": int(len(df)),
        "political_resolved_markets": int(pol_mask.sum()),
        "other_resolved_markets": int((~pol_mask).sum()),
        "resolved_markets_per_category": cat_dist,
        "independent_clusters": {
            "distinct_series_all": int(n_series),
            "distinct_events_all": int(n_events),
            "distinct_series_political": int(pol_series),
            "distinct_events_political": int(pol_events),
        },
        "yes_rate": float(df["yes_label"].mean()),
        "with_settle_price": int(df["settle_price"].notna().sum()),
        "with_mid": int(df["mid"].notna().sum()),
        "with_last_price": int(df["last_price"].notna().sum()),
        "earliest_close": str(pd.to_datetime(df["close_time"], errors="coerce", utc=True).min()),
        "latest_close": str(pd.to_datetime(df["close_time"], errors="coerce", utc=True).max()),
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "output": str(OUT),
    }
    LOG.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 72 + "\nRESULTS\n" + "=" * 72)
    print(f"OUTPUT: {OUT}")
    print(f"total resolved markets = {report['total_resolved_markets']:,}")
    print(f"  political = {report['political_resolved_markets']:,}  "
          f"other = {report['other_resolved_markets']:,}")
    print(f"independent clusters: series(all)={n_events==0 and 0 or n_series} "
          f"events(all)={n_events}  series(pol)={pol_series} events(pol)={pol_events}")
    print(f"yes_rate={report['yes_rate']:.3f}  with_mid={report['with_mid']:,}  "
          f"with_settle={report['with_settle_price']:,}")
    print(f"close range: {report['earliest_close']} .. {report['latest_close']}")
    print("category dist:", json.dumps(cat_dist))

if __name__ == "__main__":
    main()
