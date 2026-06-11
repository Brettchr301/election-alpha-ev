"""
COLLECTOR 1 — Polymarket resolved election markets loader.

Builds a leakage-safe panel of RESOLVED Polymarket election/political markets that
have (a) timestamped pre-resolution price history and (b) a known binary outcome.

Primary source (offline, reliable): HuggingFace Polymarket dump
  - election_markets_index.csv  -> resolution metadata (outcome_prices, end_date, created_at)
  - trades.parquet (38.7GB, 568M rows) -> real intraday price history (unix-second ts)

Output schema (per (market_uid, as_of) row):
  market_uid, platform, question_hidden(bool), election_date, as_of, price, outcome(1/0 canonical YES)

Leakage rules enforced:
  - Only trades with timestamp < election_date are used (as_of < election_date asserted).
  - outcome comes ONLY from outcome_prices[0] (answer1 / "Yes" canonical side), never from text.
  - >=7 days of distinct pre-election history required per market.
  - question text is NOT carried into the output; only question_hidden=True flag.
"""
import os, ast
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

DUMP = r"~/OneDrive/Documents/polymarket_huggingface_dump"
OUTDIR = r"./data"
INDEX = os.path.join(DUMP, "election_markets_index.csv")
TRADES = os.path.join(DUMP, "trades.parquet")
OUT_PARQUET = os.path.join(OUTDIR, "src_polymarket.parquet")
OUT_CSV = os.path.join(OUTDIR, "src_polymarket.csv")

MIN_PREELECTION_DAYS = 7

os.makedirs(OUTDIR, exist_ok=True)


def parse_op(op):
    try:
        v = ast.literal_eval(op)
        return [float(x) for x in v]
    except Exception:
        return None


def build_universe():
    """Resolved binary election markets with canonical YES outcome."""
    df = pd.read_csv(INDEX, dtype={"id": str, "market_id": str})
    df["op"] = df["outcome_prices"].apply(parse_op)

    def resolved_binary(v):
        if not v or len(v) != 2:
            return False
        hi, lo = max(v), min(v)
        return hi >= 0.98 and lo <= 0.02

    mask = (df["closed"] == 1) & df["op"].apply(resolved_binary)
    # canonical YES = answer1 / outcome_prices[0]; outcome=1 if YES side resolved ~1
    u = df[mask].copy()
    u["outcome"] = u["op"].apply(lambda v: 1 if v[0] >= 0.98 else 0)
    u["election_date"] = pd.to_datetime(u["end_date"], utc=True, errors="coerce")
    u["created_at_dt"] = pd.to_datetime(u["created_at"], utc=True, errors="coerce")
    u = u[u["election_date"].notna()]
    # map by string market id (== trades.market_id). index 'id' is the polymarket numeric id.
    u["market_uid"] = u["id"].astype(str)
    u = u[["market_uid", "election_date", "created_at_dt", "outcome"]].drop_duplicates("market_uid")
    # election_date as unix seconds for fast leak filter
    u["election_unix"] = (u["election_date"].view("int64") // 10**9)
    return u.set_index("market_uid")


def scan_trades(universe):
    """One pass over trades.parquet; aggregate to daily mean price per market, leak-safe."""
    valid_ids = set(universe.index)
    elec_unix = universe["election_unix"].to_dict()
    pf = pq.ParquetFile(TRADES)
    n_rg = pf.num_row_groups
    cols = ["timestamp", "market_id", "price"]
    # accumulate: {market_uid: {day_unix: [sum_price, count]}}
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    SEC_PER_DAY = 86400
    total_trades_seen = 0
    matched_trades = 0
    for i in range(n_rg):
        t = pf.read_row_group(i, columns=cols).to_pandas()
        total_trades_seen += len(t)
        t = t[t["market_id"].isin(valid_ids)]
        if t.empty:
            continue
        t["ts"] = t["timestamp"].astype("int64")
        t["elec"] = t["market_id"].map(elec_unix)
        # leakage filter: strictly before election
        t = t[t["ts"] < t["elec"]]
        if t.empty:
            continue
        matched_trades += len(t)
        t["day"] = (t["ts"] // SEC_PER_DAY) * SEC_PER_DAY
        g = t.groupby(["market_id", "day"])["price"].agg(["sum", "count"])
        for (mid, day), row in g.iterrows():
            cell = agg[mid][day]
            cell[0] += row["sum"]
            cell[1] += int(row["count"])
        if (i + 1) % 50 == 0:
            print(f"  row_group {i+1}/{n_rg}  matched_trades={matched_trades:,}  markets={len(agg):,}", flush=True)
    print(f"scan done. total_trades={total_trades_seen:,} matched(pre-election)={matched_trades:,} markets_with_history={len(agg):,}", flush=True)
    return agg


def emit(universe, agg):
    rows = []
    for mid, days in agg.items():
        if len(days) < MIN_PREELECTION_DAYS:
            continue
        u = universe.loc[mid]
        elec_date = u["election_date"]
        outcome = int(u["outcome"])
        for day_unix, (psum, pcnt) in days.items():
            price = psum / pcnt
            as_of = pd.to_datetime(day_unix, unit="s", utc=True)
            assert as_of < elec_date, f"leak: {mid} {as_of} >= {elec_date}"
            rows.append((str(mid), "polymarket", True, elec_date, as_of, float(price), outcome))
    out = pd.DataFrame(rows, columns=[
        "market_uid", "platform", "question_hidden",
        "election_date", "as_of", "price", "outcome",
    ])
    out = out.sort_values(["market_uid", "as_of"]).reset_index(drop=True)
    out.to_parquet(OUT_PARQUET, index=False)
    out.to_csv(OUT_CSV, index=False)
    return out


def main():
    print("[1] building resolved-binary universe from index...", flush=True)
    universe = build_universe()
    print(f"    resolved binary markets with election_date: {len(universe):,}", flush=True)
    print("[2] scanning trades.parquet (one pass, leak-safe)...", flush=True)
    agg = scan_trades(universe)
    print("[3] emitting panel (>=7 days pre-election history)...", flush=True)
    out = emit(universe, agg)

    # ---- real counts ----
    n_markets = out["market_uid"].nunique()
    days_per = out.groupby("market_uid")["as_of"].nunique()
    ge7 = (days_per >= MIN_PREELECTION_DAYS).sum()
    out["yr"] = out["election_date"].dt.year
    by_cycle = out.drop_duplicates("market_uid").groupby("yr")["market_uid"].count()
    outc = out.drop_duplicates("market_uid")["outcome"].value_counts().to_dict()
    print("\n========== REAL COUNTS ==========")
    print(f"rows in panel: {len(out):,}")
    print(f"distinct resolved markets with >=7d pre-election history: {n_markets:,}")
    print(f"   (re-check ge7 from day counts: {ge7:,})")
    print(f"median pre-election days/market: {days_per.median():.0f}  max: {days_per.max():.0f}")
    print(f"outcome split (1=YES won / 0=NO won): {outc}")
    print("by election-year cycle:")
    print(by_cycle.to_string())
    print(f"\nwritten: {OUT_PARQUET}")
    print(f"written: {OUT_CSV}")
    print(f"leak assertion: every as_of < election_date (asserted in emit)")


if __name__ == "__main__":
    main()
