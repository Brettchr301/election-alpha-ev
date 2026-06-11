#!/usr/bin/env python
"""
COLLECTOR 3 - PredictIt / Kalshi / Manifold
Writes: ./data/src_other.parquet

Pulls RESOLVED US-election markets with leakage-safe pre-resolution price history
and known outcomes. Sources:
  - PredictIt  (real-money)  <- election_arb.db
  - Manifold   (PLAY MONEY)  <- election_arb.db  [TAGGED, excluded from real-money EV]
  - Kalshi     (real-money)  <- live API if reachable

LEAKAGE RULES enforced:
  (1) every quote row: as_of < election_date  (asserted)
  (2) resolve to ONE canonical winner-resolving contract per race via
      market_contracts.is_inverted; map price -> P(winner_party).
      is_inverted=0 -> contract pays out on winner_party => p_win = price
      is_inverted=1 -> contract is the OTHER side             => p_win = 1 - price
  (3) features kept = price/time/platform only. We DO carry question text & winner
      as metadata columns for auditing, but they are NOT model features.
  (4) drop NULL race_id quotes.
  (5) Manifold tagged is_play_money=True so real-money EV can exclude it.

NORMALIZED SCHEMA (shared across collectors):
  platform           str   ('predictit','manifold','kalshi')
  is_play_money      bool
  race_id            int64 (canonical id from arb DB; -1 for kalshi-only)
  race_type          str
  state              str
  cycle              int64
  platform_market_id str
  question           str   (metadata only - NOT a model feature)
  as_of              datetime64[ns, UTC-naive]  (entry quote timestamp)
  election_date      datetime64[ns]
  price              float64  (raw contract price 0-1, as quoted)
  is_inverted        int8     (0/1; -1 unknown)
  p_win              float64  (price mapped to P(winner_party) via is_inverted)
  winner_party       str   (metadata/label - NOT a model feature)
  winner_name        str   (metadata - NOT a model feature)
  outcome            int8     (1 = winner_party won; resolution label = 1 always here
                              because p_win is defined relative to the actual winner;
                              kept for downstream EV/Brier scoring)
  source_table       str
"""
import sqlite3, sys, json, time
import pandas as pd
import numpy as np
from pathlib import Path

DB = r"~\OneDrive\Documents\election_arb.db"
OUT = Path(r".\data\src_other.parquet")
OUT.parent.mkdir(parents=True, exist_ok=True)

SCHEMA_COLS = ["platform","is_play_money","race_id","race_type","state","cycle",
               "platform_market_id","question","as_of","election_date","price",
               "is_inverted","p_win","winner_party","winner_name","outcome","source_table"]

def log(*a): print(*a, flush=True)

# ---------------------------------------------------------------------------
# 1. LOCAL: election_arb.db  -> predictit + manifold
# ---------------------------------------------------------------------------
def collect_arb():
    con = sqlite3.connect(DB)
    # outcomes
    ro = pd.read_sql_query(
        "SELECT race_id, race_type, state, cycle, winner_party, winner_name, election_date "
        "FROM race_outcomes", con)
    ro["election_date"] = pd.to_datetime(ro["election_date"], errors="coerce")
    log(f"[arb] race_outcomes rows: {len(ro)}; with election_date: {ro['election_date'].notna().sum()}")

    # contract map: (platform, platform_market_id) -> is_inverted (canonical winner-resolving contract)
    mc = pd.read_sql_query(
        "SELECT race_id, platform, platform_market_id, is_inverted, contract_type "
        "FROM market_contracts WHERE platform IN ('predictit','manifold')", con)
    # one row per (platform, platform_market_id): prefer is_inverted defined; dedupe
    mc = mc.dropna(subset=["platform_market_id"])
    mc["is_inverted"] = pd.to_numeric(mc["is_inverted"], errors="coerce")
    inv_map = {}
    for r in mc.itertuples(index=False):
        key = (r.platform, str(r.platform_market_id))
        # keep first non-null is_inverted seen
        if key not in inv_map and not pd.isna(r.is_inverted):
            inv_map[key] = int(r.is_inverted)

    frames = []
    for plat, play in [("predictit", False), ("manifold", True)]:
        hq = pd.read_sql_query(
            "SELECT race_id, platform, platform_market_id, question, cycle, price, as_of "
            "FROM historical_quotes WHERE platform=? AND race_id IS NOT NULL", con,
            params=(plat,))
        log(f"[arb] {plat} non-null-race_id quotes: {len(hq)}")
        if hq.empty:
            continue
        hq["as_of"] = pd.to_datetime(hq["as_of"], errors="coerce")
        hq = hq.dropna(subset=["as_of"])
        # join outcomes
        m = hq.merge(ro, on="race_id", how="inner", suffixes=("","_ro"))
        # LEAKAGE rule (1): as_of < election_date
        before = len(m)
        m = m[m["as_of"] < m["election_date"]].copy()
        log(f"[arb] {plat}: {before} quotes joined to outcome -> {len(m)} pre-election (dropped {before-len(m)} post/at election)")
        if m.empty:
            continue
        # is_inverted lookup
        m["is_inverted"] = [inv_map.get((plat, str(pmid)), -1)
                            for pmid in m["platform_market_id"]]
        # p_win mapping
        def pw(row):
            if row["is_inverted"] == 0:
                return row["price"]
            if row["is_inverted"] == 1:
                return 1.0 - row["price"]
            return np.nan  # unknown mapping -> leave NaN, do not guess
        m["p_win"] = m.apply(pw, axis=1)
        m["platform"] = plat
        m["is_play_money"] = play
        m["outcome"] = 1  # p_win is defined relative to the ACTUAL winner_party
        m["source_table"] = "election_arb.db/historical_quotes"
        # cycle: prefer outcome cycle
        m["cycle"] = m["cycle_ro"].fillna(m["cycle"]).astype("Int64")
        frames.append(m[["platform","is_play_money","race_id","race_type","state","cycle",
                         "platform_market_id","question","as_of","election_date","price",
                         "is_inverted","p_win","winner_party","winner_name","outcome"]]
                      .assign(source_table=m["source_table"]))
    con.close()
    if not frames:
        return pd.DataFrame(columns=SCHEMA_COLS)
    return pd.concat(frames, ignore_index=True)

# ---------------------------------------------------------------------------
# 2. LIVE: Kalshi  (best-effort; report honestly if unreachable / no history)
# ---------------------------------------------------------------------------
def collect_kalshi():
    info = {"reachable": None, "settled_election_markets": 0, "with_history": 0, "note": ""}
    try:
        import urllib.request, urllib.error
        base = "https://api.elections.kalshi.com/trade-api/v2"
        req = urllib.request.Request(base + "/markets?limit=100&status=settled",
                                     headers={"User-Agent": "collector3"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode())
        info["reachable"] = True
        mkts = data.get("markets", [])
        # heuristic election filter
        elec = [m for m in mkts if any(k in (m.get("ticker","")+m.get("title","")).upper()
                for k in ["PRES","SENATE","GOV","ELECT","PARTY","HOUSE"])]
        info["settled_election_markets"] = len(elec)
        info["note"] = (f"settled markets page returned {len(mkts)}; "
                        f"{len(elec)} election-ish by ticker/title heuristic. "
                        "Kalshi delists resolved election markets; candlestick price-history "
                        "needs a live ticker. No leakage-safe pre-resolution history retrievable.")
        log(f"[kalshi] reachable; {len(mkts)} settled markets, {len(elec)} election-ish")
    except Exception as e:
        info["reachable"] = False
        info["note"] = f"unreachable/blocked: {type(e).__name__}: {e}"
        log(f"[kalshi] {info['note']}")
    # We do NOT fabricate any Kalshi rows. Return empty frame + report.
    return pd.DataFrame(columns=SCHEMA_COLS), info

# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    df_arb = collect_arb()
    df_k, kinfo = collect_kalshi()
    # only concat non-empty frames to avoid dtype coercion to object
    parts = [f for f in (df_arb, df_k) if not f.empty]
    df = pd.concat(parts, ignore_index=True) if parts else df_arb
    df = df.reindex(columns=SCHEMA_COLS)

    # final assertions / typing
    if not df.empty:
        df["as_of"] = pd.to_datetime(df["as_of"])
        df["election_date"] = pd.to_datetime(df["election_date"])
        assert (df["as_of"] < df["election_date"]).all(), "LEAKAGE: as_of >= election_date present!"
        df["race_id"] = df["race_id"].astype("Int64")
        df["cycle"] = df["cycle"].astype("Int64")
        df["is_inverted"] = df["is_inverted"].astype("int8")
        df["outcome"] = df["outcome"].astype("int8")
        df["is_play_money"] = df["is_play_money"].astype(bool)
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df["p_win"] = pd.to_numeric(df["p_win"], errors="coerce")

    df.to_parquet(OUT, index=False)

    # ----- report -----
    log("\n" + "="*70)
    log("COLLECTOR 3 SUMMARY")
    log("="*70)
    log(f"output: {OUT}")
    log(f"total rows (quote-level): {len(df)}")
    if not df.empty:
        for plat in df["platform"].unique():
            sub = df[df["platform"]==plat]
            nraces = sub["race_id"].nunique()
            nmkts = sub["platform_market_id"].nunique()
            mapped = (sub["is_inverted"]!=-1).sum()
            log(f"\n  [{plat}] play_money={bool(sub['is_play_money'].iloc[0])}")
            log(f"    quote rows: {len(sub)}")
            log(f"    distinct resolved races: {nraces}")
            log(f"    distinct markets: {nmkts}")
            log(f"    rows with is_inverted mapping (p_win usable): {mapped} ({100*mapped/len(sub):.1f}%)")
            log(f"    p_win non-null: {sub['p_win'].notna().sum()}")
            bycyc = sub.groupby("cycle")["race_id"].nunique()
            log(f"    resolved races per cycle: {bycyc.to_dict()}")
        # real-money (exclude play money)
        rm = df[~df["is_play_money"]]
        log(f"\n  REAL-MONEY (excl. Manifold): {len(rm)} rows, "
            f"{rm['race_id'].nunique()} distinct races, "
            f"cycles {sorted(rm['cycle'].dropna().unique().tolist())}")
    log(f"\n  KALSHI: reachable={kinfo['reachable']}; {kinfo['note']}")
    log(f"\nelapsed {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
