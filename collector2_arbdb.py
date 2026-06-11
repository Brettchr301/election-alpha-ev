#!/usr/bin/env python
"""
COLLECTOR 2 - arb DB clean extract (Polymarket family)
Writes: ./data/src_arbdb.parquet

Pulls RESOLVED US-election markets with leakage-safe pre-resolution price history
and known outcomes from election_arb.db, for the Polymarket-family platforms that
collector 3 did NOT take (collector 3 = predictit + manifold):

  - polymarket          (real-money)
  - polymarket_hf       (real-money; HuggingFace dump ingested into arb DB)
  - polymarket_minute   (real-money; minute-level)

Pipeline (exactly as instructed):
  historical_quotes
    -> market_contracts  (canonical winner-resolving contract via is_inverted)
    -> race_outcomes
  DROP null race_id
  enforce as_of < election_date
  map price -> P(winner_party)

LEAKAGE RULES enforced (mirrors collector 3 so the schema/semantics are identical):
  (1) every quote row: as_of < election_date  (ASSERTED)
  (2) resolve via market_contracts.is_inverted; do NOT average heterogeneous
      questions. is_inverted is defined (0/1) only for the winner-resolving
      contract mapping; price -> P(winner_party):
         is_inverted = 0 -> p_win = price          (YES side pays on winner_party)
         is_inverted = 1 -> p_win = 1 - price       (this contract is the OTHER side)
         is_inverted = -1 (no clean mapping) -> p_win = NaN (kept, flagged, never guessed)
  (3) model features kept = price/time/platform only. question text & winner_*
      are carried as METADATA for auditing, NOT as model features.
  (4) drop NULL race_id quotes.
  (5) Polymarket is real-money (is_play_money=False); nothing here is play money.

NORMALIZED SCHEMA (shared with collector 1/3):
  platform, is_play_money, race_id, race_type, state, cycle, platform_market_id,
  question, as_of, election_date, price, is_inverted, p_win, winner_party,
  winner_name, outcome, source_table
"""
import sqlite3, time
import pandas as pd
import numpy as np
from pathlib import Path

DB = r"~\OneDrive\Documents\election_arb.db"
OUT = Path(r".\data\src_arbdb.parquet")
OUT.parent.mkdir(parents=True, exist_ok=True)

PLATFORMS = ["polymarket", "polymarket_hf", "polymarket_minute"]

SCHEMA_COLS = ["platform","is_play_money","race_id","race_type","state","cycle",
               "platform_market_id","question","as_of","election_date","price",
               "is_inverted","p_win","winner_party","winner_name","outcome","source_table"]

def log(*a): print(*a, flush=True)


def collect_arb():
    con = sqlite3.connect(DB)

    # --- race_outcomes (the join target / label source) ---
    ro = pd.read_sql_query(
        "SELECT race_id, race_type, state, cycle, winner_party, winner_name, election_date "
        "FROM race_outcomes", con)
    ro["election_date"] = pd.to_datetime(ro["election_date"], errors="coerce")
    log(f"[arb] race_outcomes rows: {len(ro)}; with election_date: {ro['election_date'].notna().sum()}")

    # --- market_contracts: (platform, platform_market_id) -> is_inverted ---
    # This IS the canonical winner-resolving contract mapping. Each (platform,
    # platform_market_id) is unique in market_contracts (verified: 23034/23034
    # distinct, 0 conflicting is_inverted), so it selects ONE resolving contract.
    mc = pd.read_sql_query(
        "SELECT platform, platform_market_id, is_inverted "
        "FROM market_contracts WHERE platform IN ({})".format(
            ",".join("?"*len(PLATFORMS))), con, params=PLATFORMS)
    mc = mc.dropna(subset=["platform_market_id"])
    mc["is_inverted"] = pd.to_numeric(mc["is_inverted"], errors="coerce")
    inv_map = {}
    for r in mc.itertuples(index=False):
        key = (r.platform, str(r.platform_market_id))
        if key not in inv_map and not pd.isna(r.is_inverted):
            inv_map[key] = int(r.is_inverted)
    log(f"[arb] market_contracts (poly family) mapping rows: {len(mc)}; "
        f"distinct (platform,market_id) with is_inverted: {len(inv_map)}")

    frames = []
    per_plat = {}
    for plat in PLATFORMS:
        hq = pd.read_sql_query(
            "SELECT race_id, platform, platform_market_id, question, cycle, price, as_of "
            "FROM historical_quotes WHERE platform=? AND race_id IS NOT NULL", con,
            params=(plat,))
        log(f"[arb] {plat} non-null-race_id quotes: {len(hq)}")
        if hq.empty:
            per_plat[plat] = {"raw": 0, "joined": 0, "pre_election": 0}
            continue
        hq["as_of"] = pd.to_datetime(hq["as_of"], errors="coerce")
        hq = hq.dropna(subset=["as_of"])

        # join outcomes (drops races without a known outcome)
        m = hq.merge(ro, on="race_id", how="inner", suffixes=("","_ro"))
        joined = len(m)

        # LEAKAGE rule (1): as_of strictly before election_date
        m = m[m["as_of"] < m["election_date"]].copy()
        pre = len(m)
        log(f"[arb] {plat}: {joined} quotes joined to outcome -> {pre} pre-election "
            f"(dropped {joined-pre} post/at election)")
        per_plat[plat] = {"raw": len(hq), "joined": joined, "pre_election": pre}
        if m.empty:
            continue

        # is_inverted lookup (canonical winner-resolving contract mapping)
        m["is_inverted"] = [inv_map.get((plat, str(pmid)), -1)
                            for pmid in m["platform_market_id"]]

        # price -> P(winner_party)
        def pw(row):
            if row["is_inverted"] == 0:
                return row["price"]
            if row["is_inverted"] == 1:
                return 1.0 - row["price"]
            return np.nan  # unknown mapping -> never guess
        m["p_win"] = m.apply(pw, axis=1)

        m["platform"] = plat
        m["is_play_money"] = False  # all Polymarket = real money
        m["outcome"] = 1            # p_win defined relative to ACTUAL winner_party
        m["source_table"] = "election_arb.db/historical_quotes"
        m["cycle"] = m["cycle_ro"].fillna(m["cycle"]).astype("Int64")

        frames.append(m[["platform","is_play_money","race_id","race_type","state","cycle",
                         "platform_market_id","question","as_of","election_date","price",
                         "is_inverted","p_win","winner_party","winner_name","outcome",
                         "source_table"]])
    con.close()
    if not frames:
        return pd.DataFrame(columns=SCHEMA_COLS), per_plat
    return pd.concat(frames, ignore_index=True), per_plat


def main():
    t0 = time.time()
    df, per_plat = collect_arb()
    df = df.reindex(columns=SCHEMA_COLS)

    if not df.empty:
        df["as_of"] = pd.to_datetime(df["as_of"])
        df["election_date"] = pd.to_datetime(df["election_date"])
        # HARD leakage assertion
        assert (df["as_of"] < df["election_date"]).all(), "LEAKAGE: as_of >= election_date present!"
        # No null race_id allowed
        assert df["race_id"].notna().all(), "NULL race_id present!"
        df["race_id"] = df["race_id"].astype("Int64")
        df["cycle"] = df["cycle"].astype("Int64")
        df["is_inverted"] = df["is_inverted"].astype("int8")
        df["outcome"] = df["outcome"].astype("int8")
        df["is_play_money"] = df["is_play_money"].astype(bool)
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df["p_win"] = pd.to_numeric(df["p_win"], errors="coerce")

    df.to_parquet(OUT, index=False)

    # ---------------------- REPORT ----------------------
    log("\n" + "="*72)
    log("COLLECTOR 2 SUMMARY (arb DB clean extract - Polymarket family)")
    log("="*72)
    log(f"output: {OUT}")
    log(f"total quote-level rows: {len(df)}")
    log(f"elapsed: {time.time()-t0:.1f}s")

    if df.empty:
        log("NO ROWS produced.")
        return

    # per-platform funnel
    log("\nPer-platform funnel (raw non-null-race_id -> joined-to-outcome -> pre-election kept):")
    for plat in PLATFORMS:
        p = per_plat.get(plat, {})
        log(f"  {plat:20} raw={p.get('raw',0):>9}  joined={p.get('joined',0):>9}  "
            f"pre_election={p.get('pre_election',0):>9}")

    # PER-CYCLE counts (the metric that matters for stat power)
    log("\nPER-CYCLE breakdown:")
    log(f"  {'cycle':>6} {'quote_rows':>11} {'resolved_races':>15} {'distinct_markets':>17} {'mapped_rows':>12}")
    g = df.copy()
    g["mapped"] = (g["is_inverted"] != -1)
    for cyc in sorted(g["cycle"].dropna().unique()):
        sub = g[g["cycle"] == cyc]
        log(f"  {int(cyc):>6} {len(sub):>11} {sub['race_id'].nunique():>15} "
            f"{sub['platform_market_id'].nunique():>17} {int(sub['mapped'].sum()):>12}")

    # totals
    tot_races = df["race_id"].nunique()
    tot_mkts = df["platform_market_id"].nunique()
    tot_mapped = int((df["is_inverted"] != -1).sum())
    log(f"\nTOTAL distinct resolved races: {tot_races}")
    log(f"TOTAL distinct markets: {tot_mkts}")
    log(f"TOTAL rows with clean p_win mapping (is_inverted in 0/1): {tot_mapped} "
        f"({100*tot_mapped/len(df):.1f}%)")
    log(f"rows with NaN p_win (is_inverted=-1, no clean mapping): {int(df['p_win'].isna().sum())}")

    # canonical resolved-market count: one winner-resolving series per (race, platform)
    canon = df[df["is_inverted"] != -1].groupby(["cycle","race_id","platform"]).size().reset_index()
    log(f"\nResolved (race x platform) canonical series with clean mapping: {len(canon)}")
    log("  by cycle:")
    for cyc in sorted(canon["cycle"].dropna().unique()):
        n = len(canon[canon["cycle"]==cyc])
        nraces = canon[canon["cycle"]==cyc]["race_id"].nunique()
        log(f"    {int(cyc)}: {n} (race x platform) series across {nraces} distinct races")

    # leakage / sanity
    log("\nSANITY:")
    log(f"  max(as_of) < min(election_date) per row enforced: PASS (asserted)")
    log(f"  as_of range: {df['as_of'].min()}  ..  {df['as_of'].max()}")
    log(f"  price range: [{df['price'].min():.4f}, {df['price'].max():.4f}]")
    pw = df["p_win"].dropna()
    log(f"  p_win range: [{pw.min():.4f}, {pw.max():.4f}]  mean={pw.mean():.4f}")
    log(f"  platforms: {sorted(df['platform'].unique())}")
    log(f"  is_play_money values: {sorted(df['is_play_money'].unique())} (all real-money)")


if __name__ == "__main__":
    main()
