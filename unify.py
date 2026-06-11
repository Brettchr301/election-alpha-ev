"""
UNIFIER: merge src_arbdb + src_other into ONE canonical resolved-markets dataset.

Canonical key decisions (auditable):
  - A "market" = one canonical winner-resolving contract for a (cycle, race_id, venue).
  - venue collapses polymarket_hf -> polymarket (same real-money venue/family).
  - Within a (cycle, race_id, venue) we may have MANY platform_market_id contracts.
    Leakage rule (2): pick ONE canonical contract per market; do NOT average
    heterogeneous questions. We pick the platform_market_id with the most
    pre-election quotes AND the widest as_of span (longest usable history) so the
    decision-time features (T-30/T-7/T-1) are most likely populated.
  - Dedup: the SAME race can legitimately appear on >1 venue; those are distinct
    fillable contracts (one bet each), so they stay as separate markets. Dedup is
    only WITHIN a venue (collapse many contract ids -> one canonical).

Leakage filters enforced (asserted):
  (1) as_of < election_date for every row.
  (2) one canonical contract per (cycle,race_id,venue).
  (3) features later use only price/time/cross-venue; NO text / winner_name here
      they are carried in the per-market table ONLY for documentation, never in features.
  (4) NULL race_id already dropped upstream (re-assert).
  (5) Real-money set EXCLUDES manifold (is_play_money). Manifold kept, tagged.

Outputs:
  data/resolved_markets.parquet  -> one row per (market_id, as_of) quote
  data/market_outcomes.parquet   -> one row per canonical market w/ realized outcome
"""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(r".")
DATA = ROOT / "data"

def load():
    a = pd.read_parquet(DATA / "src_arbdb.parquet")
    o = pd.read_parquet(DATA / "src_other.parquet")
    df = pd.concat([a, o], ignore_index=True)
    df["source_platform"] = df["platform"]
    df["venue"] = df["platform"].replace({"polymarket_hf": "polymarket"})
    # LEAK-FREE label: did THIS tradeable contract's own YES side resolve true?
    #   is_inverted==0 -> contract YES == race winner side -> resolves YES (1)
    #   is_inverted==1 -> contract YES == losing side      -> resolves NO  (0)
    # This is independent of price; betting RAW `price` and winning iff label==1
    # is an honest, fillable bet (NOT the winner-inverted p_win, which leaks).
    df["contract_label"] = (df["is_inverted"] == 0).astype("int8")
    return df

def assert_clean(df):
    assert df["race_id"].isna().sum() == 0, "NULL race_id present"
    assert (df["as_of"] >= df["election_date"]).sum() == 0, "LEAKAGE: as_of >= election_date"
    assert df["p_win"].isna().sum() == 0, "NaN p_win"
    assert df["outcome"].isna().sum() == 0, "NaN outcome"
    assert df["is_inverted"].isin([0, 1]).all(), "is_inverted not in {0,1}"
    assert df["p_win"].between(0, 1).all(), "p_win out of [0,1]"

def pick_canonical_contract(df):
    """For each (cycle,race_id,venue) choose ONE platform_market_id.
    Score = (#pre-election quotes) then (as_of span in days). Tie-break by id."""
    g = (df.groupby(["cycle", "race_id", "venue", "platform_market_id"])
           .agg(n_quotes=("as_of", "size"),
                first_as_of=("as_of", "min"),
                last_as_of=("as_of", "max"))
           .reset_index())
    g["span_days"] = (g["last_as_of"] - g["first_as_of"]).dt.total_seconds() / 86400.0
    g = g.sort_values(["cycle", "race_id", "venue", "n_quotes", "span_days", "platform_market_id"],
                      ascending=[True, True, True, False, False, True])
    canon = g.drop_duplicates(["cycle", "race_id", "venue"], keep="first")
    return canon[["cycle", "race_id", "venue", "platform_market_id"]].copy()

def main():
    df = load()
    assert_clean(df)
    print(f"[unify] loaded {len(df):,} quote rows across {df['venue'].nunique()} venues")

    canon = pick_canonical_contract(df)
    canon["market_id"] = (canon["cycle"].astype(str) + "|" + canon["race_id"].astype(str)
                          + "|" + canon["venue"])
    print(f"[unify] canonical markets (cycle x race x venue): {len(canon):,}")

    # keep only quotes belonging to the chosen canonical contract per market
    keyed = df.merge(canon, on=["cycle", "race_id", "venue", "platform_market_id"], how="inner")
    assert_clean(keyed)

    # --- resolved_markets.parquet : one row per (market_id, as_of) quote ---
    quote_cols = ["market_id", "cycle", "race_id", "venue", "source_platform",
                  "platform_market_id", "race_type", "state", "is_play_money",
                  "as_of", "election_date", "price", "is_inverted", "p_win",
                  "contract_label", "outcome"]
    q = keyed[quote_cols].sort_values(["market_id", "as_of"]).reset_index(drop=True)
    # dedup exact duplicate (market_id, as_of) quotes -> keep last (most recent ingest order)
    before = len(q)
    q = q.drop_duplicates(["market_id", "as_of"], keep="last").reset_index(drop=True)
    print(f"[unify] resolved_markets rows: {len(q):,} (dropped {before-len(q):,} dup (market,as_of))")
    q.to_parquet(DATA / "resolved_markets.parquet", index=False)

    # --- market_outcomes.parquet : one row per canonical market ---
    agg = (q.groupby("market_id")
             .agg(cycle=("cycle", "first"),
                  race_id=("race_id", "first"),
                  venue=("venue", "first"),
                  race_type=("race_type", "first"),
                  state=("state", "first"),
                  is_play_money=("is_play_money", "first"),
                  election_date=("election_date", "first"),
                  platform_market_id=("platform_market_id", "first"),
                  n_quotes=("as_of", "size"),
                  first_as_of=("as_of", "min"),
                  last_as_of=("as_of", "max"),
                  contract_label=("contract_label", "first"),
                  outcome=("outcome", "first"))
             .reset_index())
    # carry winner_party/name for the per-market table (documentation ONLY, never a feature)
    wm = keyed.groupby("market_id")[["winner_party", "winner_name"]].first().reset_index()
    agg = agg.merge(wm, on="market_id", how="left")
    # sanity: one outcome/label per canonical market
    assert keyed.groupby("market_id")["outcome"].nunique().max() == 1, "multiple outcomes in a market"
    assert keyed.groupby("market_id")["contract_label"].nunique().max() == 1, "multiple contract_labels in a market"
    agg.to_parquet(DATA / "market_outcomes.parquet", index=False)
    print(f"[unify] market_outcomes rows: {len(agg):,}")

    # ---- REPORT provable n ----
    print("\n" + "=" * 64)
    print("PROVABLE n  (canonical markets = race x venue, one bet each)")
    print("=" * 64)
    real = agg[~agg["is_play_money"]]
    play = agg[agg["is_play_money"]]
    print(f"REAL-MONEY canonical markets: {len(real)}")
    print(f"PLAY-MONEY (manifold, calibration only): {len(play)}")
    print("\nREAL per cycle:")
    print(real.groupby("cycle").size().to_string())
    print("\nREAL per venue:")
    print(real.groupby("venue").size().to_string())
    print("\nREAL per (cycle, venue):")
    print(real.groupby(["cycle", "venue"]).size().to_string())
    print("\nREAL distinct RACES (union across venues, dedup):",
          real[["cycle", "race_id"]].drop_duplicates().shape[0])
    print("  per cycle:", real.groupby("cycle")["race_id"].nunique().to_dict())
    print("\nPLAY (manifold) per cycle:")
    print(play.groupby("cycle").size().to_string())
    print("\nLEAK-FREE label balance (contract_label = did THIS canonical contract YES resolve true):")
    print("  REAL:", real["contract_label"].value_counts().to_dict())
    print("  (winner-inverted 'outcome' is degenerate=1 by construction -> NOT a valid bet label)")
    return q, agg

if __name__ == "__main__":
    main()
