#!/usr/bin/env python
"""
UNIFIER v2 -- merge the three curated national sources into ONE canonical dataset.

INPUTS (curated, per-source already cleaned):
  data/nat_polymarket.parquet   (HF Polymarket token contracts; price faces own label)
  data/nat_arbdb_github.parquet (election_arb.db canonical + GitHub midterm dump)
  data/nat_other.parquet        (PredictIt real-money + Manifold play-money)
  data/nat_fundamentals.parquet (MIT pres-return-derived state/cycle features)

CANONICAL-CONTRACT CONVENTION (defect-1 fix: price MUST face its own label)
  Every emitted contract is oriented so:
      yes_price  = P(this contract's YES side)
      yes_label  = 1 iff that YES side resolved TRUE
  Per source:
    * polymarket  : price=token1 price, outcome=token1 YES resolution  -> direct.
    * arbdb/github: rows stored winner-perspective with is_inverted flag.
        literal-contract YES won iff is_inverted==0  -> yes_price=price,
        yes_label=(is_inverted==0). (validated: p_win==price when not inverted,
        ==1-price when inverted). combo_control (is_inverted==-1) DROPPED (no
        single-sided YES semantics).
    * predictit   : trust contract_label in {0,1} ONLY (1=YES won, 0=YES lost);
        contract_label==-1 = orientation UNKNOWN -> DROPPED (was the -0.04 bug).
        manifold (is_play_money) -> tagged, EXCLUDED from real-money provable set.

DEDUP (defect-2 fix): one canonical winner-resolving contract per (cycle, race).
  race_key = (cycle, office, state, race_id-or-question-family). Among candidate
  contracts for a race we keep ONE -- the contract with the most pre-election
  quote coverage (ties -> highest mean price = the favorite/most-liquid side).
  This guarantees max 1 row per (canonical_market, as_of) and 1 outcome per race.

LEAKAGE (defect-3 fix): only quotes with as_of < election_date are retained for the
  price series; outcome lives ONLY in the separate outcome table / label column.

OUTPUTS:
  data/resolved_markets_v2.parquet  one row per (canonical_market_uid, as_of) quote
  data/market_outcomes_v2.parquet   one row per canonical_market_uid (race outcome)
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(r".\data")

# canonical schema for the per-quote table
QUOTE_COLS = [
    "canonical_market_uid", "race_key", "source", "platform", "is_play_money",
    "office", "state", "cycle", "election_date", "as_of", "yes_price",
    "question", "src_contract_id",
]
OUT_COLS = [
    "canonical_market_uid", "race_key", "source", "platform", "is_play_money",
    "office", "state", "cycle", "election_date", "yes_label",
    "winner_party", "winner_name", "question", "src_contract_id",
]


def _norm_office(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "OTHER"
    x = str(x).upper()
    m = {
        "PRESIDENT": "PRESIDENT", "PRESIDENTIAL": "PRESIDENT",
        "SENATE": "SENATE", "GOVERNOR": "GOVERNOR", "GOV": "GOVERNOR",
        "HOUSE": "HOUSE", "PRIMARY": "PRIMARY",
        "SENATE_CONTROL": "SENATE_CONTROL", "HOUSE_CONTROL": "HOUSE_CONTROL",
        "COMBO_CONTROL": "COMBO_CONTROL",
    }
    return m.get(x, x)


def load_polymarket():
    df = pd.read_parquet(DATA / "nat_polymarket.parquet").copy()
    df["as_of"] = pd.to_datetime(df["as_of"]).dt.tz_localize(None)
    df["election_date"] = pd.to_datetime(df["election_date"]).dt.tz_localize(None)
    df["source"] = "polymarket_hf"
    df["is_play_money"] = False
    df["office"] = df["office"].map(_norm_office)
    df["yes_price"] = df["price"].astype(float)
    df["yes_label"] = df["outcome"].astype(int)        # token1 YES resolution
    df["src_contract_id"] = df["market_uid"].astype(str)
    df["winner_party"] = None
    df["winner_name"] = None
    # race_key: a polymarket token is its own contract; treat market_uid as the race
    df["race_key"] = ("PM|" + df["cycle"].astype(str) + "|" + df["office"]
                      + "|" + df["state"].fillna("US").astype(str) + "|" + df["market_uid"].astype(str))
    return df


def load_arbdb():
    df = pd.read_parquet(DATA / "nat_arbdb_github.parquet").copy()
    df = df[df["is_inverted"].isin([0, 1])].copy()       # drop combo joint (-1)
    df["as_of"] = pd.to_datetime(df["as_of"]).dt.tz_localize(None)
    df["election_date"] = pd.to_datetime(df["election_date"]).dt.tz_localize(None)
    df["source"] = df["origin"].map({"arbdb": "arbdb", "github": "github_midterm"})
    df["is_play_money"] = df["is_play_money"].astype(bool)
    df["office"] = df["race_type"].map(_norm_office)
    df["yes_price"] = df["price"].astype(float)
    df["yes_label"] = (df["is_inverted"] == 0).astype(int)  # literal YES won iff not inverted
    df["src_contract_id"] = df["platform_market_id"].astype(str)
    df["state"] = df["state"].fillna("US")
    df["race_key"] = ("AB|" + df["cycle"].astype(str) + "|" + df["office"]
                      + "|" + df["state"].astype(str) + "|" + df["race_id"].astype(str))
    return df


def load_predictit():
    df = pd.read_parquet(DATA / "nat_other.parquet").copy()
    # real-money predictit with KNOWN orientation only; manifold tagged separately
    real = df[(~df["is_play_money"]) & (df["contract_label"].isin([0, 1]))].copy()
    real["as_of"] = pd.to_datetime(real["as_of"]).dt.tz_localize(None)
    real["election_date"] = pd.to_datetime(real["election_date"]).dt.tz_localize(None)
    real["source"] = "predictit"
    real["is_play_money"] = False
    real["office"] = real["race_type"].map(_norm_office)
    real["yes_price"] = real["price"].astype(float)
    real["yes_label"] = real["contract_label"].astype(int)  # 1=YES won, 0=YES lost
    real["src_contract_id"] = real["platform_market_id"].astype(str)
    real["state"] = real["state"].fillna("US")
    real["winner_party"] = real["winner_party"]
    real["winner_name"] = real["winner_name"]
    real["race_key"] = ("PI|" + real["cycle"].astype(str) + "|" + real["office"]
                        + "|" + real["state"].astype(str) + "|" + real["race_id"].astype(str))
    return real


def load_manifold():
    df = pd.read_parquet(DATA / "nat_other.parquet").copy()
    man = df[df["is_play_money"]].copy()
    if len(man) == 0:
        return man
    man = man[man["contract_label"].isin([0, 1])].copy()
    man["as_of"] = pd.to_datetime(man["as_of"]).dt.tz_localize(None)
    man["election_date"] = pd.to_datetime(man["election_date"]).dt.tz_localize(None)
    man["source"] = "manifold"
    man["is_play_money"] = True
    man["office"] = man["race_type"].map(_norm_office)
    man["yes_price"] = man["price"].astype(float)
    man["yes_label"] = man["contract_label"].astype(int)
    man["src_contract_id"] = man["platform_market_id"].astype(str)
    man["state"] = man["state"].fillna("US")
    man["race_key"] = ("MF|" + man["cycle"].astype(str) + "|" + man["office"]
                       + "|" + man["state"].astype(str) + "|" + man["race_id"].astype(str))
    return man


def main():
    parts = []
    for fn in (load_polymarket, load_arbdb, load_predictit, load_manifold):
        d = fn()
        if "winner_party" not in d:
            d["winner_party"] = None
        if "winner_name" not in d:
            d["winner_name"] = None
        parts.append(d)
    allq = pd.concat(parts, ignore_index=True, sort=False)

    # LEAKAGE FILTER: keep only pre-election quotes for the price series
    allq = allq[allq["as_of"] < allq["election_date"]].copy()

    # one canonical_market_uid per src contract (src + race_key + src_contract_id + label-side)
    allq["src_contract_uid"] = (allq["source"] + "::" + allq["race_key"]
                                + "::" + allq["src_contract_id"])

    # ---- CROSS-SOURCE race identity (defect-2: collapse same real race across venues) ----
    # State-level single-winner races (SENATE/GOVERNOR/HOUSE/PRESIDENT with a real
    # state) are the SAME race across sources -> share a venue-agnostic race_key so a
    # 2022 AZ-Governor on arbdb and on PredictIt dedupe to ONE canonical contract.
    # PRIMARY / *_CONTROL / US-national markets stay source/market-distinct (they are
    # genuinely different contracts, not cross-venue dupes).
    singlewin = (allq["office"].isin(["SENATE", "GOVERNOR", "HOUSE", "PRESIDENT"])
                 & (allq["state"].fillna("US") != "US"))
    allq.loc[singlewin, "race_key"] = (
        "RACE|" + allq.loc[singlewin, "cycle"].astype(str) + "|"
        + allq.loc[singlewin, "office"] + "|" + allq.loc[singlewin, "state"].astype(str))

    # ---- DEDUP to one canonical contract per (race_key) ----
    # score each src contract by pre-election quote coverage; tiebreak by mean price.
    cov = (allq.groupby(["race_key", "src_contract_uid"])
                .agg(n_quotes=("yes_price", "size"),
                     mean_price=("yes_price", "mean"),
                     is_play=("is_play_money", "first"),
                     yes_label=("yes_label", "first"))
                .reset_index())
    cov["real_money"] = (~cov["is_play"]).astype(int)
    # contradictory cross-venue labels for a collapsed race (report, don't silently keep)
    contra = (cov.groupby("race_key")["yes_label"].nunique() > 1)
    n_contra = int(contra.sum())
    # prefer real-money, then most pre-election coverage, then favorite (mean price)
    cov = cov.sort_values(["race_key", "real_money", "n_quotes", "mean_price"],
                          ascending=[True, False, False, False])
    chosen = cov.drop_duplicates("race_key", keep="first")[["race_key", "src_contract_uid"]]
    chosen["canonical_market_uid"] = chosen["src_contract_uid"]
    keep = allq.merge(chosen[["src_contract_uid", "canonical_market_uid"]],
                      on="src_contract_uid", how="inner")

    # per-quote canonical table
    quotes = keep[[c for c in QUOTE_COLS if c in keep.columns]].copy()
    quotes = quotes.drop_duplicates(["canonical_market_uid", "as_of"]).reset_index(drop=True)
    quotes = quotes.sort_values(["canonical_market_uid", "as_of"]).reset_index(drop=True)

    # per-market outcome table (one row per canonical contract)
    out = (keep.sort_values("as_of")
               .groupby("canonical_market_uid", as_index=False)
               .agg(race_key=("race_key", "first"),
                    source=("source", "first"),
                    platform=("platform", "first"),
                    is_play_money=("is_play_money", "first"),
                    office=("office", "first"),
                    state=("state", "first"),
                    cycle=("cycle", "first"),
                    election_date=("election_date", "first"),
                    yes_label=("yes_label", "first"),
                    winner_party=("winner_party", "first"),
                    winner_name=("winner_name", "first"),
                    question=("question", "first"),
                    src_contract_id=("src_contract_id", "first")))

    # integrity asserts
    assert (quotes.groupby(["canonical_market_uid", "as_of"]).size().max() == 1), \
        "DEDUP FAIL: >1 quote per (market,as_of)"
    assert out["canonical_market_uid"].is_unique, "DEDUP FAIL: market not unique in outcomes"
    assert out.groupby("race_key").size().max() == 1, "DEDUP FAIL: >1 canonical contract per race"
    assert (quotes["as_of"] < quotes["election_date"]).all(), "LEAKAGE in quotes"

    quotes.to_parquet(DATA / "resolved_markets_v2.parquet", index=False)
    out.to_parquet(DATA / "market_outcomes_v2.parquet", index=False)

    print(f"[unify_v2] quotes rows={len(quotes):,}  canonical markets={out['canonical_market_uid'].nunique():,}")
    print(f"           unique races={out['race_key'].nunique():,}  cross-venue contradictory races resolved={n_contra}")
    rm = out[~out["is_play_money"]]
    print(f"           real-money canonical markets={len(rm):,}  (play-money excluded={out['is_play_money'].sum():,})")
    print("  by source (real-money):")
    print(rm["source"].value_counts().to_string())
    print("  by cycle (real-money):")
    print(rm["cycle"].value_counts().sort_index().to_string())
    print("  by office (real-money):")
    print(rm["office"].value_counts().to_string())
    return quotes, out


if __name__ == "__main__":
    main()
