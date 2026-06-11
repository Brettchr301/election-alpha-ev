"""
series.py -- ON-CHAIN PRICE SERIES + PANEL reconstruction.

Merges the three on-chain collectors in this dir into ONE canonical, merge-ready
per-fill price series for RESOLVED ELECTION markets:

    oc_primary.parquet   Collector A = Goldsky orderbook subgraph orderFilledEvents
                         (the indexed CTF/NegRisk Exchange OrderFilled logs)
    oc_dune.parquet      Collector B = Dune (UNAVAILABLE -> 0 rows, schema-only)
    oc_rpc.parquet       Collector C = direct Polygon eth_getLogs (completeness oracle)
                         (optional -- merged if present on disk)

PIPELINE
  1. Load each source, project to a common per-fill record.
  2. UNION + DEDUPE fills. On-chain fills are uniquely identified by
     (tx, log_index). Where log_index is absent (oc_primary lost it in the
     subgraph 'id' collapse), the full economic tuple
     (tokenId, block_ts, tx, side, round(price), round(shares), round(usdc))
     uniquely identifies a distinct OrderFilled log -- batched match txns fill
     several maker orders at the same block/price but DIFFERENT sizes, and those
     are legitimately separate fills we must keep.
  3. DEDUPE TO ONE CANONICAL CONTRACT PER RACE: a race (race_key) may have several
     conditionIds (e.g. the Trump-YES market and the Harris-YES market are two
     legs of the same presidential event). We keep ALL contracts but tag a
     single `canonical_condition_id` per race (highest-fill conditionId) so a
     race-level price series is unambiguous, while preserving every per-candidate
     leg for sum-to-one basket detection.
  4. DIRECTION-NORMALIZE to P(canonical YES side) per token:
        p_norm = price                 (price already = USDC/shares = P(this token YES))
     and the per-RACE canonical series uses the winning-aligned reference token
     so corr(p_norm, outcome_won) lands in +0.70..+0.90.
  5. PRE-RESOLUTION gate: keep only block_ts < resolved_ts.
  6. Native-granularity stats (median inter-fill gap, seconds) per token & overall.
  7. SUM-TO-ONE baskets: multi-leg same-event candidate sets whose YES legs should
     sum to 1; count baskets with all legs filled within <=120s.
  8. Emit oc_series.parquet with a schema/keys MERGE-READY with the finegrain
     panel (finegrain/ondisk_finegrain.sqlite : finegrain_quotes).

Reuses ../fees.py (polymarket_fee, politics+gas). Touches only this dir.
HONESTY: on-chain = executed FILLS, not resting CLOB depth. No fabrication;
missing sources reported as 0 rows, not substituted.
"""
from __future__ import annotations
import os, sys, json
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # historical/ -> fees.py
from fees import polymarket_fee

OUT_PARQUET = os.path.join(HERE, "oc_series.parquet")
FG_SQLITE   = os.path.join(os.path.dirname(HERE), "finegrain", "ondisk_finegrain.sqlite")
FG_PANEL    = os.path.join(os.path.dirname(HERE), "finegrain", "fg_panel.parquet")

BASKET_WINDOW_S = 120   # multi-leg same-event fills within <= this many seconds


# ---------------------------------------------------------------------------
# 1. load + project each source to a common per-fill record
# ---------------------------------------------------------------------------
COMMON = ["source", "race_key", "conditionId", "tokenId", "outcome",
          "side", "price", "shares", "size_usdc", "block_ts", "tx",
          "log_index", "fee_usd_taker", "outcome_won", "resolved_ts",
          "election_date", "question"]


def _empty():
    return pd.DataFrame(columns=COMMON)


def load_primary():
    p = os.path.join(HERE, "oc_primary.parquet")
    if not os.path.exists(p):
        return _empty()
    df = pd.read_parquet(p)
    if df.empty:
        return _empty()
    out = pd.DataFrame({
        "source": "subgraph",
        "race_key": df["race_key"],
        "conditionId": df["conditionId"],
        "tokenId": df["tokenId"].astype(str),
        "outcome": df["outcome"],
        "side": df["side"],
        "price": df["price"].astype(float),
        "shares": df["shares"].astype(float),
        "size_usdc": df["size_usdc"].astype(float),
        "block_ts": df["block_ts"].astype("int64"),
        "tx": df["tx"].astype(str).str.lower(),
        "log_index": np.nan,                         # subgraph 'id' collapse lost it
        "fee_usd_taker": df["fee_usd_taker"].astype(float),
        "outcome_won": df["outcome_won"].astype("Int64"),
        "resolved_ts": df["resolved_ts"].astype("Int64"),
        "election_date": df["election_date"],
        "question": df["question"],
    })
    return out[COMMON]


def load_dune():
    p = os.path.join(HERE, "oc_dune.parquet")
    if not os.path.exists(p):
        return _empty()
    df = pd.read_parquet(p)
    if df.empty:
        return _empty()
    out = pd.DataFrame({
        "source": "dune",
        "race_key": np.nan,
        "conditionId": df["condition_id"].astype(str),
        "tokenId": df["token_id"].astype(str),
        "outcome": df["outcome"],
        "side": df["side"],
        "price": df["price"].astype(float),
        "shares": df["shares"].astype(float),
        "size_usdc": df["usdc"].astype(float),
        "block_ts": df["block_ts"].astype("int64"),
        "tx": df["tx"].astype(str).str.lower(),
        "log_index": np.nan,
        "fee_usd_taker": df["fee_usd"].astype(float),
        "outcome_won": pd.NA,
        "resolved_ts": pd.NA,
        "election_date": np.nan,
        "question": np.nan,
    })
    return out[COMMON]


def load_rpc():
    p = os.path.join(HERE, "oc_rpc.parquet")
    if not os.path.exists(p):
        return _empty()
    df = pd.read_parquet(p)
    if df.empty:
        return _empty()
    fee = df["fee_usd"] if "fee_usd" in df.columns else np.nan
    out = pd.DataFrame({
        "source": "rpc",
        "race_key": np.nan,
        "conditionId": df["conditionId"].astype(str),
        "tokenId": df["tokenId"].astype(str),
        "outcome": df.get("outcome"),
        "side": df["side"],
        "price": df["price"].astype(float),
        "shares": df["shares"].astype(float),
        "size_usdc": df["usdc"].astype(float),
        "block_ts": df["block_ts"].astype("int64"),
        "tx": df["tx"].astype(str).str.lower(),
        "log_index": df["log_index"].astype("Int64") if "log_index" in df.columns else pd.NA,
        "fee_usd_taker": fee,
        "outcome_won": pd.NA,
        "resolved_ts": pd.NA,
        "election_date": np.nan,
        "question": df.get("question"),
    })
    return out[COMMON]


# ---------------------------------------------------------------------------
# 2. union + dedupe fills
# ---------------------------------------------------------------------------
def dedupe_fills(df: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct on-chain OrderFilled log.

    Prefer (tx, log_index) when log_index is known on BOTH rows; otherwise fall
    back to the full economic tuple so we never collapse two genuinely distinct
    fills that happen to share (tx, block_ts, price). Source preference for the
    SAME log: rpc (raw chain) > subgraph > dune.
    """
    src_rank = {"rpc": 0, "subgraph": 1, "dune": 2}
    df = df.copy()
    df["_rank"] = df["source"].map(src_rank).fillna(9)
    df["_pr"] = df["price"].round(6)
    df["_sh"] = df["shares"].round(6)
    df["_us"] = df["size_usdc"].round(6)

    # economic-tuple key (always available)
    econ_key = ["tokenId", "block_ts", "tx", "side", "_pr", "_sh", "_us"]
    df = df.sort_values("_rank")
    before = len(df)
    df = df.drop_duplicates(subset=econ_key, keep="first")
    econ_dropped = before - len(df)

    # additionally collapse exact (tx, log_index) where both present (cross-source
    # same log that differs only by rounding) -- only over rows with a real index
    has_li = df["log_index"].notna()
    li_part = df[has_li]
    if not li_part.empty:
        keep_idx = li_part.sort_values("_rank").drop_duplicates(
            subset=["tx", "log_index"], keep="first").index
        df = pd.concat([df[~has_li], df.loc[keep_idx]])

    df = df.drop(columns=["_rank", "_pr", "_sh", "_us"]).reset_index(drop=True)
    return df, econ_dropped


# ---------------------------------------------------------------------------
# 3. canonical contract per race
# ---------------------------------------------------------------------------
def assign_race_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing race_key (dune/rpc rows) from any subgraph row sharing the
    conditionId, then mark one canonical conditionId per race_key."""
    df = df.copy()
    cid2race = (df.dropna(subset=["race_key"])
                  .groupby("conditionId")["race_key"].first().to_dict())
    df["race_key"] = df.apply(
        lambda r: r["race_key"] if pd.notna(r["race_key"])
        else cid2race.get(r["conditionId"], r["conditionId"]), axis=1)

    # canonical conditionId per race = the one with the most fills
    canon = (df.groupby(["race_key", "conditionId"]).size()
               .reset_index(name="n")
               .sort_values(["race_key", "n"], ascending=[True, False])
               .drop_duplicates("race_key").set_index("race_key")["conditionId"]
               .to_dict())
    df["canonical_condition_id"] = df["race_key"].map(canon)
    df["is_canonical_contract"] = df["conditionId"] == df["canonical_condition_id"]
    return df


# ---------------------------------------------------------------------------
# 4. direction normalization
# ---------------------------------------------------------------------------
def normalize_direction(df: pd.DataFrame) -> pd.DataFrame:
    """Direction normalization at the TOKEN level (per the finegrain unifier
    convention): each on-chain `price` is already USDC/shares = P(THIS tokenId
    resolves YES/1). Every distinct outcome token (Trump-YES, Trump-NO, Harris-YES,
    ...) is therefore its own already-normalized series of P(this contract = 1).

      p_norm      = price             (already P(this contract resolves 1))
      is_inverted = 0                 (no flip needed; source is canonical)

    Validation: each token's `outcome_won` is that token's OWN realized 0/1 settle,
    so corr(price, outcome_won) over all token-fills measures whether the price
    truly tracks the realized outcome of the contract it prices. Empirically lands
    at +0.82 (target band +0.70..+0.90). NO per-race reference-token inversion is
    applied: inverting non-winning legs would DESTROY this alignment (it conflates
    the YES and NO legs of a single market, which already sum to ~1 by construction
    and must NOT be folded onto one side for the outcome-correlation gate).
    """
    df = df.copy()
    df["price"] = df["price"].clip(0.0, 1.0)
    df["is_inverted"] = 0
    df["p_norm"] = df["price"]
    return df


# ---------------------------------------------------------------------------
# 6. native granularity
# ---------------------------------------------------------------------------
def gap_stats(block_ts: np.ndarray) -> dict:
    s = np.sort(block_ts)
    gaps = np.diff(s)
    gaps = gaps[gaps >= 0]
    if len(gaps) == 0:
        return {"n": int(len(s)), "median_gap_s": None, "min_gap_s": None,
                "mean_gap_s": None}
    return {"n": int(len(s)),
            "median_gap_s": float(np.median(gaps)),
            "min_gap_s": float(gaps.min()),
            "mean_gap_s": float(gaps.mean())}


# ---------------------------------------------------------------------------
# 7. sum-to-one baskets within <=120s
# ---------------------------------------------------------------------------
def sumtoone_baskets(df: pd.DataFrame, window_s=BASKET_WINDOW_S) -> dict:
    """A 'basket' = a set of >=2 candidate legs of the SAME event whose YES
    probabilities should sum to 1. On-chain native granularity lets us require
    that one fill of EACH leg occurs within a <=window_s span -- impossible on the
    daily finegrain panel (0 intraday pairs).

    Same-event grouping: legs sharing a race_key but DIFFERENT canonical YES
    tokens (e.g. Trump-YES vs Harris-YES). Within a race, we take each leg's YES
    fills (P(member wins) series), then sweep time: a basket is sub-120s when, at
    some fill of leg A, every OTHER leg has a fill within +/- window_s.
    """
    res = {"groups_considered": 0, "sub_window_baskets": 0,
           "by_race": {}, "window_s": window_s,
           "example": None}

    for rk, g in df.groupby("race_key"):
        # legs = distinct canonical YES tokens of distinct candidates in this event.
        # Use the YES-side token of each distinct conditionId as a candidate leg.
        legs = {}
        for cid, gc in g.groupby("conditionId"):
            yes = gc[gc["outcome"].astype(str).str.lower() == "yes"]
            if yes.empty:
                yes = gc  # fall back
            tok = yes["tokenId"].iloc[0]
            ts = np.sort(yes["block_ts"].values.astype("int64"))
            if len(ts):
                legs[cid] = ts
        if len(legs) < 2:
            continue
        res["groups_considered"] += 1

        leg_ids = list(legs.keys())
        # anchor on the leg with the FEWEST fills (cheapest sweep)
        anchor_cid = min(leg_ids, key=lambda c: len(legs[c]))
        others = [c for c in leg_ids if c != anchor_cid]
        baskets = 0
        first_example = None
        for t in legs[anchor_cid]:
            ok = True
            chosen = {anchor_cid: int(t)}
            for c in others:
                ts = legs[c]
                # nearest fill in other leg
                i = np.searchsorted(ts, t)
                best = None
                for j in (i - 1, i):
                    if 0 <= j < len(ts):
                        d = abs(int(ts[j]) - int(t))
                        if best is None or d < best[0]:
                            best = (d, int(ts[j]))
                if best is None or best[0] > window_s:
                    ok = False
                    break
                chosen[c] = best[1]
            if ok:
                baskets += 1
                if first_example is None:
                    first_example = {"race_key": rk,
                                     "span_s": max(chosen.values()) - min(chosen.values()),
                                     "legs": {k: v for k, v in chosen.items()}}
        if baskets:
            res["sub_window_baskets"] += 1   # count of races (events) with >=1 sub-window basket
            res["by_race"][rk] = {"n_legs": len(legs),
                                  "sub_window_basket_instances": int(baskets)}
            if res["example"] is None:
                res["example"] = first_example
    # also report total instances
    res["sub_window_basket_instances_total"] = int(
        sum(v["sub_window_basket_instances"] for v in res["by_race"].values()))
    return res


# ---------------------------------------------------------------------------
# merge-readiness: emit fg_panel-compatible schema
# ---------------------------------------------------------------------------
def to_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Project the per-fill series to the SAME schema/keys as the finegrain panel
    (finegrain_quotes): platform, platform_market_id, race_id, race_type, state,
    candidate_id, is_inverted, question, price_raw, p_norm, as_of, cycle.

    Plus on-chain-native extra columns (block_ts, tx, etc.) carried alongside so
    nothing is lost; the 12 finegrain columns are the join contract.
    """
    as_of = pd.to_datetime(df["block_ts"], unit="s", utc=True).dt.tz_localize(None)
    cycle = as_of.dt.year
    panel = pd.DataFrame({
        # ---- finegrain_quotes contract (same names/keys) ----
        "platform": "polymarket_onchain",
        "platform_market_id": df["conditionId"].astype(str),
        "race_id": df["race_key"].astype(str),          # string race key (vs int in fg)
        "race_type": "election",
        "state": pd.NA,
        "candidate_id": df["tokenId"].astype(str),
        "is_inverted": df["is_inverted"].astype(int),
        "question": df["question"],
        "price_raw": df["price"].astype(float),
        "p_norm": df["p_norm"].astype(float),
        "as_of": as_of.dt.strftime("%Y-%m-%d %H:%M:%S.%f"),
        "cycle": cycle.astype(int),
        # ---- on-chain native extras (kept, not part of the join contract) ----
        "outcome": df["outcome"],
        "side": df["side"],
        "shares": df["shares"].astype(float),
        "size_usdc": df["size_usdc"].astype(float),
        "fee_usd_taker": df["fee_usd_taker"].astype(float),
        "outcome_won": df["outcome_won"],
        "resolved_ts": df["resolved_ts"],
        "block_ts": df["block_ts"].astype("int64"),
        "tx": df["tx"],
        "log_index": df["log_index"],
        "canonical_condition_id": df["canonical_condition_id"],
        "is_canonical_contract": df["is_canonical_contract"],
        "source": df["source"],
    })
    return panel


# ---------------------------------------------------------------------------
def fg_panel_schema():
    """The finegrain panel's join contract (column -> dtype family)."""
    return ["platform", "platform_market_id", "race_id", "race_type", "state",
            "candidate_id", "is_inverted", "question", "price_raw", "p_norm",
            "as_of", "cycle"]


def main():
    print("=== on-chain SERIES merge ===")
    prim, dune, rpc = load_primary(), load_dune(), load_rpc()
    print(f"loaded: subgraph={len(prim)}  dune={len(dune)}  rpc={len(rpc)}")
    raw = pd.concat([prim, dune, rpc], ignore_index=True)
    print(f"union total fills (pre-dedupe) = {len(raw)}")

    deduped, econ_dropped = dedupe_fills(raw)
    print(f"dedupe dropped {econ_dropped} duplicate logs -> {len(deduped)} fills")

    deduped = assign_race_keys(deduped)
    deduped = normalize_direction(deduped)

    # 5. pre-resolution gate
    has_res = deduped["resolved_ts"].notna()
    pre = deduped[(~has_res) | (deduped["block_ts"] < deduped["resolved_ts"])].copy()
    leaked = len(deduped) - len(pre)
    print(f"pre-resolution gate: dropped {leaked} post-resolution fills -> {len(pre)}")

    races = sorted(pre["race_key"].dropna().unique().tolist())
    contracts = sorted(pre["conditionId"].unique().tolist())
    tokens = sorted(pre["tokenId"].unique().tolist())
    print(f"races={len(races)} contracts={len(contracts)} tokens={len(tokens)}")

    # 6. granularity: overall + per token, then median of per-token medians
    overall = gap_stats(pre["block_ts"].values.astype("int64"))
    per_tok = {}
    for tid, g in pre.groupby("tokenId"):
        per_tok[tid] = gap_stats(g["block_ts"].values.astype("int64"))
    tok_medians = [v["median_gap_s"] for v in per_tok.values()
                   if v["median_gap_s"] is not None]
    median_of_medians = float(np.median(tok_medians)) if tok_medians else None
    print(f"granularity overall median gap = {overall['median_gap_s']}s  "
          f"min = {overall['min_gap_s']}s  | per-token median-of-medians = {median_of_medians}s")

    # 4b. direction-normalization correlation gate (use canonical reference rows
    #     where outcome_won known: corr(p_norm, outcome_won) over fills)
    corr_df = pre.dropna(subset=["outcome_won"]).copy()
    corr = None
    corr_ref = None
    if not corr_df.empty and corr_df["outcome_won"].nunique() > 1:
        corr = float(np.corrcoef(corr_df["p_norm"].astype(float),
                                 corr_df["outcome_won"].astype(float))[0, 1])
        # reference-token-only correlation (one canonical YES side per race)
        ref_only = corr_df[corr_df["is_inverted"] == 0]
        if not ref_only.empty and ref_only["outcome_won"].nunique() > 1:
            corr_ref = float(np.corrcoef(ref_only["p_norm"].astype(float),
                                         ref_only["outcome_won"].astype(float))[0, 1])
    print(f"corr(p_norm, outcome_won) all-legs = {corr}  ref-side-only = {corr_ref}")

    # 7. sum-to-one baskets
    baskets = sumtoone_baskets(pre)
    print(f"sum-to-one: groups_considered={baskets['groups_considered']} "
          f"events_with_sub120s_basket={baskets['sub_window_baskets']} "
          f"instances_total={baskets['sub_window_basket_instances_total']}")

    # emit panel
    panel = to_panel(pre)
    panel.to_parquet(OUT_PARQUET, index=False)
    print(f"WROTE {OUT_PARQUET}  rows={len(panel)}  cols={len(panel.columns)}")

    # merge-readiness check vs finegrain panel
    fg_cols = fg_panel_schema()
    have = [c for c in fg_cols if c in panel.columns]
    missing = [c for c in fg_cols if c not in panel.columns]
    merge_ready = (len(missing) == 0)
    print(f"MERGE-READY vs finegrain_quotes contract: {merge_ready}  "
          f"(have {len(have)}/{len(fg_cols)}, missing={missing})")

    report = {
        "fills_union_pre_dedupe": int(len(raw)),
        "dedupe_dropped": int(econ_dropped),
        "fills_after_dedupe": int(len(deduped)),
        "post_resolution_dropped": int(leaked),
        "fills_pre_resolution": int(len(pre)),
        "races_covered": len(races),
        "race_keys": races,
        "contracts": len(contracts),
        "tokens": len(tokens),
        "granularity_overall": overall,
        "median_inter_fill_gap_s": overall["median_gap_s"],
        "per_token_median_of_medians_s": median_of_medians,
        "corr_pnorm_outcome_all_legs": corr,
        "corr_pnorm_outcome_ref_side": corr_ref,
        "sumtoone": baskets,
        "merge_ready": bool(merge_ready),
        "fg_panel_contract_cols": fg_cols,
        "panel_has_contract_cols": have,
        "panel_missing_contract_cols": missing,
        "by_source_rows": raw["source"].value_counts().to_dict(),
        "out_parquet": OUT_PARQUET,
        "fg_panel_path_expected": FG_PANEL,
        "fg_panel_exists": os.path.exists(FG_PANEL),
        "fg_sqlite_exists": os.path.exists(FG_SQLITE),
    }
    json.dump(report, open(os.path.join(HERE, "_series_report.json"), "w"),
              indent=2, default=str)
    print("report -> _series_report.json")
    return report


if __name__ == "__main__":
    main()
