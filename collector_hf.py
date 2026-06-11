#!/usr/bin/env python
"""
COLLECTOR HF (round-2 rebuild) — clean per-token contracts from the HuggingFace
Polymarket dump. This REPLACES the corrupt is_inverted/p_win path that produced
corr(decision_price, label) = -0.17 in round-1.

KEY FIX (CONTRACT-MATCH, spec defect #1 + #2):
  A Polymarket binary market has token1/token2 with answer1/answer2 (usually
  Yes/No). outcome_prices = final settlement => token1 won iff outcome_prices[0] ~ 1.
  We take token1 as the ONE canonical fillable contract per market:
     decision_price = token1's traded price (mid) at the decision time
     label          = 1 if token1 resolved YES (its own outcome_price ~ 1) else 0
  Price and label now face the SAME token. No is_inverted, no p_win inversion.

DEDUP (spec defect #2): one canonical contract per market id; and a market_id is
  globally unique on Polymarket, so there are no cross-venue contradictory dupes.

LEAK-FREE: only trades with timestamp < end_date are kept for price features
  (asserted downstream). outcome_prices is used ONLY for the label, never as a feature.

Outputs:
  data/hf_markets.parquet      one row per canonical market (token1 contract) + label
  data/hf_token_prices.parquet daily last-price per target token1 (pre-resolution)
"""
import ast, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

DUMP = Path(r"~\OneDrive\Documents\polymarket_huggingface_dump")
OUT = Path(r".\data")
OUT.mkdir(parents=True, exist_ok=True)

WINNER_RE = (r"\bwin\b|\belect|senate|governor|gubernatorial|president|\bhouse\b|"
             r"control|nominee|nomination|primary|incumbent|reelect|re-elect|"
             r"flip|majority|seat")


def parse_op(s):
    try:
        a = ast.literal_eval(s)
        return float(a[0]), float(a[1])
    except Exception:
        return (np.nan, np.nan)


def build_market_table():
    m = pd.read_parquet(DUMP / "markets.parquet", columns=[
        "id", "question", "slug", "condition_id", "token1", "token2",
        "answer1", "answer2", "closed", "outcome_prices", "volume",
        "end_date", "event_title"])
    idx = pd.read_csv(DUMP / "election_markets_with_cycle.csv")
    m["id"] = m["id"].astype(str)
    idx["id"] = idx["id"].astype(str)
    me = m.merge(idx[["id", "cycle"]], on="id", how="inner")

    op = me["outcome_prices"].apply(parse_op)
    me["p1"] = op.apply(lambda x: x[0])
    me["p2"] = op.apply(lambda x: x[1])
    # resolved & decisive (token1 settled to ~0 or ~1)
    me = me[(me["closed"] == 1) &
            (((me["p1"] > 0.98) | (me["p1"] < 0.02)))].copy()
    me["label"] = (me["p1"] > 0.5).astype(int)  # token1 (YES) won?

    # winner / election-resolving questions only (bettable winner contracts)
    mask = me["question"].str.contains(WINNER_RE, case=False, na=False, regex=True)
    me = me[mask].copy()

    # token1 must be a usable asset id
    me = me[me["token1"].notna() & (me["token1"].astype(str).str.len() > 5)].copy()
    me["token1"] = me["token1"].astype(str)
    me["end_date"] = pd.to_datetime(me["end_date"], utc=True)
    me = me.dropna(subset=["end_date"])
    me = me.drop_duplicates("id").reset_index(drop=True)
    return me


def stream_token_prices(target_assets, end_by_asset):
    """Stream trades.parquet row-groups; keep daily last price for target token1s,
    only for trades strictly before that market's end_date (leak-free)."""
    pf = pq.ParquetFile(DUMP / "trades.parquet")
    n_rg = pf.num_row_groups
    keep = {}  # asset -> dict(day_ts -> (last_ts, price))
    end_ns = {a: int(pd.Timestamp(end_by_asset[a]).value) for a in end_by_asset}
    t0 = time.time()
    for rg in range(n_rg):
        tb = pf.read_row_group(rg, columns=["timestamp", "asset_id", "price"]).to_pandas()
        tb = tb[tb["asset_id"].isin(target_assets)]
        if tb.empty:
            if rg % 50 == 0:
                print(f"  rg {rg}/{n_rg} (no hits) {time.time()-t0:.0f}s", flush=True)
            continue
        for a, sub in tb.groupby("asset_id"):
            e_ns = end_ns.get(a)
            ts = sub["timestamp"].values.astype("int64")
            ts_ns = ts * 1_000_000_000
            pr = sub["price"].values.astype(float)
            ok = ts_ns < e_ns  # strictly before resolution
            ts, ts_ns, pr = ts[ok], ts_ns[ok], pr[ok]
            if ts.size == 0:
                continue
            d = keep.setdefault(a, {})
            day = (ts // 86400) * 86400
            for dd, tt, pp in zip(day, ts, pr):
                cur = d.get(dd)
                if cur is None or tt >= cur[0]:
                    d[dd] = (tt, pp)
        if rg % 25 == 0:
            print(f"  rg {rg}/{n_rg} hits, {len(keep)} assets so far {time.time()-t0:.0f}s", flush=True)
    rows = []
    for a, d in keep.items():
        for dd, (tt, pp) in d.items():
            rows.append((a, tt, pp))
    px = pd.DataFrame(rows, columns=["token1", "ts", "price"])
    px["as_of"] = pd.to_datetime(px["ts"], unit="s", utc=True)
    return px


def main():
    print("[hf] building market table...", flush=True)
    me = build_market_table()
    print(f"[hf] candidate resolved winner markets: {len(me)} "
          f"by cycle {me.groupby('cycle').size().to_dict()}", flush=True)
    me.to_parquet(OUT / "hf_markets.parquet", index=False)

    targets = set(me["token1"].tolist())
    end_by_asset = dict(zip(me["token1"], me["end_date"]))
    print(f"[hf] streaming trades for {len(targets)} target token1s...", flush=True)
    px = stream_token_prices(targets, end_by_asset)
    print(f"[hf] token-price daily rows: {len(px)} for {px['token1'].nunique()} tokens", flush=True)
    px.to_parquet(OUT / "hf_token_prices.parquet", index=False)

    # coverage
    cov = me.merge(px.groupby("token1").size().rename("nq"), on="token1", how="left")
    cov["nq"] = cov["nq"].fillna(0)
    print(f"[hf] markets with >=1 pre-resolution quote: {(cov['nq']>0).sum()} / {len(cov)}")
    print(f"[hf] markets with >=7 quotes: {(cov['nq']>=7).sum()}")
    print("[hf] by cycle (markets with quotes):")
    print(cov[cov["nq"] > 0].groupby("cycle").size().to_string())


if __name__ == "__main__":
    main()
