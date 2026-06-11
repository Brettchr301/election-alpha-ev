"""
FEATURE BUILDER: model-input features at decision times T-30 / T-7 / T-1 days
before election_date, for each canonical resolved market.

STRICTLY PRE-DECISION. For a decision time t = election_date - H days:
  - decision_price        : last canonical p_win quote with as_of <= t   (no peeking)
  - days_to_resolution    : (election_date - t)/day  == H  (time-to-resolution)
  - drift_7d              : decision_price - (last p_win at-or-before t-7d)
  - drift_30d             : decision_price - (last p_win at-or-before t-30d)
  - vol_30d               : std of p_win quotes in (t-30d, t]
  - n_quotes_30d          : count of quotes in (t-30d, t]
  - hours_since_quote     : staleness of decision_price (t - that quote's as_of)
  - cross-venue (per RACE, real-money venues only, computed at t):
        consensus_price   : mean decision_price across venues quoting that race at t
        dispersion        : max-min decision_price across those venues
        n_venues          : how many real venues had a usable price at t
  - edge_vs_consensus     : decision_price - consensus_price

Label is in a SEPARATE column: outcome (0/1).  NO text / winner_name features.
A feature row is emitted ONLY if a real decision_price exists at t (as_of <= t),
i.e. the market had pre-decision history at that horizon (else the bet is unplaceable).

Output: data/features.parquet  (one row per (market_id, horizon)).
"""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(r".")
DATA = ROOT / "data"
HORIZONS = [30, 7, 1]  # days before election

def last_at_or_before(times, vals, t):
    """vals[i] for the largest times[i] <= t, else np.nan. times sorted asc."""
    idx = np.searchsorted(times, t, side="right") - 1
    if idx < 0:
        return np.nan
    return vals[idx]

def main():
    q = pd.read_parquet(DATA / "resolved_markets.parquet")
    mo = pd.read_parquet(DATA / "market_outcomes.parquet")
    q = q.sort_values(["market_id", "as_of"]).reset_index(drop=True)

    # Precompute, per market, sorted as_of(int64 ns) + RAW price arrays for fast lookup.
    # IMPORTANT: decision input is the RAW fillable `price`, NOT the winner-inverted
    # `p_win` (which leaks the outcome). The label is `contract_label` (separate col).
    series = {}
    for mid, sub in q.groupby("market_id", sort=False):
        t = sub["as_of"].values.astype("datetime64[ns]").astype("int64")
        series[mid] = (t, sub["price"].values.astype(float))

    meta = mo.set_index("market_id")
    NS_DAY = 86400 * 10**9

    rows = []
    for mid, m in meta.iterrows():
        edate = np.datetime64(m["election_date"], "ns").astype("int64")
        times, pwin = series[mid]
        for H in HORIZONS:
            t = edate - H * NS_DAY
            dp = last_at_or_before(times, pwin, t)
            if np.isnan(dp):
                continue  # no pre-decision price at this horizon -> unplaceable, skip
            # staleness
            idx = np.searchsorted(times, t, side="right") - 1
            hours_since = (t - times[idx]) / (3600 * 10**9)
            # drifts
            p7 = last_at_or_before(times, pwin, t - 7 * NS_DAY)
            p30 = last_at_or_before(times, pwin, t - 30 * NS_DAY)
            drift_7d = dp - p7 if not np.isnan(p7) else np.nan
            drift_30d = dp - p30 if not np.isnan(p30) else np.nan
            # window stats in (t-30d, t]
            lo = t - 30 * NS_DAY
            win_mask = (times > lo) & (times <= t)
            win_vals = pwin[win_mask]
            vol_30d = float(np.std(win_vals)) if win_vals.size >= 2 else np.nan
            n_q30 = int(win_vals.size)
            rows.append(dict(
                market_id=mid, cycle=int(m["cycle"]), race_id=int(m["race_id"]),
                venue=m["venue"], race_type=m["race_type"], state=m["state"],
                is_play_money=bool(m["is_play_money"]), horizon_days=H,
                decision_time=np.datetime64(int(t), "ns"),
                election_date=m["election_date"],
                days_to_resolution=float(H),
                decision_price=float(dp),
                drift_7d=drift_7d, drift_30d=drift_30d,
                vol_30d=vol_30d, n_quotes_30d=n_q30,
                hours_since_quote=float(hours_since),
                # LABELS (separate columns, never used as inputs):
                contract_label=int(m["contract_label"]),  # honest, fillable-bet outcome
                outcome=int(m["outcome"]),                 # winner-inverted (degenerate=1; doc only)
            ))
    feat = pd.DataFrame(rows)

    # ---- cross-venue consensus/dispersion (per race, real money venues, at each horizon) ----
    feat["consensus_price"] = np.nan
    feat["dispersion"] = np.nan
    feat["n_venues"] = 1
    feat["edge_vs_consensus"] = np.nan
    real = feat[~feat["is_play_money"]]
    for (cyc, rid, H), grp in real.groupby(["cycle", "race_id", "horizon_days"]):
        prices = grp["decision_price"].values
        cons = float(np.mean(prices))
        disp = float(prices.max() - prices.min())
        nv = len(grp)
        for i in grp.index:
            feat.at[i, "consensus_price"] = cons
            feat.at[i, "dispersion"] = disp
            feat.at[i, "n_venues"] = nv
            feat.at[i, "edge_vs_consensus"] = float(feat.at[i, "decision_price"] - cons)

    # leakage re-assert: decision_time strictly < election_date
    assert (feat["decision_time"].values.astype("datetime64[ns]")
            < feat["election_date"].values.astype("datetime64[ns]")).all(), "LEAKAGE in features"

    feat = feat.sort_values(["market_id", "horizon_days"]).reset_index(drop=True)
    feat.to_parquet(DATA / "features.parquet", index=False)

    print(f"[features] rows: {len(feat):,}  (markets x horizons present)")
    print("[features] cols:", list(feat.columns))
    print("\nfeature-row coverage per horizon (REAL money markets):")
    r = feat[~feat["is_play_money"]]
    print(r.groupby("horizon_days")["market_id"].nunique().to_string())
    print("\nREAL markets with ALL 3 horizons present:")
    cnt = r.groupby("market_id")["horizon_days"].nunique()
    print(f"  {(cnt == 3).sum()} of {r['market_id'].nunique()} real markets have T-30,T-7,T-1 all present")
    print("\nPER CYCLE x VENUE: real markets with a T-1 decision price (the bet gate):")
    t1 = r[r["horizon_days"] == 1]
    print(t1.groupby(["cycle", "venue"])["market_id"].nunique().to_string())
    print("\nFINAL provable bettable n (one bet per real market with a T-1 price):",
          t1["market_id"].nunique())
    return feat

if __name__ == "__main__":
    main()
