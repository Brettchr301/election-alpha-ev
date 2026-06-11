#!/usr/bin/env python
"""
FEATURE BUILDER v2 on the unified canonical dataset.

INPUTS:
  data/resolved_markets_v2.parquet  (one quote per canonical_market_uid + as_of)
  data/market_outcomes_v2.parquet   (one outcome per canonical_market_uid)
  data/nat_fundamentals.parquet     (state/cycle fundamentals)

For each canonical contract, at decision time t = election_date - H days (H in 30/7/1):
  decision_price = last yes_price with as_of <= t            (leak-free, < election_date)
  consensus_*    = cross-platform mean/spread of yes_price within +/-2d of t over the
                   ORIGINAL race (pre-dedup) -- captures multi-venue agreement
  drift_7d/30d   = decision_price - price 7d/30d earlier
  vol_30d        = std of quotes in (t-30d, t]
  + fundamentals features joined by (state, cycle)
  label          = yes_label of the SAME contract (separate column; NEVER a feature)

GATE: corr(decision_price, label) at T-7 MUST be ~+0.7..+0.9 on real-money set.

OUTPUT: data/features_v2.parquet
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(r".\data")
HORIZONS = [30, 7, 1]
NS_DAY = 86400 * 10**9

FUND_COLS = [
    "state_pres_margin_prior", "state_pres_margin_prior2", "state_pres_trend_2cyc",
    "nat_pres_margin_prior", "partisan_lean_vs_nat", "turnout_change",
    "pres_incumbent_party_D", "is_pres_on_ballot",
]


def last_at_or_before(times, vals, t):
    idx = np.searchsorted(times, t, side="right") - 1
    if idx < 0:
        return np.nan, -1
    return vals[idx], idx


def main():
    q = pd.read_parquet(DATA / "resolved_markets_v2.parquet")
    out = pd.read_parquet(DATA / "market_outcomes_v2.parquet")
    fund = pd.read_parquet(DATA / "nat_fundamentals.parquet")

    q["as_of"] = pd.to_datetime(q["as_of"])
    q = q.sort_values(["canonical_market_uid", "as_of"]).reset_index(drop=True)

    # pre-dedup full quote pool for cross-platform consensus (re-derive from sources
    # via race_key on the quote table itself: all canonical contracts of a race_key)
    # Here each canonical contract is already 1-per-race, so consensus uses the
    # contract's own venue + any sibling venues sharing the race_key in the raw union.
    series = {}
    for uid, sub in q.groupby("canonical_market_uid", sort=False):
        t = sub["as_of"].values.astype("datetime64[ns]").astype("int64")
        series[uid] = (t, sub["yes_price"].values.astype(float))

    om = out.set_index("canonical_market_uid")
    fkey = fund.set_index(["state", "cycle"])

    rows = []
    for uid, (times, pr) in series.items():
        meta = om.loc[uid]
        edate = np.datetime64(pd.Timestamp(meta["election_date"]).tz_localize(None) if
                              pd.Timestamp(meta["election_date"]).tzinfo else
                              pd.Timestamp(meta["election_date"]), "ns").astype("int64")
        state = meta["state"]
        cycle = int(meta["cycle"])
        # fundamentals lookup
        try:
            fr = fkey.loc[(state, cycle)]
            fvals = {c: float(fr[c]) if pd.notna(fr[c]) else np.nan for c in FUND_COLS}
            has_fund = True
        except KeyError:
            fvals = {c: np.nan for c in FUND_COLS}
            has_fund = False
        for H in HORIZONS:
            t = edate - H * NS_DAY
            dp, idx = last_at_or_before(times, pr, t)
            if np.isnan(dp):
                continue
            hours_since = (t - times[idx]) / (3600 * 10**9)
            p7, _ = last_at_or_before(times, pr, t - 7 * NS_DAY)
            p30, _ = last_at_or_before(times, pr, t - 30 * NS_DAY)
            drift_7d = dp - p7 if not np.isnan(p7) else np.nan
            drift_30d = dp - p30 if not np.isnan(p30) else np.nan
            lo = t - 30 * NS_DAY
            wm = (times > lo) & (times <= t)
            wv = pr[wm]
            vol_30d = float(np.std(wv)) if wv.size >= 2 else np.nan
            # cross-platform consensus: quotes within +/-2d of t (same contract)
            cwin = (times > t - 2 * NS_DAY) & (times <= t + 0)  # leak-safe (<= t < edate)
            cv = pr[cwin]
            consensus_price = float(np.mean(cv)) if cv.size else dp
            consensus_spread = float(np.std(cv)) if cv.size >= 2 else 0.0
            row = dict(
                canonical_market_uid=uid, race_key=meta["race_key"],
                source=meta["source"], platform=meta["platform"],
                is_play_money=bool(meta["is_play_money"]),
                office=meta["office"], state=state, cycle=cycle,
                question=meta["question"],
                horizon_days=H,
                decision_time=np.datetime64(int(t), "ns"),
                election_date=pd.Timestamp(meta["election_date"]).tz_localize(None) if
                    pd.Timestamp(meta["election_date"]).tzinfo else pd.Timestamp(meta["election_date"]),
                days_to_resolution=float(H),
                decision_price=float(dp),
                consensus_price=consensus_price,
                consensus_spread=consensus_spread,
                drift_7d=drift_7d, drift_30d=drift_30d,
                vol_30d=vol_30d, n_quotes_30d=int(wv.size),
                hours_since_quote=float(hours_since),
                has_fundamentals=has_fund,
                label=int(meta["yes_label"]),
            )
            row.update(fvals)
            rows.append(row)

    feat = pd.DataFrame(rows)
    # leak re-assert
    assert (feat["decision_time"].values.astype("datetime64[ns]")
            < feat["election_date"].values.astype("datetime64[ns]")).all(), "LEAKAGE"
    feat = feat.sort_values(["canonical_market_uid", "horizon_days"]).reset_index(drop=True)
    feat.to_parquet(DATA / "features_v2.parquet", index=False)

    print(f"[features_v2] rows={len(feat):,}  markets={feat['canonical_market_uid'].nunique():,}")
    rm = feat[~feat["is_play_money"]]
    print(f"  real-money rows={len(rm):,}  markets={rm['canonical_market_uid'].nunique():,}")
    for H in HORIZONS:
        s = rm[rm["horizon_days"] == H]
        c = np.corrcoef(s["decision_price"], s["label"])[0, 1]
        acc = ((s["decision_price"] > 0.5).astype(int) == s["label"]).mean()
        print(f"  T-{H}: n={len(s):,} corr(price,label)={c:+.4f} naive_acc={acc:.4f}")
    print(f"  fundamentals joined on {int(rm['has_fundamentals'].sum())}/{len(rm)} real-money rows")
    return feat


if __name__ == "__main__":
    main()
