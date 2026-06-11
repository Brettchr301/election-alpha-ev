#!/usr/bin/env python
"""
FEATURE BUILDER (round-2) on clean per-token HF contracts.

For each canonical market (token1 contract), at decision time t = end_date - H days:
  decision_price = last token1 traded price with as_of <= t   (leak-free, < end_date)
  label          = token1's own YES resolution (1 if token1 settled YES else 0)
Price and label face the SAME token -> corr(decision_price, label) must be ~+0.7..+0.9.

CONTRACT-MATCH ASSERTION is enforced in verify_contract_match.py (run after this).
DEDUP: market id is globally unique; one row per (market_id, horizon).

Outputs: data/features_hf.parquet
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(r".\data")
HORIZONS = [30, 7, 1]
NS_DAY = 86400 * 10**9


def last_at_or_before(times, vals, t):
    idx = np.searchsorted(times, t, side="right") - 1
    if idx < 0:
        return np.nan, -1
    return vals[idx], idx


def main():
    me = pd.read_parquet(DATA / "hf_markets.parquet")
    px = pd.read_parquet(DATA / "hf_token_prices.parquet")
    px = px.sort_values(["token1", "as_of"]).reset_index(drop=True)

    series = {}
    for tok, sub in px.groupby("token1", sort=False):
        t = sub["as_of"].values.astype("datetime64[ns]").astype("int64")
        series[tok] = (t, sub["price"].values.astype(float))

    rows = []
    for _, m in me.iterrows():
        tok = str(m["token1"])
        if tok not in series:
            continue
        times, pr = series[tok]
        edate = np.datetime64(pd.Timestamp(m["end_date"]).tz_localize(None), "ns").astype("int64")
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
            rows.append(dict(
                market_id=str(m["id"]), cycle=int(m["cycle"]),
                condition_id=m["condition_id"], token1=tok,
                question=m["question"], event_title=m.get("event_title"),
                horizon_days=H,
                decision_time=np.datetime64(int(t), "ns"),
                end_date=pd.Timestamp(m["end_date"]).tz_localize(None),
                days_to_resolution=float(H),
                decision_price=float(dp),
                drift_7d=drift_7d, drift_30d=drift_30d,
                vol_30d=vol_30d, n_quotes_30d=int(wv.size),
                hours_since_quote=float(hours_since),
                volume=float(m["volume"]) if pd.notna(m["volume"]) else np.nan,
                label=int(m["label"]),
            ))
    feat = pd.DataFrame(rows)

    # leak re-assert: decision_time strictly < end_date
    assert (feat["decision_time"].values.astype("datetime64[ns]")
            < feat["end_date"].values.astype("datetime64[ns]")).all(), "LEAKAGE"

    feat = feat.sort_values(["market_id", "horizon_days"]).reset_index(drop=True)
    feat.to_parquet(DATA / "features_hf.parquet", index=False)
    print(f"[features_hf] rows {len(feat)}  markets {feat['market_id'].nunique()}")
    for H in HORIZONS:
        s = feat[feat["horizon_days"] == H]
        c = np.corrcoef(s["decision_price"], s["label"])[0, 1]
        acc = ((s["decision_price"] > 0.5).astype(int) == s["label"]).mean()
        print(f"  T-{H}: n={len(s)} corr(price,label)={c:+.4f} naive_acc={acc:.4f}")
    return feat


if __name__ == "__main__":
    main()
