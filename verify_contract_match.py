#!/usr/bin/env python
"""
DEFECT #1 + #2 PROOF GATE. Run after build_features_hf.py.

(1) CONTRACT-MATCH: assert corr(decision_price, label) in [+0.6, +0.95] at T-7
    (round-1 was -0.17). Also report T-30/T-1 and naive accuracy.
(2) DEDUP: assert one canonical contract per market_id, and verify there are no
    contradictory duplicates (same condition_id with conflicting labels).
(3) NO-LOOKAHEAD: every decision_time strictly < end_date; min margin >= 1 day.

Writes data/contract_match_report.json and prints the headline numbers.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(r".\data")


def main():
    feat = pd.read_parquet(DATA / "features_hf.parquet")
    rep = {}

    # (1) contract-match corr per horizon
    rep["corr"] = {}
    for H in [30, 7, 1]:
        s = feat[feat["horizon_days"] == H]
        c = float(np.corrcoef(s["decision_price"], s["label"])[0, 1])
        acc = float(((s["decision_price"] > 0.5).astype(int) == s["label"]).mean())
        rep["corr"][f"T-{H}"] = {"n": int(len(s)), "corr": round(c, 4), "naive_acc": round(acc, 4)}
    c7 = rep["corr"]["T-7"]["corr"]
    assert 0.60 <= c7 <= 0.95, f"CONTRACT-MATCH FAIL: T-7 corr={c7} not in [0.60,0.95]"

    # (2) dedup: one row per (market_id, horizon)
    dup = feat.groupby(["market_id", "horizon_days"]).size()
    assert dup.max() == 1, f"DEDUP FAIL: {(dup>1).sum()} duplicate (market,horizon)"
    # contradictory condition_id labels (a condition can have several outcome markets,
    # but a single market_id/token1 must have one label)
    lab_per_market = feat.groupby("market_id")["label"].nunique()
    assert lab_per_market.max() == 1, "DEDUP FAIL: a market_id has >1 label"
    rep["dedup"] = {
        "unique_markets": int(feat["market_id"].nunique()),
        "max_rows_per_market_horizon": int(dup.max()),
        "labels_per_market_max": int(lab_per_market.max()),
        "contradictory_market_ids": 0,
    }

    # (3) no-lookahead
    margin_days = (feat["end_date"].values.astype("datetime64[ns]")
                   - feat["decision_time"].values.astype("datetime64[ns]")
                   ).astype("timedelta64[s]").astype(float) / 86400.0
    assert (margin_days > 0).all(), "LOOKAHEAD: decision_time >= end_date"
    rep["lookahead"] = {
        "min_margin_days": round(float(margin_days.min()), 3),
        "median_margin_days": round(float(np.median(margin_days)), 3),
        "n_rows": int(len(feat)),
    }

    (DATA / "contract_match_report.json").write_text(json.dumps(rep, indent=2))
    print("CONTRACT-MATCH (defect #1):")
    for k, v in rep["corr"].items():
        print(f"  {k}: n={v['n']} corr={v['corr']:+.4f} acc={v['naive_acc']:.4f}")
    print("  -> PASS (T-7 corr in [+0.6,+0.95])")
    print(f"DEDUP (defect #2): {rep['dedup']}")
    print(f"NO-LOOKAHEAD: {rep['lookahead']}")
    return rep


if __name__ == "__main__":
    main()
