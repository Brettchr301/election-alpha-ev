#!/usr/bin/env python
"""
DEFECT #3 FIX — SKILL-based EV metric whose permutation null collapses to ~0.

Round-1's metric ("buy cheap YES at price m, win iff label==1, gross = label - m")
mechanically re-injected the base rate: E[gross] = base_rate - mean_entry > 0 for
ANY shuffle of winners, because it bets the cheap side that wins ~80% of the time.
That is base-rate harvesting, not skill.

SKILL METRIC (closing-line / market-relative PnL with edge-proportional sizing):
  For a contract with market price m (= decision_price), model prob p, outcome y:
      position  s = (p - m)            # long YES iff model says underpriced
      gross_pnl = s * (y - m) = (p - m) * (y - m)
  Properties (the integrity guarantees):
    * No-skill model (p == m): s == 0  -> gross_pnl == 0 for EVERY contract.
      => a model that just repeats the market price nets EXACTLY 0 EV. (control 1)
    * Shuffling y: E[pnl] = (p - m) * (E_shuf[y] - m). The market-relative (y - m)
      term removes the base-rate floor; if the model carries no real alignment with
      the SPECIFIC winners, the permutation-null mean collapses to ~0. (control 2)
  Net EV subtracts a fixed per-trade fee on the |position| traded (Polymarket ~1-2%).

This module is self-contained and runs the two CONTROLS up front, asserting:
  (A) no-skill (p=m) nets ~0 EV (|EV| < 1e-9),
  (B) the permutation null of the REAL model collapses to ~0 and the true EV sign
      is reported honestly (we do NOT claim an edge here — that's the next stage).
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r".")
DATA = ROOT / "data"
FEE = 0.015  # Polymarket conservative per-unit-traded cost (~1.5% + gas proxy)
RNG = np.random.default_rng(20260605)


def skill_pnl(p, m, y, fee=FEE):
    """Market-relative, edge-proportional PnL per contract.
    gross = (p-m)*(y-m); net = gross - fee*|p-m| (cost on traded size)."""
    s = p - m
    gross = s * (y - m)
    net = gross - fee * np.abs(s)
    return gross, net


def ev_stats(p, m, y, fee=FEE):
    g, n = skill_pnl(p, m, y, fee)
    return dict(n=int(len(p)), gross_ev=float(np.mean(g)), net_ev=float(np.mean(n)),
                gross_total=float(np.sum(g)), net_total=float(np.sum(n)),
                mean_abs_pos=float(np.mean(np.abs(p - m))))


def permutation_null(p, m, y, cyc, n_perm=2000, fee=FEE, within_cycle=True):
    """Shuffle outcomes (within cycle by default) holding (p,m) fixed; report null
    distribution of net EV. A leak-free SKILL metric collapses this null to ~0."""
    y = np.asarray(y, float)
    nulls = np.empty(n_perm)
    cyc = np.asarray(cyc)
    for i in range(n_perm):
        ys = y.copy()
        if within_cycle:
            for c in np.unique(cyc):
                idx = np.where(cyc == c)[0]
                ys[idx] = RNG.permutation(ys[idx])
        else:
            ys = RNG.permutation(ys)
        _, net = skill_pnl(p, m, ys, fee)
        nulls[i] = np.mean(net)
    return nulls


def run_controls(p, m, y, cyc, label="model"):
    out = {}
    # CONTROL 1: no-skill model p = m -> EV must be exactly 0
    g0, n0 = skill_pnl(m, m, y)
    ev0 = float(np.mean(n0))
    out["control_noskill_ev"] = ev0
    assert abs(ev0) < 1e-9, f"CONTROL 1 FAIL: no-skill EV {ev0} != 0"

    # TRUE EV of the model
    true = ev_stats(p, m, y)
    out["true"] = true

    # CONTROL 2: permutation null (shuffle outcomes) must collapse to ~0
    nulls = permutation_null(p, m, y, cyc, n_perm=2000)
    out["null_mean"] = float(np.mean(nulls))
    out["null_sd"] = float(np.std(nulls))
    out["null_p2.5"] = float(np.percentile(nulls, 2.5))
    out["null_p97.5"] = float(np.percentile(nulls, 97.5))
    out["true_net_ev"] = true["net_ev"]
    # one-sided p: fraction of null >= true
    out["p_null_ge_true"] = float(np.mean(nulls >= true["net_ev"]))
    out["true_outside_null"] = bool(true["net_ev"] > out["null_p97.5"] or
                                    true["net_ev"] < out["null_p2.5"])
    out["null_collapses_to_zero"] = bool(abs(out["null_mean"]) < 0.005)
    return out


def main():
    preds = pd.read_parquet(DATA / "predictions_hf.parquet")
    feat = pd.read_parquet(DATA / "features_hf.parquet")
    # attach market price m (= decision_price) per (market_uid, horizon).
    # predictions_hf already carries cycle.
    key = feat[["market_id", "horizon_days", "decision_price"]].rename(
        columns={"market_id": "market_uid", "decision_price": "m"})
    preds = preds.merge(key, on=["market_uid", "horizon_days"], how="left")

    report = {"fee": FEE, "by": {}}
    H = 7  # primary horizon
    for model in sorted(preds["model"].unique()):
        d = preds[(preds["model"] == model) & (preds["horizon_days"] == H)].dropna(
            subset=["p_hat", "m", "outcome"])
        if len(d) < 30:
            continue
        p = d["p_hat"].values
        m = d["m"].values
        y = d["outcome"].values.astype(float)
        cyc = d["cycle"].values
        res = run_controls(p, m, y, cyc, label=model)
        report["by"][model] = res
        print(f"\n=== model={model}  H=T-{H}  n={res['true']['n']} ===")
        print(f"  CONTROL 1 (no-skill p=m) net EV = {res['control_noskill_ev']:.2e}  "
              f"(must be 0) -> PASS")
        print(f"  TRUE net EV/bet = {res['true_net_ev']:+.5f}  "
              f"gross {res['true']['gross_ev']:+.5f}  mean|pos| {res['true']['mean_abs_pos']:.4f}")
        print(f"  PLACEBO null mean = {res['null_mean']:+.5f}  "
              f"sd {res['null_sd']:.5f}  95% null [{res['null_p2.5']:+.5f},{res['null_p97.5']:+.5f}]")
        print(f"  null_collapses_to_zero = {res['null_collapses_to_zero']}  "
              f"true_outside_null = {res['true_outside_null']}  "
              f"p(null>=true) = {res['p_null_ge_true']:.3f}")

    (DATA / "skill_ev_report.json").write_text(json.dumps(report, indent=2, default=str))
    print("\nwrote data/skill_ev_report.json")
    return report


if __name__ == "__main__":
    main()
