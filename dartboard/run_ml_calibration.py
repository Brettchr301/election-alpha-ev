"""
run_ml_calibration.py -- enumerate + run EVERY runnable ML-calibration variant
(registry class 'ML'), score each IDENTICALLY to the dartboard harness, write all
per-variant rows to data/screen_results/ML-calibration.json.

NO BH here (applied globally in the next phase). Each row carries net EV/trade,
cluster-robust CI + t-p, n_clusters, placebo_null_mean + leak flag, used_intraday.

Variant <-> registry mapping (class ML, on-hand data):
  calibration-map  : #5 isotonic, #6 platt, #7 platt-by-office, #244/#245/#246/#265
                     (FLB recalibration maps), #540 isotonic-residual, #32-style
  conformal        : #8 conformal, #9 mondrian-per-horizon, #33 CQR, #542
  GBM residual     : #1 GBM(template-fund), #2 logistic-base, #3 price-augmented,
                     #4 per-horizon, #541, #34 two-stage (run on the REAL
                     has_fundamentals subset; drift-only fallback also run)
  change-point     : #11 reaction, #12 mean-reversion, #13 CUSUM-ish
  HMM regime       : #14 regime, #15 vol-targeted
  GP/path anomaly  : #29
  drift-classifier : #25, #26 spread-gated
Variants needing data we do NOT have (paid intraday tick, Dune, external feeds,
google_trends, learned-metric analog over full fundamentals) are reported in the
coverage note as DEFERRED, never fabricated.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import ml_calibration as M

OUT = M.OUT_DIR / "ML-calibration.json"


def _jsafe(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(str(type(o)))


def build_variants(panel, feat):
    """Return list of (name, registry_ids, source_df, trades_fn, n_perm, label_dep).

    label_dep=True  : variant FITS a model on prior-cycle labels (calibration map /
                      GBM / conformal / drift) -> placebo must re-run under permuted
                      labels.
    label_dep=False : trade selection+side depend only on the price PATH (change-
                      point / regime / anomaly) -> placebo relabels the FIXED trades
                      frame (fast, == tape-relabel leak check)."""
    V = []

    # ---- Calibration-map family (label-dependent fit) ----
    for h in (7, 30):
        V.append((f"cal_isotonic_h{h}_e0.05", [5, 540, 244],
                  panel, M.make_calibration_map("isotonic", h, 0.05), 200, True))
        V.append((f"cal_isotonic_h{h}_e0.08", [5, 540, 244],
                  panel, M.make_calibration_map("isotonic", h, 0.08), 200, True))
        V.append((f"cal_platt_h{h}_e0.05", [6, 245],
                  panel, M.make_calibration_map("platt", h, 0.05), 200, True))
        V.append((f"cal_platt_h{h}_e0.08", [6, 246],
                  panel, M.make_calibration_map("platt", h, 0.08), 200, True))
    V.append(("cal_platt_h7_e0.05_by_venue", [7],
              panel, M.make_calibration_map("platt", 7, 0.05, stratify="venue"), 200, True))
    V.append(("cal_isotonic_h7_e0.12_briergate", [265],
              panel, M.make_calibration_map("isotonic", 7, 0.12), 200, True))

    # ---- Conformal family (label-dependent fit) ----
    for h in (7, 30):
        for a in (0.10, 0.20):
            V.append((f"conformal_h{h}_a{a}", [8, 9, 33, 542],
                      panel, M.make_conformal(a, h), 150, True))

    # ---- Change-point family (price-path only -> label-INDEPENDENT) ----
    for j in (0.08, 0.12, 0.18):
        V.append((f"changepoint_fade_j{j}", [11, 12],
                  panel, M.make_changepoint(j, "fade"), 200, False))
        V.append((f"changepoint_follow_j{j}", [11, 13],
                  panel, M.make_changepoint(j, "follow"), 200, False))

    # ---- HMM / regime family (price-path only -> label-INDEPENDENT) ----
    for h in (7, 30):
        V.append((f"regime_hivolfade_w5_h{h}", [14, 15],
                  panel, M.make_regime(5, h, hi_vol_fade=True), 200, False))
        V.append((f"regime_hivolfollow_w5_h{h}", [14],
                  panel, M.make_regime(5, h, hi_vol_fade=False), 200, False))

    # ---- GP / path anomaly (price-path only -> label-INDEPENDENT) ----
    for z in (1.5, 2.0):
        V.append((f"anomaly_z{z}_w6_h7", [29],
                  panel, M.make_anomaly(z, 6, 7), 200, False))

    # ---- Drift-feature classifier (label-dependent fit) ----
    for h in (7, 30):
        for tau in (0.08, 0.12):
            V.append((f"drift_gbm_tau{tau}_h{h}", [25],
                      feat, M.make_drift_classifier(tau, h), 100, True))
    V.append(("drift_gbm_tau0.10_h7_spread0.3", [26],
              feat, M.make_drift_classifier(0.10, 7, spread_gate=0.3), 100, True))

    # ---- GBM price-vs-fundamentals residual (REAL has_fundamentals subset) ----
    for tau in (0.08, 0.12):
        V.append((f"gbm_fund_tau{tau}_h7", [1, 541, 34],
                  feat, M.make_gbm_residual(tau, True, 7), 60, True))
    V.append(("gbm_fund_tau0.10_h7_priceaug", [3],
              feat, M.make_gbm_residual(0.10, True, 7, add_price_feats=True), 60, True))
    V.append(("gbm_fund_tau0.10_h30", [4],
              feat, M.make_gbm_residual(0.10, True, 30), 60, True))
    V.append(("gbm_driftonly_tau0.10_h7", [2],
              feat, M.make_gbm_residual(0.10, False, 7), 60, True))

    return V


def _write(rows, partial=False):
    payload = {
        "family": "ML-calibration", "class_covered": "ML", "split": "discovery",
        "split_source": "dartboard/split_full.parquet",
        "cluster_key": "cluster_id (namespaced: exp::race_group_id, rmv2::race_key)",
        "scorer": "dartboard.score.score_trades (fees+slippage), dartboard.stats.cluster_robust_t_p",
        "placebo": ("outcome relabel within-cycle at market level; label-dependent "
                    "variants re-run, price-path variants relabel fixed trades; "
                    "same leak rules as stats.placebo_test"),
        "slippage": M.SLIPPAGE, "lag_min": M.LAG_MIN,
        "walk_forward": "fit on cycles < c, decide on cycle c (prior cycles only)",
        "n_variants": len(rows), "partial": bool(partial), "variants": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2, default=_jsafe))


def main():
    M.OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = M.load_panel()
    feat = M.load_features()
    print(f"panel: {len(panel)} rows, {panel['market_uid'].nunique()} markets, "
          f"{panel['cluster_id'].nunique()} clusters, cycles {sorted(panel['cycle'].unique())}")
    print(f"features: {len(feat)} rows, {int(feat['has_fundamentals'].sum())} with fundamentals")

    variants = build_variants(panel, feat)
    rows = []
    for name, reg_ids, src, fn, nperm, label_dep in variants:
        t0 = time.time()
        try:
            r = M.evaluate_variant(name, fn, src, n_perm=nperm,
                                   label_dependent=label_dep)
        except Exception as e:
            r = {"name": name, "error": repr(e), "n_trades": 0, "n_clusters": 0,
                 "net_ev": float("nan"), "verdict_local": "error"}
        r["registry_ids"] = reg_ids
        r["family"] = "ML-calibration"
        dt = time.time() - t0
        rows.append(r)
        def _f(x, fmt="+.4f"):
            try:
                return format(float(x), fmt)
            except Exception:
                return "nan"
        print(f"[{name}] n={r.get('n_trades')} clust={r.get('n_clusters')} "
              f"ev={_f(r.get('net_ev'))} t={_f(r.get('t_stat'), '+.2f')} "
              f"p={_f(r.get('p_cluster_robust'), '.3f')} "
              f"leak={r.get('placebo_leak')} ci_ex={r.get('ci_excludes_zero')} "
              f"verdict={r.get('verdict_local')} ({dt:.0f}s)", flush=True)
        # CHECKPOINT after every variant so an external kill never loses progress
        _write(rows, partial=True)

    _write(rows, partial=False)
    print("Wrote", OUT, flush=True)
    return rows


if __name__ == "__main__":
    main()
