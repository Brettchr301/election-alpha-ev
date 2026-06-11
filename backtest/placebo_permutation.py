"""
PLACEBO / PERMUTATION TEST for the election-alpha-ev backtester.

GOAL: shuffle the outcome labels (contract_label) many times, re-run the EXACT
backtester pipeline, and confirm the measured PRIMARY net EV/bet collapses to
~0 with the TRUE result lying outside the permutation null distribution.

If the placebo EV does NOT collapse to ~0 -> the harness LEAKS the outcome into
the bet decision (side/stake/price/feature) and we report WHERE.

Design notes (why this is a valid placebo):
  - We import the real backtester's own functions (predict_model, simulate,
    summarize) so the permutation runs the IDENTICAL code path. The ONLY thing
    we change between runs is the contract_label vector.
  - Permutation is done WITHIN each (cycle, horizon) stratum. This preserves the
    per-cycle label balance and the walk-forward block structure (a permuted run
    still has the same number of YES/NO per cycle), so the null isolates the
    association between (features/price) and the outcome, not the marginal rate.
  - We re-derive 'outcome' string from the permuted contract_label so nothing
    downstream silently reads the original label.
  - Statistic = PRIMARY cell net EV/bet (logit_walkforward, T-7, thr=0.05,
    flat_unit). We also track the logit model's net EV across ALL horizons and
    the consensus_tilt model as secondary placebo channels.

A correctly-specified (leak-free) harness => permutation null mean ~ 0 and the
true EV is a tail draw ONLY to the extent there is real signal. Because the
recon already established decision_price's sign is corrupted, we EXPECT the
logit's apparent EV to NOT be reproduced by shuffled labels IF the model is
genuinely using the (corrupted-but-consistent) price->label relationship — i.e.
the placebo here tells us whether the +0.35 is "association with THESE labels"
(collapses under shuffle = harness honest about what it measured) vs a pure
mechanical artifact independent of labels (does NOT collapse = leak).
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backtest"))

# Import the REAL backtester module so we reuse its exact functions/config.
import importlib.util
spec = importlib.util.spec_from_file_location("run_backtest", ROOT / "backtest" / "run_backtest.py")
# We do NOT exec run_backtest (it runs the whole grid + writes files on import).
# Instead replicate its setup by reading the source's functions via a guarded import.
# Simplest robust approach: copy the needed pure functions by re-importing with a
# guard. run_backtest has top-level side effects, so we instead re-implement the
# thin orchestration here but CALL INTO the same logic by execing the module in a
# namespace and grabbing the functions BEFORE the grid runs is not possible
# (grid is top-level). So we exec it fully ONCE to get a baseline + functions.

import io, contextlib
mod = importlib.util.module_from_spec(spec)
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    spec.loader.exec_module(mod)   # runs the real backtest once (writes results.json etc.)

CFG = mod.CFG
LABEL = mod.LABEL
PRICE = mod.PRICE
HORIZONS = mod.HORIZONS
PRIMARY_H = mod.PRIMARY_H
PRIMARY_THR = mod.PRIMARY_THR
MODELS = mod.MODELS
kf, mf = mod.kf, mod.mf
predict_model = mod.predict_model
simulate = mod.simulate
summarize = mod.summarize

FEAT0 = mod.feat.copy()   # real-money-only feature table the backtester actually used

PRIMARY_KEY = f"H{PRIMARY_H}|logit_walkforward|thr{PRIMARY_THR}|flat_unit"


def run_once(feat):
    """Run the PRIMARY cell + a few secondary cells on a given feature table.
    Returns dict of net EV/bet per cell. Uses the real predict_model/simulate."""
    out = {}
    cells = [
        ("logit_walkforward", PRIMARY_H, PRIMARY_THR, "flat_unit"),
        ("logit_walkforward", PRIMARY_H, PRIMARY_THR, "fractional_kelly_capped"),
        ("logit_walkforward", 30, PRIMARY_THR, "flat_unit"),
        ("logit_walkforward", 1, PRIMARY_THR, "flat_unit"),
        ("consensus_tilt", PRIMARY_H, PRIMARY_THR, "flat_unit"),
        ("market_null", PRIMARY_H, PRIMARY_THR, "flat_unit"),
    ]
    # group horizons we need
    preds = {}
    for model in set(c[0] for c in cells):
        for H in set(c[1] for c in cells):
            preds[(model, H)] = predict_model(model, feat, H)
    for (model, H, thr, stake) in cells:
        h = preds[(model, H)]
        led = simulate(h, thr, stake, kelly_fraction=kf, max_frac=mf)
        s = summarize(led)
        out[f"H{H}|{model}|thr{thr}|{stake}"] = dict(
            n=s["n_bets"], ev_net=s["ev_per_bet_net"], ev_gross=s["ev_per_bet_gross"],
            pnl_net=s["total_pnl_net"])
    return out


def permute_labels(feat, rng):
    """Shuffle contract_label WITHIN each (cycle, horizon) stratum.
    Also re-derive a permuted 'outcome' string so nothing reads the stale label.
    Returns a NEW feature frame; original untouched."""
    f = feat.copy()
    lab = f[LABEL].to_numpy().copy()
    for (cyc, H), idx in f.groupby(["cycle", "horizon_days"]).groups.items():
        ii = np.array(list(idx))
        perm = rng.permutation(lab[f.index.get_indexer(ii)])
        lab[f.index.get_indexer(ii)] = perm
    f[LABEL] = lab
    f["outcome"] = np.where(f[LABEL] == 1, "YES", "NO")
    return f


def main(nperm=2000, seed=20260605):
    rng = np.random.default_rng(seed)

    # TRUE statistics (no shuffle)
    true_stats = run_once(FEAT0)
    print("TRUE (real labels):")
    for k, v in true_stats.items():
        print(f"  {k}: n={v['n']} ev_net={v['ev_net']:+.4f} ev_gross={v['ev_gross']:+.4f}")

    # Permutation null
    keys = list(true_stats.keys())
    null = {k: {"ev_net": [], "ev_gross": [], "n": []} for k in keys}
    for i in range(nperm):
        fp = permute_labels(FEAT0, rng)
        st = run_once(fp)
        for k in keys:
            null[k]["ev_net"].append(st[k]["ev_net"])
            null[k]["ev_gross"].append(st[k]["ev_gross"])
            null[k]["n"].append(st[k]["n"])
        if (i + 1) % 250 == 0:
            print(f"  ...{i+1}/{nperm} permutations done")

    report = {"nperm": nperm, "seed": seed, "primary_cell": PRIMARY_KEY, "cells": {}}
    for k in keys:
        arr = np.array(null[k]["ev_net"], dtype=float)
        garr = np.array(null[k]["ev_gross"], dtype=float)
        narr = np.array(null[k]["n"], dtype=float)
        t = true_stats[k]["ev_net"]
        tg = true_stats[k]["ev_gross"]
        # two-sided permutation p: fraction of |null| >= |true| (net EV)
        valid = ~np.isnan(arr)
        a = arr[valid]
        null_mean = float(np.nanmean(arr))
        null_std = float(np.nanstd(arr))
        # p-value: P(null EV >= true EV) one-sided (we care about positive edge)
        p_ge = float(np.mean(a >= t)) if len(a) else float("nan")
        p_two = float(np.mean(np.abs(a) >= abs(t))) if len(a) else float("nan")
        pcts = {q: float(np.nanpercentile(arr, q)) for q in (2.5, 50, 97.5)}
        collapsed = abs(null_mean) < 0.02   # null mean within +/-0.02 of zero
        outside = t > pcts[97.5] or t < pcts[2.5]
        report["cells"][k] = dict(
            true_ev_net=t, true_ev_gross=tg, true_n=true_stats[k]["n"],
            null_mean_ev_net=null_mean, null_std_ev_net=null_std,
            null_ci95=[pcts[2.5], pcts[97.5]], null_median=pcts[50],
            null_mean_n=float(np.nanmean(narr)),
            p_value_one_sided_ge=p_ge, p_value_two_sided=p_two,
            null_collapsed_to_zero=bool(collapsed),
            true_outside_null=bool(outside),
        )

    out = ROOT / "backtest" / "placebo_results.json"
    out.write_text(json.dumps(report, indent=2))
    print("\nWrote", out)

    # Console summary for the primary cell
    pc = report["cells"][PRIMARY_KEY]
    print("\n=== PRIMARY CELL PLACEBO ===")
    print(f"  TRUE net EV/bet = {pc['true_ev_net']:+.4f}")
    print(f"  NULL mean net EV/bet = {pc['null_mean_ev_net']:+.4f} (std {pc['null_std_ev_net']:.4f})")
    print(f"  NULL 95% range = [{pc['null_ci95'][0]:+.4f}, {pc['null_ci95'][1]:+.4f}]")
    print(f"  collapsed_to_~0 = {pc['null_collapsed_to_zero']}  true_outside_null = {pc['true_outside_null']}")
    print(f"  one-sided p(null>=true) = {pc['p_value_one_sided_ge']:.4f}")
    return report


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    main(nperm=n)
