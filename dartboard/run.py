"""
run.py -- Dartboard leaderboard CLI.

Given a list of strategy modules (each exposing a Strategy subclass), run each on
DISCOVERY, score uniformly (fees + slippage + lag + cluster-robust CI), run the
outcome-relabel placebo, apply Benjamini-Hochberg across the darts, and write a
ranked leaderboard to dartboard/leaderboard.json + leaderboard.md.

Usage:
  python -m dartboard.run                         # runs the built-in reference darts
  python -m dartboard.run STRAT [STRAT ...]        # dotted module paths or names
  python -m dartboard.run --split discovery --placebo 200 --boot 2000

A STRAT is either a module path ('dartboard.strategies.favorite_longshot_v0')
or a bare name ('favorite_longshot_v0' -> dartboard.strategies.<name>). The
module must define exactly one Strategy subclass.

The HOLDOUT is intentionally NOT run here. Confirm a dart on the leaderboard, then
run it ONCE on holdout via --split holdout (a deliberate, logged action).
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as dboard_data
from .base import Strategy
from .score import score_trades
from .stats import (placebo_test, bh_adjust, cluster_robust_t_p,
                    MIN_CLUSTERS_DEFAULT)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "dartboard" / "leaderboard.json"
OUT_MD = ROOT / "dartboard" / "leaderboard.md"

DEFAULT_DARTS = [
    "dartboard.strategies.naive_close_forecast",
    "dartboard.strategies.favorite_longshot_v0",
]


def _resolve_module(spec: str) -> str:
    if "." in spec:
        return spec
    return f"dartboard.strategies.{spec}"


def load_strategy(spec: str) -> Strategy:
    mod = importlib.import_module(_resolve_module(spec))
    cands = [obj for _, obj in inspect.getmembers(mod, inspect.isclass)
             if issubclass(obj, Strategy) and obj is not Strategy
             and obj.__module__ == mod.__name__]
    if len(cands) != 1:
        raise ValueError(f"module {spec!r} must define exactly one Strategy "
                         f"subclass; found {[c.__name__ for c in cands]}")
    return cands[0]()


def run_dart(strat: Strategy, data, split: str, slippage: float, lag_min: float,
             n_placebo: int) -> dict:
    trades = strat.trades(data, split=split)
    score = score_trades(trades, data=data, slippage=slippage, lag_min=lag_min)
    rec = {
        "name": strat.name,
        "description": strat.description,
        "split": split,
        **score.to_dict(),
    }
    # PRIMARY significance: cluster-robust t on net EV/trade (df = n_clusters-1).
    tt = cluster_robust_t_p(score.ev_per_trade_net, score.cluster_se,
                            score.n_clusters)
    rec["t_stat"] = tt["t"]
    rec["t_df"] = tt["df"]
    rec["p_cluster_robust"] = tt["p_two_sided"]
    # PLACEBO: leak detector ONLY (passes the true cluster_se as the leak scale).
    if n_placebo > 0 and score.n_trades > 0:
        pb = placebo_test(strat, data, split=split, n_perm=n_placebo,
                          slippage=slippage, lag_min=0.0,
                          cluster_se=score.cluster_se)
        rec.update(pb.to_dict())
    else:
        rec.update({"placebo_null_mean": None, "placebo_p_one_sided": None,
                    "placebo_collapsed": None, "placebo_leak_suspected": None,
                    "placebo_n_perm": 0})
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description="Dartboard leaderboard")
    ap.add_argument("darts", nargs="*", default=None,
                    help="strategy module paths or bare names")
    ap.add_argument("--split", default="discovery",
                    choices=["discovery", "holdout", "all"])
    ap.add_argument("--slippage", type=float, default=0.005)
    ap.add_argument("--lag-min", type=float, default=1.0)
    ap.add_argument("--placebo", type=int, default=200,
                    help="permutations for the outcome-relabel placebo (0=skip)")
    ap.add_argument("--fdr", type=float, default=0.10, help="BH target FDR")
    ap.add_argument("--min-clusters", type=int, default=MIN_CLUSTERS_DEFAULT,
                    help="min n_clusters for a dart to be eligible (power guard)")
    args = ap.parse_args(argv)

    darts = args.darts if args.darts else DEFAULT_DARTS
    print(f"Loading data + split ...")
    data = dboard_data.load()
    nd = int((data.panel["split"] == "discovery").sum())
    nh = int((data.panel["split"] == "holdout").sum())
    print(f"  panel rows={len(data.panel)}  discovery_rows={nd} holdout_rows={nh}")
    if args.split == "holdout":
        print("  *** RUNNING ON HOLDOUT -- this consumes the holdout. Logged. ***")

    records = []
    for spec in darts:
        strat = load_strategy(spec)
        print(f"\n[{strat.name}] running on {args.split} ...")
        rec = run_dart(strat, data, args.split, args.slippage, args.lag_min,
                       args.placebo)
        print("  " + _line(rec))
        records.append(rec)

    # ----- CREDIBILITY GATE (post-pilot redefinition) ----------------------
    # PRIMARY significance = Benjamini-Hochberg (FDR) across ALL darts on the
    # CLUSTER-ROBUST t-test two-sided p-values (NOT the placebo p). The placebo
    # is only a leak VETO. Min-power guard kills tiny-n false passes.
    min_clusters = args.min_clusters
    pvals = [r.get("p_cluster_robust") for r in records]
    bh = bh_adjust(pvals, alpha=args.fdr)
    for r, q, rej in zip(records, bh["qvalues"], bh["reject"]):
        r["bh_qvalue"] = q
        r["bh_significant"] = bool(rej)        # BH-significant on cluster-robust t

        lo = r.get("ev_ci95_lo")
        hi = r.get("ev_ci95_hi")
        ci_excludes_zero = bool(lo is not None and lo == lo and hi == hi
                                and (lo > 0 or hi < 0))
        r["ci_excludes_zero"] = ci_excludes_zero

        n_clusters = int(r.get("n_clusters") or 0)
        enough_power = n_clusters >= min_clusters
        r["enough_power"] = enough_power

        leak = bool(r.get("placebo_leak_suspected"))
        # credible == BH-significant AND not placebo_leak AND power AND CI!=0
        r["credible"] = bool(rej and (not leak) and enough_power
                             and ci_excludes_zero)
        # verdict string for the table
        if not enough_power:
            r["verdict"] = "insufficient-power"
        elif leak:
            r["verdict"] = "placebo-leak"
        elif r["credible"]:
            r["verdict"] = "credible"
        else:
            r["verdict"] = "not-credible"

    # rank by net EV/trade (desc), NaN last
    records.sort(key=lambda r: (-(r["ev_per_trade_net"]
                                  if r["ev_per_trade_net"] == r["ev_per_trade_net"]
                                  else -1e9)))

    payload = {
        "split": args.split,
        "slippage": args.slippage,
        "lag_min": args.lag_min,
        "n_placebo": args.placebo,
        "bh_fdr": args.fdr,
        "bh_threshold": bh["threshold"],
        "min_clusters": min_clusters,
        "gate": ("credible == BH-significant(cluster-robust t, FDR) AND NOT "
                 "placebo_leak AND n_clusters>=%d AND CI_excludes_0" % min_clusters),
        "split_clusters": data.panel.groupby("split")["race_cluster"].nunique().to_dict(),
        "darts": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=_jsafe))
    OUT_MD.write_text(_markdown(payload))
    print(f"\nWrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    return payload


def _jsafe(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(str(type(o)))


def _line(r: dict) -> str:
    def f(x, fmt="{:+.4f}"):
        return "nan" if x is None or (isinstance(x, float) and x != x) else fmt.format(x)
    return (f"n={r['n_trades']} clusters={r['n_clusters']} "
            f"ev_net={f(r['ev_per_trade_net'])} "
            f"CI95=[{f(r['ev_ci95_lo'])},{f(r['ev_ci95_hi'])}] "
            f"t={f(r.get('t_stat'), '{:+.2f}')} "
            f"p_cr={f(r.get('p_cluster_robust'), '{:.3f}')} "
            f"placebo_mean={f(r.get('placebo_null_mean'))} "
            f"leak={r.get('placebo_leak_suspected')} "
            f"verdict={r.get('verdict','?')}")


def _markdown(payload: dict) -> str:
    L = []
    L.append(f"# Dartboard leaderboard ({payload['split']})\n")
    L.append(f"slippage={payload['slippage']} lag_min={payload['lag_min']}min "
             f"placebo_perm={payload['n_placebo']} BH_FDR={payload['bh_fdr']} "
             f"min_clusters={payload.get('min_clusters')}\n")
    L.append(f"Gate: {payload.get('gate','')}\n")
    L.append(f"Split clusters: {payload['split_clusters']}\n")
    L.append("| rank | dart | n | clusters | net EV/trade | cluster-robust CI95 | "
             "CI!=0 | t | p_cr | BH q | BH sig | placebo mean | leak? | "
             "verdict | credible |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def f(x, fmt="{:+.4f}"):
        return "nan" if x is None or (isinstance(x, float) and x != x) else fmt.format(x)

    for i, r in enumerate(payload["darts"], 1):
        L.append(
            f"| {i} | {r['name']} | {r['n_trades']} | {r['n_clusters']} | "
            f"{f(r['ev_per_trade_net'])} | "
            f"[{f(r['ev_ci95_lo'])}, {f(r['ev_ci95_hi'])}] | "
            f"{'yes' if r.get('ci_excludes_zero') else 'no'} | "
            f"{f(r.get('t_stat'),'{:+.2f}')} | "
            f"{f(r.get('p_cluster_robust'),'{:.3f}')} | "
            f"{f(r.get('bh_qvalue'),'{:.3f}')} | "
            f"{'yes' if r.get('bh_significant') else 'no'} | "
            f"{f(r.get('placebo_null_mean'))} | "
            f"{'LEAK' if r.get('placebo_leak_suspected') else 'ok'} | "
            f"{r.get('verdict','?')} | "
            f"{'YES' if r.get('credible') else 'no'} |"
        )
    L.append("\n_**Credible** requires ALL of: (1) BH-significant on the "
             "CLUSTER-ROBUST t-test (t = EV/cluster_se, df = n_clusters-1, "
             "two-sided p, Benjamini-Hochberg across all darts at the run's FDR); "
             "(2) the placebo is NOT flagged as a leak (the dart's EV COLLAPSES "
             "under outcome relabeling); (3) n_clusters >= min_clusters (power "
             "guard); (4) the cluster-robust 95% CI excludes 0. The placebo is a "
             "LEAK VETO only -- it is NEVER positive evidence (the old "
             "P(null>=true) one-sided p rewarded CALIBRATION, not EDGE, and is "
             "reported for transparency only). 'leak?'=LEAK means the dart kept "
             ">=half its EV (or stayed within ~1 cluster_se of it) under random "
             "labels -> harness/decision leak. Sanity: naive_close_forecast and "
             "daily_meanrev_placebo MUST read NOT credible._\n")
    return "\n".join(L)


if __name__ == "__main__":
    main()
