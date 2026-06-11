"""
aggregate_screen.py -- Aggregate the broad screen.

Reads ALL data/screen_results/*.json (13 family files, 801 variant rows; 746 with a
numeric net_ev that we can run the gate on). Normalizes the per-family schemas to a
canonical row, applies Benjamini-Hochberg (FDR=0.10) GLOBALLY on the cluster-robust
two-sided p-values via dartboard.stats.bh_adjust, then applies the credibility gate:

  credible = BH-significant AND NOT placebo_leak AND n_clusters>=20
             AND ci_excludes_zero AND net_ev>0

Distinct verdicts:
  credible            : passes full gate (positive edge, holdout-bound)
  leak                : placebo_leak (outcome-reader) -- regardless of significance
  no-edge             : honest negative-EV loser (net_ev<=0, not a leak)
  insufficient-power  : n_clusters < 20
  not-significant     : runnable, positive EV, enough clusters, no leak, but BH fails

Writes dartboard/SCREEN_LEADERBOARD.json + .md ranked by net EV.
"""
from __future__ import annotations

import glob
import json
import math
import os

try:
    from .stats import bh_adjust  # python -m dartboard.aggregate_screen
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from dartboard.stats import bh_adjust

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESDIR = os.path.join(ROOT, "data", "screen_results")
MIN_CLUSTERS = 20

LIST_KEY = {
    "ML-calibration.json": "variants",
    "behavioral-other.json": "results",
    "calendar-seasonality.json": "results",
    "carry-termstructure.json": "variants",
    "carry-vol-portfolio.json": "results",
    "cross-domain-transfer.json": "rows",
    "event-driven.json": "variants",
    "factor-model.json": "results",
    "favorite-longshot.json": "variants",
    "market-making.json": "results",
    "mean-reversion-momentum.json": "results",
    "microstructure-ofi.json": "variants",
    "stat-arb.json": "results",
}

# Map family-file -> registry/strategy class (for per-class summary)
CLASS = {
    "ML-calibration.json": "ML-calibration",
    "behavioral-other.json": "behavioral",
    "calendar-seasonality.json": "calendar",
    "carry-termstructure.json": "carry",
    "carry-vol-portfolio.json": "portfolio",
    "cross-domain-transfer.json": "cross-domain",
    "event-driven.json": "event-driven",
    "factor-model.json": "factor-model",
    "favorite-longshot.json": "favorite-longshot",
    "market-making.json": "market-making",
    "mean-reversion-momentum.json": "mean-reversion-momentum",
    "microstructure-ofi.json": "microstructure",
    "stat-arb.json": "stat-arb",
}


def _num(x):
    try:
        if x is None:
            return None
        f = float(x)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _get_p(it):
    for k in ("p_two_sided", "p_cluster_robust", "p"):
        if k in it:
            v = _num(it[k])
            if v is not None:
                return v
    return None


def _get_leak(it):
    for k in ("placebo_leak", "placebo_leak_suspected"):
        if k in it and it[k] is not None:
            return bool(it[k])
    return None  # unknown


def _get_ci(it):
    return _num(it.get("ci_lo")), _num(it.get("ci_hi"))


def _ci_excludes_zero(it, lo, hi):
    # prefer explicit flag; else derive from CI
    if it.get("ci_excludes_zero") is not None:
        return bool(it["ci_excludes_zero"])
    if lo is None or hi is None:
        return False
    return (lo > 0) or (hi < 0)


def _name(it):
    return it.get("name") or it.get("id") or it.get("reg_id") or str(it.get("registry_id", "?"))


def _reg_ids(it):
    for k in ("registry_ids", "reg_ids", "registry_id", "reg_id", "id"):
        if k in it and it[k] is not None:
            return it[k]
    return None


def load_rows():
    rows = []
    files = sorted(glob.glob(os.path.join(RESDIR, "*.json")))
    for f in files:
        b = os.path.basename(f)
        if b not in LIST_KEY:
            continue
        with open(f, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        variants = d.get(LIST_KEY[b], [])
        for it in variants:
            net = _num(it.get("net_ev"))
            runnable = net is not None
            if it.get("runnable") is False:
                runnable = False
            if it.get("empty") is True:
                runnable = False
            if it.get("status") in ("no-trades", "insufficient-data", "skipped",
                                     "deferred", "error", "not_run"):
                runnable = False
            if it.get("ran") is False:
                runnable = False
            lo, hi = _get_ci(it)
            rows.append({
                "family_file": b,
                "class": CLASS[b],
                "name": _name(it),
                "registry_ids": _reg_ids(it),
                "runnable": runnable,
                "net_ev": net,
                "gross_ev": _num(it.get("gross_ev") if it.get("gross_ev") is not None else it.get("ev_gross")),
                "n_trades": _num(it.get("n_trades")),
                "n_clusters": _num(it.get("n_clusters")),
                "win_rate": _num(it.get("win_rate")),
                "mean_fee": _num(it.get("mean_fee")),
                "ci_lo": lo,
                "ci_hi": hi,
                "cluster_se": _num(it.get("cluster_se")),
                "t": _num(it.get("t") if it.get("t") is not None else it.get("t_stat")),
                "df": _num(it.get("df") if it.get("df") is not None else it.get("t_df")),
                "p_two_sided": _get_p(it),
                "placebo_null_mean": _num(it.get("placebo_null_mean")),
                "placebo_leak": _get_leak(it),
                "ci_excludes_zero": _ci_excludes_zero(it, lo, hi),
                "used_intraday": it.get("used_intraday"),
            })
    return rows


def main():
    rows = load_rows()
    scored = [r for r in rows if r["runnable"]]
    # BH globally on the cluster-robust two-sided p-values of the SCORED set.
    pvals = [r["p_two_sided"] for r in scored]
    bh = bh_adjust(pvals, alpha=0.10)
    qvals = bh["qvalues"]
    reject = bh["reject"]
    for r, q, rej in zip(scored, qvals, reject):
        r["bh_q"] = float(q)
        r["bh_significant"] = bool(rej)

    # Verdict gate
    for r in scored:
        n_clust = r["n_clusters"] or 0
        leak = r["placebo_leak"]
        net = r["net_ev"]
        cz = r["ci_excludes_zero"]
        bhsig = r["bh_significant"]
        if leak is True:
            r["verdict"] = "leak"
        elif net is not None and net <= 0:
            r["verdict"] = "no-edge"
        elif n_clust < MIN_CLUSTERS:
            r["verdict"] = "insufficient-power"
        elif bhsig and cz and net is not None and net > 0:
            r["verdict"] = "credible"
        else:
            r["verdict"] = "not-significant"

    scored.sort(key=lambda r: (r["net_ev"] if r["net_ev"] is not None else -9e9),
                reverse=True)

    n_total_rows = len(rows)
    n_scored = len(scored)
    n_bh = sum(1 for r in scored if r["bh_significant"])
    n_credible = sum(1 for r in scored if r["verdict"] == "credible")

    # per-class summary
    classes = sorted(set(r["class"] for r in scored))
    per_class = {}
    for c in classes:
        sub = [r for r in scored if r["class"] == c]
        per_class[c] = {
            "n_darts": len(sub),
            "n_bh_significant": sum(1 for r in sub if r["bh_significant"]),
            "n_credible": sum(1 for r in sub if r["verdict"] == "credible"),
            "verdicts": {v: sum(1 for r in sub if r["verdict"] == v)
                         for v in ("credible", "leak", "no-edge",
                                   "insufficient-power", "not-significant")},
        }

    verdict_counts = {v: sum(1 for r in scored if r["verdict"] == v)
                      for v in ("credible", "leak", "no-edge",
                                "insufficient-power", "not-significant")}

    out = {
        "generated": "aggregate_screen.py",
        "fdr": 0.10,
        "min_clusters": MIN_CLUSTERS,
        "n_variant_rows_total": n_total_rows,
        "n_darts_screened": n_scored,
        "n_unrunnable": n_total_rows - n_scored,
        "bh_threshold_raw_p": bh["threshold"],
        "n_bh_significant": n_bh,
        "n_credible": n_credible,
        "verdict_counts": verdict_counts,
        "per_class": per_class,
        "survivors": [r for r in scored if r["verdict"] == "credible"],
        "leaderboard": scored,
    }

    jpath = os.path.join(HERE, "SCREEN_LEADERBOARD.json")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    # Markdown
    md = []
    md.append("# SCREEN LEADERBOARD -- broad-screen aggregation\n")
    md.append(f"- Variant rows in screen_results/*.json: **{n_total_rows}** "
              f"(13 family files)\n")
    md.append(f"- Darts SCREENED (numeric net_ev, runnable): **{n_scored}** "
              f"(unrunnable/no-trades/insufficient-data excluded: {n_total_rows - n_scored})\n")
    md.append(f"- BH-FDR = 0.10 applied GLOBALLY on cluster-robust two-sided p. "
              f"Raw-p reject threshold: {bh['threshold']}\n")
    md.append(f"- **BH-significant: {n_bh}** | **Credible-positive on discovery: "
              f"{n_credible}**\n")
    md.append("\nGate: credible = BH-significant AND NOT placebo_leak AND "
              "n_clusters>=20 AND ci_excludes_zero AND net_ev>0\n")
    md.append("\n## Verdict counts\n")
    for v, c in verdict_counts.items():
        md.append(f"- {v}: {c}\n")
    md.append("\n## Per class\n")
    md.append("| class | darts | BH-sig | credible | leak | no-edge | "
              "insuff-power | not-sig |\n")
    md.append("|---|---|---|---|---|---|---|---|\n")
    for c in classes:
        pc = per_class[c]
        vc = pc["verdicts"]
        md.append(f"| {c} | {pc['n_darts']} | {pc['n_bh_significant']} | "
                  f"{pc['n_credible']} | {vc['leak']} | {vc['no-edge']} | "
                  f"{vc['insufficient-power']} | {vc['not-significant']} |\n")

    md.append("\n## SURVIVORS (credible on discovery -> holdout confirmation)\n")
    surv = [r for r in scored if r["verdict"] == "credible"]
    if not surv:
        md.append("\n**NONE.** Zero darts are credible-positive on the discovery split.\n")
    else:
        md.append("| name | class | net_ev | ci_lo | ci_hi | n_clusters | bh_q |\n")
        md.append("|---|---|---|---|---|---|---|\n")
        for r in surv:
            md.append(f"| {r['name']} | {r['class']} | {r['net_ev']:.4f} | "
                      f"{r['ci_lo']:.4f} | {r['ci_hi']:.4f} | "
                      f"{int(r['n_clusters'])} | {r['bh_q']:.4f} |\n")

    md.append("\n## Top 40 by net EV (full leaderboard in .json)\n")
    md.append("| rank | name | class | net_ev | ci_lo | ci_hi | n_clu | "
              "p_2s | bh_q | leak | verdict |\n")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|\n")
    for i, r in enumerate(scored[:40], 1):
        def f(x, d=4):
            return f"{x:.{d}f}" if isinstance(x, float) else str(x)
        md.append(f"| {i} | {r['name'][:38]} | {r['class']} | "
                  f"{f(r['net_ev'])} | {f(r['ci_lo'])} | {f(r['ci_hi'])} | "
                  f"{int(r['n_clusters']) if r['n_clusters'] else '-'} | "
                  f"{f(r['p_two_sided'])} | {f(r['bh_q'])} | "
                  f"{r['placebo_leak']} | {r['verdict']} |\n")

    mpath = os.path.join(HERE, "SCREEN_LEADERBOARD.md")
    with open(mpath, "w", encoding="utf-8") as fh:
        fh.write("".join(md))

    print(f"rows_total={n_total_rows} scored={n_scored} bh_sig={n_bh} "
          f"credible={n_credible}")
    print("verdicts:", verdict_counts)
    print("wrote", jpath)
    print("wrote", mpath)
    return out


if __name__ == "__main__":
    main()
