"""
run_cross_domain.py -- enumerate every runnable cross-domain variant, execute via
cross_domain_transfer.run_variant, write per-variant rows to
data/screen_results/cross-domain-transfer.json.

A registry entry yields MULTIPLE concrete variants (one per param combination in
its sweep). Each gets its own row so the global BH phase sees every dart.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dartboard.strategies.cross_domain_transfer import (   # noqa: E402
    run_variant, POLITICS_CATS,
)

OUT_DIR = ROOT / "data" / "screen_results"
OUT = OUT_DIR / "cross-domain-transfer.json"

NON_POL = lambda df: ~df["category"].isin(POLITICS_CATS)   # noqa: E731
POL = lambda df: df["category"].isin(POLITICS_CATS)        # noqa: E731


def _allcat_pol_specs():
    """allcat-politics target, bias map fit on a non-politics source domain.
    Covers registry ids 68/115/116/117/118(price-only fallback)/126/127/128/
    129/130/133/137/262/426 -- the FLB calibration-transfer core."""
    specs = []
    # source-domain fit filters
    sources = {
        "sports": lambda df: df["category"] == "Sports",
        "crypto": lambda df: df["category"] == "Crypto",
        "econ": lambda df: df["category"].isin(["Economics", "Financials",
                                                "Commodities"]),
        "weather": lambda df: df["category"] == "Climate and Weather",
        "allnonpol": NON_POL,
    }
    calibrators = {
        "isotonic": [{}],
        "platt": [{"include_intercept": True}, {"include_intercept": False}],
        "beta_binom": [{"n_buckets": 10, "prior_strength": 5.0},
                       {"n_buckets": 20, "prior_strength": 5.0},
                       {"n_buckets": 20, "prior_strength": 25.0},
                       {"n_buckets": 40, "prior_strength": 1.0}],
    }
    taus = [0.02, 0.03, 0.05]
    for src_name, src_f in sources.items():
        for cal, kw_list in calibrators.items():
            for kw in kw_list:
                for tau in taus:
                    kwtag = "_".join(f"{k}{v}" for k, v in kw.items()) or "def"
                    specs.append({
                        "id": f"cdt::allcatpol::{src_name}::{cal}::{kwtag}::tau{tau}",
                        "name": f"FLB transfer {src_name}->politics "
                                f"[{cal} {kwtag} tau={tau}]",
                        "target": "allcat_politics",
                        "fit_filter": src_f,
                        "target_filter": POL,
                        "calibrator": cal, "cal_kwargs": kw, "tau": tau,
                        "venue": "kalshi", "category": "politics",
                    })
    return specs


def _liquidity_tier_specs():
    """id 119: liquidity-tier matched transfer. Fit non-pol within a volume tier,
    apply to politics within the matched tier."""
    specs = []
    for metric in ("volume", "open_interest"):
        for n_tiers in (3, 5):
            for tier in range(n_tiers):
                for tau in (0.03, 0.05):
                    def mk(metric=metric, n_tiers=n_tiers, tier=tier):
                        def fit_f(df):
                            base = df[NON_POL(df)] if False else df  # within full df
                            v = df[metric].fillna(0.0)
                            q = pd.qcut(v.rank(method="first"), n_tiers,
                                        labels=False, duplicates="drop")
                            return NON_POL(df) & (q == tier)
                        def tgt_f(df):
                            v = df[metric].fillna(0.0)
                            q = pd.qcut(v.rank(method="first"), n_tiers,
                                        labels=False, duplicates="drop")
                            return POL(df) & (q == tier)
                        return fit_f, tgt_f
                    fit_f, tgt_f = mk()
                    specs.append({
                        "id": f"cdt::liqtier::{metric}::nt{n_tiers}::t{tier}::tau{tau}",
                        "name": f"Liquidity-tier transfer {metric} "
                                f"tier{tier}/{n_tiers} tau={tau}",
                        "target": "allcat_politics",
                        "fit_filter": fit_f, "target_filter": tgt_f,
                        "calibrator": "isotonic", "cal_kwargs": {}, "tau": tau,
                        "venue": "kalshi", "category": "politics",
                    })
    return specs


def _panel_intl_specs():
    """ids 120/121: international-analog pooling. Fit on non-US (intl level),
    apply to US (federal/state/primary/local) on panel target."""
    specs = []
    intl = lambda df: df["level"] == "international"           # noqa: E731
    us = lambda df: df["level"].isin(["federal", "state", "primary",  # noqa: E731
                                      "local", "other"])
    for cal in ("isotonic", "platt"):
        for tau in (0.03, 0.04, 0.05):
            specs.append({
                "id": f"cdt::intl::{cal}::tau{tau}",
                "name": f"Intl-analog (intl->US) [{cal} tau={tau}]",
                "target": "panel_election",
                "fit_filter": intl, "target_filter": us,
                "calibrator": cal, "cal_kwargs": {}, "tau": tau,
                "venue": "polymarket", "category": "politics",
            })
    return specs


def _panel_cycle_specs():
    """id 134/263: multi-cycle self-transfer. Fit on EARLIER cycles, trade LATER.
    Leave-one-cycle-out style: fit on all-but-c, eval on c (discovery only)."""
    specs = []
    cycles = [2018, 2020, 2022, 2024]
    for c in cycles:
        for tau in (0.03, 0.05):
            def mk(c=c):
                fit_f = lambda df: df["cycle"] != c     # noqa: E731
                tgt_f = lambda df: df["cycle"] == c     # noqa: E731
                return fit_f, tgt_f
            fit_f, tgt_f = mk()
            specs.append({
                "id": f"cdt::cycleLOO::c{c}::tau{tau}",
                "name": f"Multi-cycle self-transfer LOO eval={c} tau={tau}",
                "target": "panel_election",
                "fit_filter": fit_f, "target_filter": tgt_f,
                "calibrator": "isotonic", "cal_kwargs": {}, "tau": tau,
                "venue": "polymarket", "category": "politics",
            })
    # id263: fit 2018+2020 -> trade 2022+2024
    for tau in (0.03, 0.05):
        fit_f = lambda df: df["cycle"].isin([2018, 2020])      # noqa: E731
        tgt_f = lambda df: df["cycle"].isin([2022, 2024])      # noqa: E731
        specs.append({
            "id": f"cdt::cycleEarlyLate::tau{tau}",
            "name": f"FLB cross-cycle 18/20->22/24 tau={tau}",
            "target": "panel_election",
            "fit_filter": fit_f, "target_filter": tgt_f,
            "calibrator": "isotonic", "cal_kwargs": {}, "tau": tau,
            "venue": "polymarket", "category": "politics",
        })
    return specs


def _panel_downballot_specs():
    """id 122/327: down-ballot/primary N-expansion. Fit on primaries+downballot,
    apply within that universe (in-universe) and to headline (federal)."""
    specs = []
    downballot = lambda df: (df["is_primary"] == True) | \
        df["level"].isin(["state", "local"])                  # noqa: E731,E712
    headline = lambda df: df["level"] == "federal"            # noqa: E731
    for transfer, tgt_f in (("in_universe", downballot),
                            ("headline", headline)):
        for tau in (0.03, 0.05):
            specs.append({
                "id": f"cdt::downballot::{transfer}::tau{tau}",
                "name": f"Down-ballot N-expansion -> {transfer} tau={tau}",
                "target": "panel_election",
                "fit_filter": downballot, "target_filter": tgt_f,
                "calibrator": "isotonic", "cal_kwargs": {}, "tau": tau,
                "venue": "polymarket", "category": "politics",
            })
    return specs


def all_specs():
    specs = []
    specs += _allcat_pol_specs()
    specs += _liquidity_tier_specs()
    specs += _panel_intl_specs()
    specs += _panel_cycle_specs()
    specs += _panel_downballot_specs()
    return specs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = all_specs()
    print(f"enumerated {len(specs)} concrete variants")
    rows = []
    for i, spec in enumerate(specs):
        try:
            r = run_variant(spec, n_perm=150)
        except Exception as ex:
            r = {"id": spec["id"], "name": spec["name"], "status": f"error:{ex}",
                 "n_trades": 0, "n_clusters": 0, "net_ev": float("nan"),
                 "ci_lo": float("nan"), "ci_hi": float("nan"),
                 "placebo_leak": False, "used_intraday": False}
        rows.append(r)
        if (i + 1) % 25 == 0 or (i + 1) == len(specs):
            ok = sum(1 for x in rows if x.get("status") == "ok")
            print(f"  [{i+1}/{len(specs)}] ok={ok}")
    # clean for JSON (no NaN -> null)
    def _clean(v):
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        return v
    rows = [{k: _clean(v) for k, v in r.items()} for r in rows]
    payload = {
        "family": "cross-domain-transfer",
        "class_covered": "cross-domain",
        "n_variants": len(rows),
        "split": "discovery",
        "scorer": "dartboard.score.score_trades (slippage=0.005, lag=0)",
        "stats": "dartboard.stats.cluster_robust_t_p; placebo leak rules a/b",
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")
    # quick top-3 by net_ev among ok
    ok = [r for r in rows if r.get("status") == "ok" and r.get("net_ev") is not None]
    ok.sort(key=lambda r: r["net_ev"], reverse=True)
    print("TOP 5 by net_ev:")
    for r in ok[:5]:
        print(f"  {r['net_ev']:+.4f} n={r['n_trades']} cl={r['n_clusters']} "
              f"p={r.get('p')} leak={r['placebo_leak']} :: {r['name']}")


if __name__ == "__main__":
    main()
