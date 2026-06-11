"""Run the market-making family on the DISCOVERY partition and write per-variant
rows to data/screen_results/market-making.json. No BH here (global next phase)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dartboard.data import load as load_data
from dartboard.score import score_trades, DEFAULT_SLIPPAGE, DEFAULT_LAG_MIN
from dartboard.stats import cluster_robust_t_p
from dartboard import family_market_making as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "screen_results" / "market-making.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def main():
    dd = load_data()
    tape_all = F.build_tape(dd)
    # DISCOVERY only (intraday clusters carry the frozen split)
    tape = tape_all[tape_all["split"] == "discovery"].reset_index(drop=True)
    print(f"discovery tape: {len(tape)} prints, "
          f"{tape['market_uid'].nunique()} markets, "
          f"{tape['cluster_id'].nunique()} clusters, "
          f"venues={tape['venue'].value_counts().to_dict()}")

    variants = F.build_variants()
    print(f"variants to run: {len(variants)}")

    results = []
    for i, v in enumerate(variants):
        trades = F.make_trades(tape, v["params"])
        if trades.empty:
            results.append({**_meta(v), "n_trades": 0, "n_clusters": 0,
                            "net_ev": None, "ci_lo": None, "ci_hi": None,
                            "cluster_se": None, "t": None, "p_two_sided": None,
                            "placebo_null_mean": None, "placebo_leak": False,
                            "used_intraday": True, "note": "no maker fills"})
            continue
        # score with the SAME harness (fees + slippage + intraday lag re-price)
        sr = score_trades(trades, data=dd, slippage=DEFAULT_SLIPPAGE,
                          lag_min=DEFAULT_LAG_MIN)
        tp = cluster_robust_t_p(sr.ev_per_trade_net, sr.cluster_se, sr.n_clusters)
        pl = F.placebo_leak(trades, sr.ev_per_trade_net, sr.cluster_se, n_perm=200)
        results.append({
            **_meta(v),
            "n_trades": sr.n_trades, "n_clusters": sr.n_clusters,
            "net_ev": _f(sr.ev_per_trade_net), "gross_ev": _f(sr.ev_per_trade_gross),
            "ci_lo": _f(sr.ev_ci95_lo), "ci_hi": _f(sr.ev_ci95_hi),
            "cluster_se": _f(sr.cluster_se), "win_rate": _f(sr.win_rate),
            "mean_fee": _f(sr.mean_fee),
            "t": _f(tp["t"]), "df": _f(tp["df"]), "p_two_sided": _f(tp["p_two_sided"]),
            "placebo_null_mean": _f(pl["placebo_null_mean"]),
            "placebo_leak": bool(pl["placebo_leak"]),
            "placebo_n_perm": pl["placebo_n_perm"],
            "used_intraday": True,
        })
        ev = results[-1]["net_ev"]
        print(f"[{i+1}/{len(variants)}] {v['name']:<34} "
              f"n={sr.n_trades:<6} clu={sr.n_clusters:<3} "
              f"ev={ev if ev is None else f'{ev:+.4f}'} "
              f"p={tp['p_two_sided']:.3f} leak={pl['placebo_leak']}")

    payload = {
        "family": "market-making",
        "class_covered": "market-making",
        "partition": "discovery",
        "split_file": "dartboard/split_full.parquet",
        "scorer": "dartboard.score.score_trades (fees+slippage=0.005+lag=1min)",
        "stats": "dartboard.stats.cluster_robust_t_p (df=n_clusters-1, two-sided)",
        "variants_run": len([r for r in results if r["n_trades"] > 0]),
        "variants_total_attempted": len(results),
        "variants_total_in_class": 34,
        "skipped_need_data": F.SKIPPED_NEED_DATA,
        "results": results,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")

    # console summary
    run = [r for r in results if r["n_trades"] > 0 and r["net_ev"] is not None]
    run.sort(key=lambda r: r["net_ev"], reverse=True)
    print("\nTOP 5 by net EV:")
    for r in run[:5]:
        print(f"  {r['name']:<34} ev={r['net_ev']:+.4f} "
              f"CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] clu={r['n_clusters']} "
              f"p={r['p_two_sided']:.3f} leak={r['placebo_leak']}")


def _f(x):
    if x is None:
        return None
    x = float(x)
    return None if (np.isnan(x) or np.isinf(x)) else x


def _meta(v):
    return {"name": v["name"], "reg_id": v["reg_id"], "params": v["params"]}


if __name__ == "__main__":
    main()
