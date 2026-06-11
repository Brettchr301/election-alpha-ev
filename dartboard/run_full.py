"""
run_full.py -- consolidated re-score of ALL reference + intraday-variant darts
under the HARDENED gate, with BH applied across the whole set.

Why a custom driver (vs dartboard.run):
  - The tape-reading OFI darts (onchain_ofi*, *_kalshi*, *_pm_real) do NOT read the
    PANEL yes_label -- they read the intraday tape's OWN resolved_outcome. The
    standard panel-label placebo therefore cannot perturb them (documented leak
    caveat in onchain_ofi.py). For those we run a TAPE-relabel leak check instead:
    shuffle the tape's own resolved_outcome WITHIN venue and re-score; an honest
    dart's EV must collapse.
  - The two big OFI-Kalshi darts have ~26k trades; 100x panel permutation is
    prohibitively slow and uninformative for them. The tape-relabel check is both
    correct and fast (the trades frame is fixed; we just relabel its outcomes).

Gate is IDENTICAL to dartboard.run: credible == BH-significant(cluster-robust t,
FDR=0.10 across ALL darts) AND NOT placebo_leak AND n_clusters>=MIN AND CI!=0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as dboard_data
from .run import load_strategy
from .score import score_trades
from .stats import (placebo_test, bh_adjust, cluster_robust_t_p,
                    MIN_CLUSTERS_DEFAULT)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "dartboard" / "leaderboard_full.json"
OUT_MD = ROOT / "dartboard" / "leaderboard_full.md"

# darts whose decision reads the intraday TAPE's own outcome (panel placebo N/A)
TAPE_DARTS = {
    "onchain_ofi", "onchain_ofi_maker",
    "onchain_ofi_kalshi", "onchain_ofi_kalshi_maker", "onchain_ofi_pm_real",
}
# intraday-data darts (for the 'used_intraday' flag)
INTRADAY_DARTS = {
    "favorite_longshot_kalshi", "favorite_longshot_pm", "favorite_longshot_short",
    "recalibration_kalshi", "recalibration_pm", "lastmile_carry_kalshi",
    "onchain_ofi_kalshi", "onchain_ofi_kalshi_maker", "onchain_ofi_pm_real",
}

DARTS = [
    # --- 6 reference darts (+ controls) on the daily panel ---
    "favorite_longshot", "recalibration_powerlogit", "lastmile_carry",
    "onchain_ofi", "onchain_ofi_maker", "pca_factor_reversion",
    "naive_close_forecast", "daily_meanrev_placebo",
    # --- intraday-data variants ---
    "favorite_longshot_kalshi", "favorite_longshot_pm", "favorite_longshot_short",
    "recalibration_kalshi", "recalibration_pm", "lastmile_carry_kalshi",
    "onchain_ofi_kalshi", "onchain_ofi_kalshi_maker", "onchain_ofi_pm_real",
]


def _tape_relabel_leak(trades: pd.DataFrame, true_ev: float, cluster_se: float,
                       n_perm: int = 200, seed: int = 20260605) -> dict:
    """Leak check for tape-reading darts: shuffle the trades' OWN resolved_outcome
    at the (market) level WITHIN venue and re-score. Honest dart -> EV collapses.
    Same leak rules as stats.placebo_test (rule a within ~cluster_se of true_ev;
    rule b |null|>=0.5|true| same sign)."""
    if trades is None or len(trades) == 0:
        return {"placebo_null_mean": float("nan"), "placebo_leak_suspected": False,
                "placebo_n_perm": 0, "placebo_p_one_sided": float("nan"),
                "placebo_kind": "tape_relabel"}
    rng = np.random.default_rng(seed)
    # re-score from CANONICAL columns only: the passed frame is the ALREADY-SCORED
    # trades (carries econ cols payout/price_paid/gross/net) and re-scoring it
    # would collide in _summarize. Keep only the input schema.
    from .base import TRADE_COLUMNS
    keep = [c for c in (TRADE_COLUMNS + ["category", "is_play_money",
            "fee_free_politics", "cycle"]) if c in trades.columns]
    t = trades[keep].copy().reset_index(drop=True)
    # one outcome per market_uid
    mkt = t[["market_uid", "venue", "resolved_outcome"]].drop_duplicates("market_uid")
    nulls = []
    for _ in range(n_perm):
        lab = mkt["resolved_outcome"].to_numpy().copy()
        for v, sub in mkt.groupby("venue"):
            ii = mkt.index.get_indexer(sub.index)
            lab[ii] = rng.permutation(lab[ii])
        remap = dict(zip(mkt["market_uid"], lab))
        tt = t.copy()
        tt["resolved_outcome"] = tt["market_uid"].map(remap).astype(int)
        ev = score_trades(tt, data=None, slippage=0.005, lag_min=0.0).ev_per_trade_net
        nulls.append(ev)
    arr = np.array(nulls, float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0 or true_ev != true_ev:
        return {"placebo_null_mean": float("nan"), "placebo_leak_suspected": False,
                "placebo_n_perm": n_perm, "placebo_p_one_sided": float("nan"),
                "placebo_kind": "tape_relabel"}
    null_mean = float(arr.mean())
    p_ge = float(np.mean(arr >= true_ev))
    scale = cluster_se if (cluster_se == cluster_se and cluster_se > 0) else (
        float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return {"placebo_null_mean": null_mean,
            "placebo_leak_suspected": bool(rule_a or rule_b),
            "placebo_n_perm": int(len(arr)),
            "placebo_p_one_sided": p_ge,
            "placebo_kind": "tape_relabel"}


def main(n_placebo_panel=100, n_placebo_tape=50, slippage=0.005, lag_min=1.0,
         fdr=0.10, min_clusters=MIN_CLUSTERS_DEFAULT):
    data = dboard_data.load()
    records = []
    for spec in DARTS:
        strat = load_strategy(spec)
        name = strat.name
        trades = strat.trades(data, split="discovery")
        score = score_trades(trades, data=data, slippage=slippage, lag_min=lag_min)
        rec = {"name": name, "description": strat.description,
               "split": "discovery", "used_intraday": name in INTRADAY_DARTS,
               **score.to_dict()}
        tt = cluster_robust_t_p(score.ev_per_trade_net, score.cluster_se,
                                score.n_clusters)
        rec["t_stat"] = tt["t"]; rec["t_df"] = tt["df"]
        rec["p_cluster_robust"] = tt["p_two_sided"]
        # placebo / leak
        if score.n_trades == 0:
            rec.update({"placebo_null_mean": None, "placebo_leak_suspected": None,
                        "placebo_n_perm": 0, "placebo_kind": "none"})
        elif name in TAPE_DARTS:
            lk = _tape_relabel_leak(score.trades, score.ev_per_trade_net,
                                    score.cluster_se, n_perm=n_placebo_tape)
            rec.update(lk)
        else:
            pb = placebo_test(strat, data, split="discovery",
                              n_perm=n_placebo_panel, slippage=slippage,
                              lag_min=0.0, cluster_se=score.cluster_se)
            d = pb.to_dict(); d["placebo_kind"] = "panel_relabel"
            rec.update(d)
        print(f"[{name}] n={rec['n_trades']} clusters={rec['n_clusters']} "
              f"ev={rec['ev_per_trade_net'] if rec['ev_per_trade_net']==rec['ev_per_trade_net'] else float('nan'):+.4f} "
              f"t={rec.get('t_stat'):+.2f} p_cr={rec.get('p_cluster_robust'):.3f} "
              f"leak={rec.get('placebo_leak_suspected')} kind={rec.get('placebo_kind')}",
              flush=True)
        records.append(rec)

    # BH across ALL darts on cluster-robust p
    pvals = [r.get("p_cluster_robust") for r in records]
    bh = bh_adjust(pvals, alpha=fdr)
    for r, q, rej in zip(records, bh["qvalues"], bh["reject"]):
        r["bh_qvalue"] = q
        r["bh_significant"] = bool(rej)
        lo, hi = r.get("ev_ci95_lo"), r.get("ev_ci95_hi")
        ci_ex = bool(lo is not None and lo == lo and hi == hi and (lo > 0 or hi < 0))
        r["ci_excludes_zero"] = ci_ex
        nc = int(r.get("n_clusters") or 0)
        enough = nc >= min_clusters
        r["enough_power"] = enough
        leak = bool(r.get("placebo_leak_suspected"))
        r["credible"] = bool(rej and (not leak) and enough and ci_ex)
        if r["n_trades"] == 0:
            r["verdict"] = "no-trades"
        elif not enough:
            r["verdict"] = "insufficient-power"
        elif leak:
            r["verdict"] = "placebo-leak"
        elif r["credible"]:
            r["verdict"] = "credible"
        else:
            r["verdict"] = "not-credible"

    records.sort(key=lambda r: (-(r["ev_per_trade_net"]
                                  if r["ev_per_trade_net"] == r["ev_per_trade_net"]
                                  else -1e9)))
    payload = {"split": "discovery", "slippage": slippage, "lag_min": lag_min,
               "n_placebo_panel": n_placebo_panel, "n_placebo_tape": n_placebo_tape,
               "bh_fdr": fdr, "bh_threshold": bh["threshold"],
               "min_clusters": min_clusters,
               "split_clusters": data.panel.groupby("split")["race_cluster"].nunique().to_dict(),
               "darts": records}
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=_jsafe))
    print("Wrote", OUT_JSON, flush=True)
    return payload


def _jsafe(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    raise TypeError(str(type(o)))


if __name__ == "__main__":
    main()
