"""
run_statarb.py -- Execute every runnable stat-arb variant on the DISCOVERY
partition of split_full, score identically to the harness, run the outcome-
relabel placebo leak test, and write per-variant rows to
data/screen_results/stat-arb.json. NO BH here (global phase does that).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

from .. import score as score_mod
from .. import stats as stats_mod
from . import statarb_family as fam

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "screen_results" / "stat-arb.json"

N_PERM = 200
SEED = 20260605
SLIPPAGE = 0.005
LAG_MIN = 0.0  # daily panel has no intraday tape for these markets


def _market_labels(panel: pd.DataFrame) -> pd.DataFrame:
    """One label per (market, cycle) for the within-cycle relabel placebo."""
    return (panel[["canonical_market_uid", "cycle", "yes_label"]]
            .drop_duplicates("canonical_market_uid").reset_index(drop=True))


def _permuted_label_map(mlab: pd.DataFrame, rng) -> dict:
    new = mlab["yes_label"].to_numpy().copy()
    for cyc, sub in mlab.groupby("cycle", dropna=False):
        ii = mlab.index.get_indexer(sub.index)
        new[ii] = rng.permutation(new[ii])
    return dict(zip(mlab["canonical_market_uid"], new))


# precomputed within-cycle row groups for the vectorized permutation
_CYC_GROUPS = None


def _permuted_label_vec(mlab: pd.DataFrame, rng) -> np.ndarray:
    """Permute yes_label WITHIN cycle at the market level; return array aligned
    to mlab row order (same semantics as the harness _permute_panel_labels)."""
    global _CYC_GROUPS
    base = mlab["yes_label"].to_numpy()
    if _CYC_GROUPS is None:
        _CYC_GROUPS = [np.asarray(idx) for _, idx in
                       mlab.groupby("cycle", dropna=False).indices.items()]
    new = base.copy()
    for ii in _CYC_GROUPS:
        new[ii] = rng.permutation(base[ii])
    return new


def _score_trades(trades: pd.DataFrame):
    return score_mod.score_trades(trades, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)


def _net_pnl_table(trades: pd.DataFrame):
    """Per-trade net PnL per unit for BOTH possible YES outcomes (0/1).

    Under the outcome-relabel placebo ONLY `resolved_outcome` changes; venue,
    side, price_paid, fees and category are FIXED. So we precompute net[i,0]
    (if the market resolves YES=0) and net[i,1] (YES=1) using the SAME economics
    as dartboard.score.score_trades, then the placebo is a pure vectorized
    lookup. Verified to match score_trades.ev_per_trade_net on the true labels."""
    n = len(trades)
    side = trades["side"].to_numpy()
    venue = trades["venue"].astype(str).str.lower().to_numpy()
    size = trades["size"].astype(float).to_numpy()
    yes_px = trades["entry_price"].astype(float).to_numpy()
    cat = (trades["category"].astype(str).to_numpy() if "category" in trades.columns
           else np.array(["politics"] * n))
    net0 = np.empty(n); net1 = np.empty(n)
    for i in range(n):
        price_paid = score_mod._price_paid(side[i], yes_px[i], SLIPPAGE)
        for outcome in (0, 1):
            payout = score_mod._settle_value(side[i], outcome)
            won = payout > 0
            gross = size[i] * (payout - price_paid)
            fee = score_mod._round_trip_fee(venue[i], price_paid, size[i],
                                            won, payout, str(cat[i]))
            net = (gross - fee) / size[i]
            if outcome == 0:
                net0[i] = net
            else:
                net1[i] = net
    return net0, net1


def run_variant(vid, fn, params, note, panel, mlab):
    t0 = time.time()
    picks = fn(panel, **params)
    trades = fam._picks_to_trades(panel, picks, name=f"statarb_{vid}")
    n = len(trades)
    if n == 0:
        return {
            "id": vid, "name": f"statarb_{vid}", "class": "stat-arb",
            "n_trades": 0, "n_clusters": 0, "net_ev": None,
            "ci_lo": None, "ci_hi": None, "cluster_se": None,
            "t": None, "df": None, "p_two_sided": None,
            "placebo_null_mean": None, "placebo_leak": None,
            "win_rate": None, "gross_ev": None, "mean_fee": None,
            "used_intraday": False, "coverage_note": note + " | NO TRADES",
            "runnable": True, "secs": round(time.time() - t0, 2),
        }
    res = _score_trades(trades)
    stat = stats_mod.cluster_robust_t_p(res.ev_per_trade_net, res.cluster_se,
                                        res.n_clusters)
    # ---- outcome-relabel placebo (leak detector), VECTORIZED ----
    # Precompute net PnL for both outcomes (economics fixed under relabel); the
    # placebo EV is then a vectorized lookup per permuted label vector.
    net0, net1 = _net_pnl_table(trades)
    rng = np.random.default_rng(SEED)
    mu = trades["market_uid"].to_numpy()
    # mlab gives one permuted label per market; build per-market index for mu
    mlab_idx = {m: i for i, m in enumerate(mlab["canonical_market_uid"].to_numpy())}
    pos = np.array([mlab_idx.get(m, -1) for m in mu])
    base_out = trades["resolved_outcome"].to_numpy().astype(int)
    null = []
    for _ in range(N_PERM):
        new_lab = _permuted_label_vec(mlab, rng)  # array aligned to mlab rows
        out = np.where(pos >= 0, new_lab[pos], base_out)
        ev = np.where(out == 1, net1, net0).mean()
        null.append(ev)
    arr = np.array(null, dtype=float)
    valid = arr[~np.isnan(arr)]
    true_ev = res.ev_per_trade_net
    null_mean = float(valid.mean()) if len(valid) else float("nan")
    null_std = float(valid.std(ddof=1)) if len(valid) > 1 else float("nan")
    scale = res.cluster_se if (res.cluster_se == res.cluster_se and res.cluster_se > 0) \
        else (null_std if null_std == null_std else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    leak = bool(rule_a or rule_b)

    return {
        "id": vid, "name": f"statarb_{vid}", "class": "stat-arb",
        "n_trades": int(n), "n_clusters": int(res.n_clusters),
        "net_ev": float(true_ev), "gross_ev": float(res.ev_per_trade_gross),
        "ci_lo": float(res.ev_ci95_lo), "ci_hi": float(res.ev_ci95_hi),
        "cluster_se": float(res.cluster_se),
        "t": stat["t"], "df": stat["df"], "p_two_sided": stat["p_two_sided"],
        "placebo_null_mean": null_mean, "placebo_null_std": null_std,
        "placebo_leak": leak,
        "win_rate": float(res.win_rate), "mean_fee": float(res.mean_fee),
        "used_intraday": False,
        "ci_excludes_zero": bool((res.ev_ci95_lo > 0) or (res.ev_ci95_hi < 0)),
        "coverage_note": note, "runnable": True,
        "secs": round(time.time() - t0, 2),
    }


def main():
    panel = fam.load_discovery_panel()
    mlab = _market_labels(panel)
    variants = fam.build_variants()
    ckpt = OUT.parent / "_statarb_ckpt.jsonl"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    rows = []
    print(f"discovery panel: {len(panel)} rows, "
          f"{panel['canonical_market_uid'].nunique()} markets/clusters")
    print(f"running {len(variants)} runnable variants + "
          f"{len(fam.UNRUNNABLE)} unrunnable-by-data "
          f"({len(done)} resumed from checkpoint)", flush=True)
    for vid in sorted(variants):
        if vid in done:
            rows.append(done[vid])
            print(f"  {vid}: (cached)", flush=True)
            continue
        fn, params, note = variants[vid]
        try:
            r = run_variant(vid, fn, params, note, panel, mlab)
        except Exception as e:
            r = {"id": vid, "name": f"statarb_{vid}", "class": "stat-arb",
                 "runnable": True, "error": repr(e), "coverage_note": note,
                 "n_trades": 0, "n_clusters": 0, "net_ev": None,
                 "placebo_leak": None}
        rows.append(r)
        with open(ckpt, "a") as f:
            f.write(json.dumps(r) + "\n")
        ev = r.get("net_ev")
        evs = f"{ev:+.4f}" if isinstance(ev, float) else "  NA  "
        print(f"  {vid}: n={r.get('n_trades')} clus={r.get('n_clusters')} "
              f"ev={evs} leak={r.get('placebo_leak')} "
              f"p={r.get('p_two_sided')} ({r.get('secs')}s)"
              + (f" ERR {r['error']}" if 'error' in r else ""), flush=True)
    # unrunnable rows (honest coverage)
    for vid, why in fam.UNRUNNABLE.items():
        rows.append({"id": vid, "name": f"statarb_{vid}", "class": "stat-arb",
                     "runnable": False, "reason_unrunnable": why,
                     "n_trades": 0, "n_clusters": 0, "net_ev": None,
                     "placebo_leak": None, "coverage_note": "UNRUNNABLE: " + why})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "family": "stat-arb",
        "registry_class": "stat-arb",
        "discovery_partition": "split_full.parquet (rmv2 discovery)",
        "cluster_key": "canonical cluster_id (rmv2::<race_key>)",
        "scorer": "dartboard.score.score_trades (fees+slippage0.005+lag0)",
        "stats": "dartboard.stats.cluster_robust_t_p (BH applied globally later)",
        "n_perm_placebo": N_PERM, "slippage": SLIPPAGE, "lag_min": LAG_MIN,
        "n_variants_total_in_class": 55,
        "n_variants_runnable": len(variants),
        "n_variants_unrunnable": len(fam.UNRUNNABLE),
        "results": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT}  ({len(rows)} rows)")
    return payload


if __name__ == "__main__":
    main()
