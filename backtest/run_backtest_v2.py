"""
DISCIPLINED EDGE SEARCH + BACKTEST v2
Reads FROZEN config_v2 + predictions_v2 + features_v2 (real prices/outcomes).
Runs the pre-registered PRIMARY rule (skill-vs-market edge-proportional, net of fees,
walk-forward), reports EV/bet + cluster-block 95% CI. Then the pre-registered SECONDARY
segments with BH + Bonferroni correction. For EVERY cell: placebo-collapse, OOS net CI,
per-cycle decomposition, not-one-cycle jackknife.

NO FABRICATION. All numbers computed from on-disk parquet. Negatives reported honestly.
"""
import json, sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r".")
CFG = json.loads((ROOT / "config" / "backtest_config_v2.json").read_text())
SEED = CFG["significance"]["random_seed"]          # 20260605
NBOOT = CFG["significance"]["bootstrap_resamples"]  # 10000
NSHUF = CFG["significance"]["placebo_plan"]["label_shuffle_null"]  # parsed below
NSHUF = 2000

# ---- fee table (fee_roundtrip * |s|) ----
FEES = {
    "polymarket": CFG["fees_and_slippage"]["polymarket"]["fee_roundtrip"],        # 0.03
    "polymarket_gh": CFG["fees_and_slippage"]["polymarket_gh"]["fee_roundtrip"],  # 0.03
    "predictit": CFG["fees_and_slippage"]["predictit"]["fee_roundtrip"],          # 0.06
    "kalshi": CFG["fees_and_slippage"]["kalshi"]["fee_roundtrip"],                # 0.02
}
DEFAULT_FEE = CFG["fees_and_slippage"]["default_fee_roundtrip"]  # 0.015

# ---- model mapping: prereg name -> engine predictions_v2 model name ----
# prereg primary "logit_walkforward" (price+time+cross-platform WF logit) == engine 'market_debias'
# prereg "market_null" == engine 'market'
# prereg "fundamentals_logit_walkforward" == engine 'fundamentals'
PRIMARY_MODEL = "market_debias"
NULL_MODEL = "market"
FUND_MODEL = "fundamentals"
BLEND_MODEL = "fund_blend"

PRIMARY_HORIZON = CFG["decision"]["primary_horizon_days"]  # 7
PRIMARY_TAU = CFG["entry_rule"]["primary_activation_threshold"]  # 0.0


def load():
    p = pd.read_parquet(ROOT / "data" / "predictions_v2.parquet")
    f = pd.read_parquet(ROOT / "data" / "features_v2.parquet")[
        ["canonical_market_uid", "horizon_days", "decision_price", "election_date"]
    ].rename(columns={"canonical_market_uid": "market_uid"})
    p = p.merge(f, on=["market_uid", "horizon_days"], how="left")
    # market_p = decision_price (the null model's p_hat). Re-assert.
    mk = p[p.model == NULL_MODEL][["market_uid", "horizon_days", "p_hat"]].rename(
        columns={"p_hat": "market_p"}
    )
    assert (mk.merge(p[p.model == NULL_MODEL], on=["market_uid", "horizon_days"]).eval(
        "abs(market_p - decision_price)"
    ).max() < 1e-9), "market_p != decision_price"
    p = p.merge(mk, on=["market_uid", "horizon_days"], how="left")
    # LEAK re-assert: every decision_time < election_date
    dt = pd.to_datetime(p["decision_time"])
    ed = pd.to_datetime(p["election_date"])
    assert (dt < ed).all(), "LOOKAHEAD: decision_time >= election_date"
    return p


def fee_for(platform):
    return FEES.get(platform, DEFAULT_FEE)


def net_pnl(df, model_name, tau=0.0):
    """Per-bet net PnL for the skill-vs-market edge-proportional metric.
    s = model_p - market_p ; gross = s*(y-market_p) ; net = gross - fee*|s|.
    Below tau on |s| -> position 0 (no bet)."""
    d = df[df.model == model_name].copy()
    s = (d["p_hat"] - d["market_p"]).to_numpy()
    if tau > 0:
        s = np.where(np.abs(s) >= tau, s, 0.0)
    y = d["outcome"].to_numpy().astype(float)
    mp = d["market_p"].to_numpy()
    fee = d["platform"].map(fee_for).to_numpy()
    gross = s * (y - mp)
    net = gross - fee * np.abs(s)
    out = d[["market_uid", "cycle", "office", "platform", "horizon_days", "outcome"]].copy()
    out["s"] = s
    out["market_p"] = mp
    out["gross"] = gross
    out["net"] = net
    return out


def cluster_block_ci(ledger, nboot=NBOOT, seed=SEED, level=0.95):
    """Resample whole cycles WITH REPLACEMENT; recompute mean net PnL/bet.
    Returns (mean, lo, hi, one_sided_p_le_0)."""
    if len(ledger) == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    cycles = ledger["cycle"].unique()
    groups = {c: ledger.loc[ledger.cycle == c, "net"].to_numpy() for c in cycles}
    mean_obs = ledger["net"].mean()
    boots = np.empty(nboot)
    ncy = len(cycles)
    for b in range(nboot):
        pick = rng.choice(cycles, size=ncy, replace=True)
        vals = np.concatenate([groups[c] for c in pick])
        boots[b] = vals.mean()
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, [a, 1 - a])
    # one-sided p that mean <= 0: fraction of bootstrap means at/below 0
    p_le0 = float((boots <= 0).mean())
    return (float(mean_obs), float(lo), float(hi), p_le0)


def placebo_shuffle(ledger_src_df, model_name, tau=0.0, nshuf=NSHUF, seed=SEED):
    """Within-cycle label shuffle (preserves per-cycle base rate). Returns null mean
    band + whether true EV is above the null band (one-sided)."""
    d = ledger_src_df[ledger_src_df.model == model_name].copy()
    s = (d["p_hat"] - d["market_p"]).to_numpy()
    if tau > 0:
        s = np.where(np.abs(s) >= tau, s, 0.0)
    mp = d["market_p"].to_numpy()
    fee = d["platform"].map(fee_for).to_numpy()
    y = d["outcome"].to_numpy().astype(float)
    cyc = d["cycle"].to_numpy()
    true_net = (s * (y - mp) - fee * np.abs(s)).mean()
    rng = np.random.default_rng(seed)
    cycles = np.unique(cyc)
    idx_by_cycle = {c: np.where(cyc == c)[0] for c in cycles}
    nulls = np.empty(nshuf)
    for k in range(nshuf):
        y_sh = y.copy()
        for c in cycles:
            ix = idx_by_cycle[c]
            y_sh[ix] = rng.permutation(y[ix])
        nulls[k] = (s * (y_sh - mp) - fee * np.abs(s)).mean()
    null_mean = float(nulls.mean())
    null_lo, null_hi = np.quantile(nulls, [0.025, 0.975])
    p_true_le_null = float((nulls >= true_net).mean())  # prob null >= true
    collapses = abs(null_mean) < 0.01  # placebo "collapses to ~0"
    above_band = true_net > null_hi
    return {
        "true_net": float(true_net),
        "null_mean": null_mean,
        "null_lo": float(null_lo),
        "null_hi": float(null_hi),
        "p_null_ge_true": p_true_le_null,
        "placebo_collapses": bool(collapses),
        "true_above_null_band": bool(above_band),
    }


def jackknife_cycles(ledger):
    """Remove each cycle in turn; report CI lower bound. not-one-cycle guard:
    min over jackknives of CI_lo must stay > 0."""
    res = {}
    for c in sorted(ledger["cycle"].unique()):
        sub = ledger[ledger.cycle != c]
        m, lo, hi, p = cluster_block_ci(sub, nboot=4000)
        res[str(c)] = {"mean": m, "ci_lo": lo, "ci_hi": hi, "p_le0": p, "n": int(len(sub))}
    los = [v["ci_lo"] for v in res.values() if not np.isnan(v["ci_lo"])]
    res["_min_ci_lo_over_jackknife"] = float(min(los)) if los else np.nan
    res["_not_one_cycle_ok"] = bool(min(los) > 0) if los else False
    return res


def per_cycle(ledger):
    out = {}
    for c in sorted(ledger["cycle"].unique()):
        sub = ledger[ledger.cycle == c]
        out[str(c)] = {
            "n": int(len(sub)),
            "mean_net": float(sub["net"].mean()),
            "sum_net": float(sub["net"].sum()),
        }
    return out


def evaluate_cell(name, src_df, ledger, model_name, full_jack=False, do_ci=True):
    """Full gate battery for one cell."""
    cell = {"name": name, "n": int(len(ledger))}
    if len(ledger) == 0:
        cell["empty"] = True
        return cell
    if do_ci:
        m, lo, hi, p = cluster_block_ci(ledger)
        cell.update({"mean_net": m, "ci_lo": lo, "ci_hi": hi, "p_le0": p})
    cell["per_cycle"] = per_cycle(ledger)
    cell["n_cycles"] = int(ledger["cycle"].nunique())
    pb = placebo_shuffle(src_df, model_name)
    cell["placebo"] = pb
    if full_jack and ledger["cycle"].nunique() > 1:
        cell["jackknife"] = jackknife_cycles(ledger)
    # gate flags
    ci_lo_pos = do_ci and (cell.get("ci_lo", -1) > 0)
    not_one_cycle = cell["n_cycles"] > 1 and (
        cell.get("jackknife", {}).get("_not_one_cycle_ok", False) if full_jack else True
    )
    cell["gates"] = {
        "placebo_collapses": pb["placebo_collapses"],
        "true_above_null_band": pb["true_above_null_band"],
        "ci_lo_gt_0": bool(ci_lo_pos),
        "not_one_cycle": bool(not_one_cycle),
    }
    cell["clears_all_gates"] = bool(
        pb["placebo_collapses"] and pb["true_above_null_band"] and ci_lo_pos and not_one_cycle
    )
    return cell


def main():
    p = load()
    results = {"config": "backtest_config_v2.json", "seed": SEED,
               "model_mapping": {"primary_logit_walkforward": PRIMARY_MODEL,
                                 "null": NULL_MODEL, "fundamentals": FUND_MODEL,
                                 "blend": BLEND_MODEL}}

    # ===== integrity re-asserts =====
    # no-skill control nets exactly 0
    null_led = net_pnl(p[p.horizon_days == PRIMARY_HORIZON], NULL_MODEL, tau=0.0)
    null_ev = float(null_led["net"].mean())
    results["control_noskill_net_ev_T7"] = null_ev
    assert abs(null_ev) < 1e-12, f"BASE-RATE FLOOR: null EV={null_ev} != 0"
    print(f"[GATE] no-skill control net EV @T-7 = {null_ev:.3e} (must be 0)  OK")

    # ===== PRIMARY: T-7, tau=0, logit_walkforward (market_debias), flat proportional =====
    src7 = p[p.horizon_days == PRIMARY_HORIZON]
    prim_led = net_pnl(src7, PRIMARY_MODEL, tau=PRIMARY_TAU)
    m, lo, hi, plo = cluster_block_ci(prim_led)
    pb = placebo_shuffle(src7, PRIMARY_MODEL, tau=PRIMARY_TAU)
    jk = jackknife_cycles(prim_led)
    primary = {
        "rule": "T-7, tau=0, model=logit_walkforward(market_debias), flat edge-proportional, net of per-platform fees",
        "n_bets": int(len(prim_led)),
        "n_cycles": int(prim_led["cycle"].nunique()),
        "ev_per_bet": m, "ci95_lo": lo, "ci95_hi": hi, "p_le0": plo,
        "placebo": pb,
        "per_cycle": per_cycle(prim_led),
        "jackknife": jk,
        "gates": {
            "placebo_collapses": pb["placebo_collapses"],
            "true_above_null_band": pb["true_above_null_band"],
            "ci_lo_gt_0": bool(lo > 0),
            "not_one_cycle": jk["_not_one_cycle_ok"],
        },
    }
    primary["clears_all_gates"] = bool(
        pb["placebo_collapses"] and pb["true_above_null_band"] and lo > 0
        and jk["_not_one_cycle_ok"]
    )
    results["primary"] = primary
    print(f"[PRIMARY] EV/bet={m:+.5f}  CI95=[{lo:+.5f},{hi:+.5f}]  p(<=0)={plo:.3f}  "
          f"placebo_null_mean={pb['null_mean']:+.5f}  clears_all={primary['clears_all_gates']}")

    # ===== SECONDARY segments (16 tests, ONE family) =====
    seg_cells = []   # (segname, cellname, ledger, src_df)
    # office (7) at T-7
    for off in CFG["secondary_segments"]["segments"][0]["cells"]:
        sub_src = src7[src7.office == off]
        led = net_pnl(sub_src, PRIMARY_MODEL, tau=PRIMARY_TAU)
        seg_cells.append(("office", off, led, sub_src))
    # horizon (3): T-30, T-7, T-1 -- full set each horizon
    for hd, nm in [(30, "T-30"), (7, "T-7"), (1, "T-1")]:
        sub_src = p[p.horizon_days == hd]
        led = net_pnl(sub_src, PRIMARY_MODEL, tau=PRIMARY_TAU)
        seg_cells.append(("horizon", nm, led, sub_src))
    # favorite_longshot_bucket (3) on market_p at T-7
    buckets = [("longshot_p_lt_0.10", lambda x: x < 0.10),
               ("mid_0.10_to_0.90", lambda x: (x >= 0.10) & (x <= 0.90)),
               ("favorite_p_gt_0.90", lambda x: x > 0.90)]
    for nm, fn in buckets:
        sub_src = src7[fn(src7["market_p"])]
        led = net_pnl(sub_src, PRIMARY_MODEL, tau=PRIMARY_TAU)
        seg_cells.append(("favorite_longshot_bucket", nm, led, sub_src))
    # platform (3) at T-7
    for plat in CFG["secondary_segments"]["segments"][3]["cells"]:
        sub_src = src7[src7.platform == plat]
        led = net_pnl(sub_src, PRIMARY_MODEL, tau=PRIMARY_TAU)
        seg_cells.append(("platform", plat, led, sub_src))

    secondary = []
    pvals = []
    for segname, cellname, led, sub_src in seg_cells:
        cell = evaluate_cell(f"{segname}:{cellname}", sub_src, led, PRIMARY_MODEL,
                             full_jack=True)
        cell["segment"] = segname
        cell["cell"] = cellname
        secondary.append(cell)
        pvals.append(cell.get("p_le0", 1.0))

    # ===== multiple testing: BH FDR q=0.05 + Bonferroni alpha=0.05 =====
    m_tests = len(pvals)
    pv = np.array([1.0 if (x is None or np.isnan(x)) else x for x in pvals])
    order = np.argsort(pv)
    bh_adj = np.empty(m_tests)
    # BH adjusted p-values
    ranked = pv[order]
    adj = ranked * m_tests / (np.arange(1, m_tests + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    bh_adj[order] = adj
    bonf = np.clip(pv * m_tests, 0, 1)
    for i, cell in enumerate(secondary):
        cell["p_le0_raw"] = float(pv[i])
        cell["bh_adj_p"] = float(bh_adj[i])
        cell["bonferroni_p"] = float(bonf[i])
        cell["claimed_after_correction"] = bool(
            bh_adj[i] < 0.05 and cell.get("ci_lo", -1) > 0
        )
    results["secondary"] = secondary
    results["multiple_testing"] = {
        "m_tests": m_tests, "method": "BH q=0.05 primary + Bonferroni alpha=0.05",
        "family": "all 16 secondary cells, ONE family",
    }

    # ===== summary flags =====
    any_clear = any(c.get("clears_all_gates", False) and c.get("claimed_after_correction", False)
                    for c in secondary) or results["primary"]["clears_all_gates"]
    results["any_cell_clears_all_gates"] = bool(any_clear)

    (ROOT / "backtest" / "results_v2.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote backtest/results_v2.json. any_cell_clears_all_gates={any_clear}")
    return results


if __name__ == "__main__":
    main()
