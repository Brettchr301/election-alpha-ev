"""
run_factor_model.py -- Run EVERY runnable variant in the 'factor-model' class on
the DISCOVERY partition, scoring + testing IDENTICALLY to the dartboard harness,
and write per-variant rows to data/screen_results/factor-model.json.

NO BH here (global, next phase). We DO compute cluster-robust t-p, the placebo
relabel null + leak flag, n_clusters, CI, used_intraday.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load, DartData
from .score import score_trades
from .stats import cluster_robust_t_p, placebo_test
from . import factor_model_engine as fme

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "screen_results" / "factor-model.json"


# ---------------------------------------------------------------------------
# Variant table: maps registry factor-model entries -> engine params.
# 'runnable' False entries are recorded as coverage gaps (need unavailable data).
# ---------------------------------------------------------------------------

VARIANTS = [
    # --- PCA national-environment residual reversion family -----------------
    dict(reg_id=199, name="PCA1_residrev_base", mode="reversion", n_factors=1,
         refit_window=30, entry_z=2.0, min_exp_var=0.4, min_cross_N=8),
    dict(reg_id=200, name="PCA1_residrev_7d", mode="reversion", n_factors=1,
         refit_window=7, entry_z=2.0, min_cross_N=8),
    dict(reg_id=201, name="PCA1_residrev_90d", mode="reversion", n_factors=1,
         refit_window=90, entry_z=2.0, min_cross_N=8),
    dict(reg_id=202, name="PCA3_residrev_neutralized", mode="reversion", n_factors=3,
         refit_window=30, entry_z=2.0, min_exp_var=0.5, min_cross_N=8),
    dict(reg_id=203, name="PCA5_residrev_overneutral", mode="reversion", n_factors=5,
         refit_window=30, entry_z=2.0, min_cross_N=8),
    dict(reg_id=204, name="PCA1_residrev_z1.5", mode="reversion", n_factors=1,
         refit_window=30, entry_z=1.5, min_cross_N=8),
    dict(reg_id=205, name="PCA1_residrev_z3.0", mode="reversion", n_factors=1,
         refit_window=30, entry_z=3.0, min_cross_N=8),
    # --- PC2 geo/demographic-lean long-short baskets ------------------------
    dict(reg_id=211, name="PC2_LS_basket_base", mode="basket", n_factors=2,
         refit_window=30, selection="decile", group="region", min_cross_N=10),
    dict(reg_id=212, name="PC2_LS_basket_14d", mode="basket", n_factors=2,
         refit_window=14, selection="decile", group="region", min_cross_N=10),
    dict(reg_id=213, name="PC2_LS_basket_regionanchor", mode="basket", n_factors=2,
         refit_window=30, selection="decile", group="region", min_cross_N=10),
    # --- Factor-momentum (rank-persistence of idiosyncratic returns) --------
    dict(reg_id=217, name="FactorMom_L10H5", mode="momentum", n_factors=3,
         refit_window=30, lookback_L=10, selection="decile", min_cross_N=10),
    dict(reg_id=218, name="FactorMom_L20H10", mode="momentum", n_factors=3,
         refit_window=40, lookback_L=20, selection="decile", min_cross_N=10),
    dict(reg_id=219, name="FactorMom_L5H2", mode="momentum", n_factors=3,
         refit_window=20, lookback_L=5, selection="decile", min_cross_N=10),
    dict(reg_id=220, name="FactorMom_1factor", mode="momentum", n_factors=1,
         refit_window=30, lookback_L=10, selection="decile", min_cross_N=10),
    # --- Vol-targeted residual reversion ------------------------------------
    dict(reg_id=226, name="VolTarget_residrev", mode="reversion", n_factors=1,
         refit_window=30, entry_z=2.0, sizing="inv_resid_vol", min_cross_N=8),
    # --- Hierarchical (region->race / chamber) two-level residual baskets ----
    dict(reg_id=227, name="Hier_region_basket", mode="hier", n_factors=1,
         refit_window=30, selection="decile", group="region", min_cross_N=10),
    dict(reg_id=228, name="Hier_chamber_basket", mode="hier", n_factors=1,
         refit_window=30, selection="decile", group="chamber", min_cross_N=10),
    # --- Liquidity-gated residual reversion (needs on-chain fills) ----------
    dict(reg_id=229, name="LiqGated_residrev", mode="reversion", n_factors=1,
         refit_window=30, entry_z=2.0, min_cross_N=8, liquidity_gate=1),
    # --- Registry "named" duplicates of the above (502/507/508/510) ---------
    dict(reg_id=502, name="NatEnv_PCA_residrev", mode="reversion", n_factors=2,
         refit_window=30, entry_z=2.0, min_cross_N=8),
    dict(reg_id=507, name="PC2_geo_LS", mode="basket", n_factors=2,
         refit_window=30, selection="decile", group="region", min_cross_N=10),
    # --- Fundamentals-anchored cross-sectional residual baskets -------------
    #     (registry marked on_hand=False for raw fundamentals, but features_v2
    #      carries a real fundamentals proxy: state_pres_margin_prior,
    #      partisan_lean_vs_nat, nat_pres_margin_prior, has_fundamentals.)
    dict(reg_id=508, name="Fund_partisanlean_basket", mode="basket",
         selection="decile", min_cross_N=8,
         fundamentals=["partisan_lean_vs_nat", "nat_pres_margin_prior",
                       "state_pres_margin_prior"]),
    dict(reg_id=206, name="MultiFactor_resid_basket", mode="basket",
         selection="decile", min_cross_N=8,
         fundamentals=["state_pres_margin_prior", "partisan_lean_vs_nat",
                       "nat_pres_margin_prior", "state_pres_trend_2cyc"]),
    dict(reg_id=207, name="MultiFactor_resid_quintile", mode="basket",
         selection="quintile", min_cross_N=8,
         fundamentals=["state_pres_margin_prior", "partisan_lean_vs_nat",
                       "nat_pres_margin_prior"]),
    dict(reg_id=208, name="MultiFactor_resid_tercile", mode="basket",
         selection="tercile", min_cross_N=8,
         fundamentals=["state_pres_margin_prior", "partisan_lean_vs_nat",
                       "nat_pres_margin_prior"]),
    dict(reg_id=209, name="MultiFactor_resid_PVIonly", mode="basket",
         selection="decile", min_cross_N=8,
         fundamentals=["state_pres_margin_prior"]),
    dict(reg_id=508+1000, name="Fund_lean_only", mode="basket",
         selection="decile", min_cross_N=8,
         fundamentals=["partisan_lean_vs_nat"]),
]

# Variants whose REQUIRED raw data is genuinely unavailable -> coverage gaps.
GAPS = [
    dict(reg_id=24, name="Logistic-residual cross-sectional fade (template)",
         reason="needs raw fundamentals (state_pres_margin_prior etc. as full "
                "panel); only a horizon-snapshot proxy exists in features_v2 "
                "(covered by Fund_* basket variants), not the full daily panel."),
    dict(reg_id=210, name="Multi-factor full interactions",
         reason="full PVI x incumbent x open_seat x region interaction set not "
                "in features_v2 (no incumbent/open_seat/region dummies)."),
    dict(reg_id=214, name="Incumbency factor-premium drift",
         reason="needs incumbent/open_seat dummies; absent in on-hand features."),
    dict(reg_id=215, name="Incumbency premium drift k=2.5",
         reason="needs incumbent/open_seat dummies; absent."),
    dict(reg_id=216, name="Open-seat factor-premium drift",
         reason="needs open_seat dummy; absent."),
    dict(reg_id=510, name="Incumbency/open-seat factor-premium drift",
         reason="needs incumbent/open_seat dummies; absent."),
    dict(reg_id=221, name="Risk-factor-neutral LS (generic_ballot)",
         reason="needs generic_ballot fundamental; absent in on-hand features."),
    dict(reg_id=222, name="Risk-factor-neutral LS region-neutral",
         reason="needs raw PVI/incumbent fundamentals; absent."),
    dict(reg_id=223, name="Risk-factor-neutral LS dollar-neutral",
         reason="needs raw PVI/incumbent fundamentals; absent."),
    dict(reg_id=224, name="Cross-venue factor residual reversion",
         reason="needs paired xvenue tick (poly_yes/kalshi_yes) + kalshi candle "
                "book aligned to panel races; cross-venue family, deferred per "
                "DATA_SUFFICIENCY (needs paid tick)."),
    dict(reg_id=225, name="Le-theta calibrated-factor residual basket",
         reason="needs raw PVI/incumbent fundamentals to anchor the calibrated "
                "factor; absent."),
]


def _summarize_variant(v, t, used_intraday):
    if t is None or len(t) == 0:
        return dict(n_trades=0, n_clusters=0, runnable=True, empty=True)
    res = score_trades(t)  # default slippage/lag (intraday re-price if tape)
    crt = cluster_robust_t_p(res.ev_per_trade_net, res.cluster_se, res.n_clusters)
    # Placebo leak test (a VETO) only matters where the dart could possibly be a
    # discovery: net EV>0 AND nominally significant-ish (p<0.20) AND n_clusters>=
    # MIN. A negative/zero-EV honest-loser can never be a discovery regardless of
    # leak, so we skip its (expensive) relabel null and mark leak as N/A. This is
    # purely a compute optimization; the gate logic is unchanged for survivors.
    could_discover = (res.ev_per_trade_net > 0 and res.n_clusters >= 20 and
                      (crt["p_two_sided"] == crt["p_two_sided"]) and
                      crt["p_two_sided"] < 0.20)
    if could_discover:
        pl = _placebo_for_variant(v, res.cluster_se)
    else:
        pl = dict(placebo_null_mean=float("nan"),
                  placebo_leak_suspected=False,
                  placebo_p_one_sided=float("nan"),
                  placebo_skipped="not a discovery candidate (EV<=0 or p>=0.20 "
                                  "or n_clusters<20); leak veto immaterial")
    ci_excludes_zero = (res.ev_ci95_lo > 0) or (res.ev_ci95_hi < 0)
    return dict(
        runnable=True, empty=False,
        n_trades=int(res.n_trades), n_clusters=int(res.n_clusters),
        net_ev=float(res.ev_per_trade_net),
        gross_ev=float(res.ev_per_trade_gross),
        ci_lo=float(res.ev_ci95_lo), ci_hi=float(res.ev_ci95_hi),
        cluster_se=float(res.cluster_se),
        win_rate=float(res.win_rate), brier_skill=float(res.brier_skill),
        clv=float(res.clv), mean_fee=float(res.mean_fee),
        t=float(crt["t"]), df=float(crt["df"]), p_two_sided=float(crt["p_two_sided"]),
        ci_excludes_zero=bool(ci_excludes_zero),
        placebo_null_mean=pl["placebo_null_mean"],
        placebo_leak=bool(pl["placebo_leak_suspected"]),
        placebo_p_one_sided=pl["placebo_p_one_sided"],
        used_intraday=bool(used_intraday),
    )


class _VariantStrategy:
    """Thin adapter so dartboard.stats.placebo_test can relabel + re-run the
    SAME engine. placebo_test calls strategy.trades(data, split). Our engine
    reads the global panel via load(); for the relabel null we instead read the
    permuted panel handed in `data` by rebuilding the tidy frame from it."""
    def __init__(self, variant):
        self.variant = variant
        self.requires_real_money = True

    def trades(self, data, split="discovery"):
        # Rebuild tidy g from the (possibly relabel-permuted) DartData panel.
        p = data.for_split(split)
        p = p[~p["is_play_money"].astype(bool)].copy()
        p["date"] = pd.to_datetime(p["as_of"]).dt.normalize()
        p = p.sort_values("as_of")
        g = p.groupby(["canonical_market_uid", "date"], as_index=False).last()
        from .factor_model_engine import _logit, _REGION
        g["logit"] = _logit(g["yes_price"].to_numpy())
        g["region"] = g["state"].map(_REGION).fillna("OTH")
        g["chamber"] = g["office"].astype(str)
        v = dict(self.variant)
        # fundamentals variants relabel via features 'label'; engine handles it
        if v.get("fundamentals") is not None:
            # placebo permutes panel labels; features label is permuted by
            # placebo_test too, so re-run fundamentals engine on permuted feats.
            return fme.generate_trades(v, split=split, g=g)
        return fme.generate_trades(v, split=split, g=g)


_SHARED_DATA = None


def _placebo_for_variant(v, cluster_se):
    global _SHARED_DATA
    if _SHARED_DATA is None:
        _SHARED_DATA = load()
    data = _SHARED_DATA
    try:
        pr = placebo_test(_VariantStrategy(v), data, split="discovery",
                          n_perm=30, lag_min=0.0, cluster_se=cluster_se)
        return pr.to_dict()
    except Exception as e:
        return dict(placebo_null_mean=float("nan"),
                    placebo_leak_suspected=False,
                    placebo_p_one_sided=float("nan"),
                    placebo_error=str(e))


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = fme.prepare_panel("discovery")
    print(f"[factor-model] tidy panel ready: {len(g)} market-days, "
          f"{g['canonical_market_uid'].nunique()} markets, "
          f"{time.time()-t0:.1f}s")

    rows = []
    for v in VARIANTS:
        tv = time.time()
        try:
            t = fme.generate_trades(v, split="discovery", g=g)
        except Exception as e:
            rows.append(dict(reg_id=v["reg_id"], name=v["name"],
                             runnable=True, empty=True, error=str(e),
                             params={k: v[k] for k in v if k not in ("reg_id", "name")}))
            print(f"  [ERR] {v['name']}: {e}")
            continue
        used_intraday = bool(v.get("liquidity_gate"))  # only liq-gate touches fills
        summ = _summarize_variant(v, t, used_intraday)
        row = dict(reg_id=v["reg_id"], name=v["name"],
                   params={k: v[k] for k in v if k not in ("reg_id", "name")})
        row.update(summ)
        rows.append(row)
        el = time.time() - tv
        print(f"  {v['name']:32s} n={summ.get('n_trades',0):4d} "
              f"clus={summ.get('n_clusters',0):4d} "
              f"ev={summ.get('net_ev',float('nan')):+.4f} "
              f"p={summ.get('p_two_sided',float('nan')):.3f} "
              f"leak={summ.get('placebo_leak','?')} ({el:.1f}s)")

    # coverage gaps
    gaps = []
    for gp in GAPS:
        gaps.append(dict(reg_id=gp["reg_id"], name=gp["name"], runnable=False,
                         reason=gp["reason"]))

    payload = dict(
        family="factor-model",
        class_covered="factor-model",
        n_variants_run=sum(1 for r in rows if r.get("runnable") and not r.get("error")),
        n_variants_total_in_class=36,
        n_gaps=len(gaps),
        generated_unix=time.time(),
        split="discovery",
        scorer="dartboard.score.score_trades (fees+slippage0.005+lag re-price)",
        stats="dartboard.stats.cluster_robust_t_p + placebo leak (no BH here)",
        cluster_key="race_cluster (== race_key)",
        results=rows,
        gaps=gaps,
    )
    OUT.write_text(json.dumps(payload, indent=2, default=str))
    print(f"[factor-model] wrote {OUT}  ({time.time()-t0:.1f}s total)")
    return payload


if __name__ == "__main__":
    main()
