"""
holdout_confirm.py -- FINAL GATE. Re-run every discovery survivor on the
never-touched HOLDOUT partition of dartboard/split_full.parquet using the
IDENTICAL engines / scorer / stats / placebo. A survivor CONFIRMS iff on holdout:
  net_ev > 0 AND ci_excludes_zero (cluster-robust 95%) AND NOT placebo_leak.

We do NOT re-do BH on holdout: BH already controlled the discovery FDR; the
holdout is the out-of-sample confirmation of each individual survivor. (We still
report each holdout cluster-robust p for transparency.)

Mechanism: each family engine hard-filters split=='discovery'. We monkeypatch the
split selection in each engine module to 'holdout' (FIT/calibration domains that
are deliberately disjoint -- e.g. the non-politics calibration corpus in the
cross-domain family, or the discovery-global vol_ref in the portfolio family --
are intentionally LEFT on their frozen fit set; only the TARGET universe that
generates tradeable rows is moved to holdout, exactly as the survivor strategy
would deploy).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

LEADERBOARD = ROOT / "dartboard" / "SCREEN_LEADERBOARD.json"
OUT = ROOT / "holdout_confirm_results.json"


def _load_survivors():
    d = json.load(open(LEADERBOARD))
    return d["survivors"]


# ===========================================================================
# CROSS-DOMAIN family
# ===========================================================================

def run_cross_domain_holdout(survivors):
    import dartboard.strategies.cross_domain_transfer as cdt
    from dartboard.strategies.run_cross_domain import all_specs

    # Patch run_variant's target split: monkeypatch by rebinding the literal via a
    # wrapper that swaps the module-level constant used in the filter.
    orig_run = cdt.run_variant
    src = orig_run.__code__
    # The filter is base["split"] == "discovery". We patch by providing a holdout
    # variant of run_variant that mirrors the original but selects holdout.
    # Easiest faithful path: re-implement the thin filtering shim by calling the
    # original internals but with a patched _load_allcat/_load_expanded that label
    # the TARGET split as 'holdout'. Instead we monkeypatch the comparison by
    # temporarily renaming the split values: map holdout->discovery on a COPY so
    # the unchanged engine selects the holdout rows as its target.
    specs = {s["name"]: s for s in all_specs()}

    # Build name->spec for the survivors of this class
    want = [r for r in survivors if r["class"] == "cross-domain"]
    results = []

    # Patch the two loaders so that the TARGET selection (split=='discovery')
    # actually picks the HOLDOUT rows, while the FIT domain (which uses the FULL
    # `base`, not split-filtered) is untouched.
    orig_allcat = cdt._load_allcat
    orig_expanded = cdt._load_expanded
    cdt._CACHE.clear()

    def allcat_holdout():
        df = orig_allcat()  # has a 'split' column
        df = df.copy()
        # relabel so the engine's =='discovery' filter selects holdout rows
        df["split"] = df["split"].map({"holdout": "discovery",
                                       "discovery": "holdout"}).fillna(df["split"])
        return df

    def expanded_holdout():
        df = orig_expanded()
        df = df.copy()
        df["split"] = df["split"].map({"holdout": "discovery",
                                       "discovery": "holdout"}).fillna(df["split"])
        return df

    for r in want:
        spec = specs.get(r["name"])
        if spec is None:
            results.append({**r, "holdout_status": "spec-not-found"})
            continue
        cdt._CACHE.clear()
        cdt._load_allcat = allcat_holdout
        cdt._load_expanded = expanded_holdout
        try:
            res = cdt.run_variant(spec, n_perm=200)
        finally:
            cdt._load_allcat = orig_allcat
            cdt._load_expanded = orig_expanded
            cdt._CACHE.clear()
        results.append(_pack(r, res, ev_key="net_ev"))
    return results


# ===========================================================================
# FAVORITE-LONGSHOT family
# ===========================================================================

def run_flb_holdout(survivors):
    import dartboard.screen_favorite_longshot as flb

    want = [r for r in survivors if r["class"] == "favorite-longshot"]

    # Patch the split filter: every dataset builder uses _split_for(...) =='discovery'.
    # We swap the split map so 'holdout' clusters are labeled 'discovery'.
    orig_split_map = flb._split_map

    def holdout_split_map():
        m = orig_split_map()
        return {k: ("discovery" if v == "holdout" else
                    ("holdout" if v == "discovery" else v)) for k, v in m.items()}

    flb._SPLITMAP = None
    flb._split_map = holdout_split_map
    flb._SPLITMAP = holdout_split_map()

    # Rebuild datasets on holdout
    kal = flb.ds_kalshi_allcat()
    kal_pol = kal[kal["category"].str.lower().isin(["politics", "elections"])].copy()
    kal_sports = kal[kal["category"].str.lower() == "sports"].copy()
    kal_nonpol = kal[~kal["category"].str.lower().isin(["politics", "elections"])].copy()
    rmv2 = flb.ds_rmv2(7)
    expd = flb.ds_expanded(7)
    pmexp = flb.ds_pmexp(7)
    kdeep = flb.ds_kdeep(7)
    panel = pd.concat([rmv2, expd, pmexp, kdeep], ignore_index=True)

    TAU = 0.02

    def L(theta=None, tau=0.0, band=None, leg="both", cal=None, fit_df=None):
        return lambda d: flb._edge_sides(d, theta=theta, tau=tau, band=band, leg=leg,
                                         cal=cal, fit_df=(fit_df if fit_df is not None else d))

    def FB(band, leg, tau=0.0, fit_df=None):
        return lambda d: flb._flat_band(d, band, leg, tau=tau,
                                        fit_df=(fit_df if fit_df is not None else d))

    # Map survivor NAME -> (df, side_fn) reproducing screen_favorite_longshot.main
    def builder_for(name):
        # theta grid
        if name.startswith("FLB247_theta_"):
            th = float(name.split("_")[2])
            return kal_pol, L(theta=th, tau=TAU, leg="both")
        if name == "FLB230_global_debias_kalshi_politics":
            return kal_pol, L(theta=flb._theta_for("kalshi", "politics", 7), tau=TAU, leg="both")
        if name == "FLB251_kalshi_fee_debias":
            return kal_pol, L(theta=flb._theta_for("kalshi", "politics", 7), tau=TAU, leg="both")
        # longshot-short bands FLB236/237/238 _short_lo_hi_kalshi
        if name.startswith("FLB238_short_0.1_0.2_kalshi"):
            return kal_pol, FB((0.10, 0.20), "longshot_short")
        if name.startswith("FLB237_short_0.05_0.1_kalshi"):
            return kal_pol, FB((0.05, 0.10), "longshot_short")
        if name.startswith("FLB236_short_0.01_0.05_kalshi"):
            return kal_pol, FB((0.01, 0.05), "longshot_short")
        # favorite bands FLB231-235 _fav_lo_hi_kalshi
        if name.startswith("FLB235_fav_0.9_0.95_kalshi"):
            return kal_pol, FB((0.90, 0.95), "favorite_only", tau=0.0)
        if name.startswith("FLB234_fav_0.8_0.9_kalshi"):
            return kal_pol, FB((0.80, 0.90), "favorite_only", tau=0.0)
        if name.startswith("FLB233_fav_0.7_0.8_kalshi"):
            return kal_pol, FB((0.70, 0.80), "favorite_only", tau=0.0)
        if name.startswith("FLB232_fav_0.6_0.7_kalshi"):
            return kal_pol, FB((0.60, 0.70), "favorite_only", tau=0.0)
        if name.startswith("FLB231_fav_0.5_0.6_kalshi"):
            return kal_pol, FB((0.50, 0.60), "favorite_only", tau=0.0)
        if name == "B529_cpt_skew_fade_kalshi":
            return kal_pol, (lambda d: flb._cpt_overlay(d))
        if name == "B66_baserate_neglect_fav_overbet_short_kalshi":
            return kal_pol, FB((0.85, 0.999), "longshot_short")
        if name == "B47_cpt_near_certainty_carry_kalshi":
            return kal_pol, FB((0.95, 0.999), "favorite_only")
        if name == "FLB574_xdomain_sports2politics_platt":
            return kal_pol, L(cal="platt", tau=TAU, leg="both", fit_df=kal_sports)
        if name == "FLB574_xdomain_sports2politics_isotonic":
            return kal_pol, L(cal="isotonic", tau=TAU, leg="both", fit_df=kal_sports)
        if name == "FLB574_xdomain_kalshiAll2panel_isotonic":
            return panel, L(cal="isotonic", tau=TAU, leg="both", fit_df=kal_nonpol)
        # panel variants
        if name == "FLB230_global_debias_panel":
            return panel, L(theta=flb._theta_for("polymarket", "politics", 7), tau=TAU, leg="both")
        if name == "FLB270_theta_le2026_panel":
            return panel, L(theta=1.31, tau=TAU, leg="both")
        return None, None

    results = []
    try:
        for r in want:
            df, sfn = builder_for(r["name"])
            if df is None:
                results.append({**r, "holdout_status": "builder-not-mapped"})
                continue
            res = flb.run_variant(r["name"], r.get("registry_ids"), df, sfn,
                                  fee_free=False, run_placebo=True)
            results.append(_pack_flb(r, res))
    finally:
        flb._split_map = orig_split_map
        flb._SPLITMAP = None
    return results


# ===========================================================================
# CARRY family
# ===========================================================================

def run_carry_holdout(survivors):
    import dartboard.screen_carry as carry

    want = [r for r in survivors if r["class"] == "carry"]
    orig_split_disc = carry._split_disc

    def holdout_split_disc(source):
        sf = pd.read_parquet(carry.SPLIT_FULL)
        s = sf[sf["source"] == source]
        disc = set(s.loc[s["split"] == "holdout", "raw_id"].astype(str))  # HOLDOUT
        strat = dict(zip(s["raw_id"].astype(str), s["stratum"].astype(str)))
        return disc, strat

    carry._split_disc = holdout_split_disc
    try:
        sources = {"exp": carry.load_exp(), "kdeep": carry.load_kdeep(),
                   "allcat": carry.load_allcat()}
        variants = {v["name"]: v for v in carry.build_variants()}
        results = []
        for r in want:
            v = variants.get(r["name"])
            if v is None:
                results.append({**r, "holdout_status": "variant-not-found"})
                continue
            res = carry.run_variant(sources[v["source"]], v, do_placebo=True)
            results.append(_pack(r, res, ev_key="net_ev"))
    finally:
        carry._split_disc = orig_split_disc
    return results


# ===========================================================================
# PORTFOLIO family (carry_vol_portfolio)
# ===========================================================================

def run_portfolio_holdout(survivors):
    import screen_carry_vol_portfolio as pf

    want = [r for r in survivors if r["class"] == "portfolio"]
    orig_load = pf.load_decision_panel

    def holdout_load():
        df = pd.read_parquet(pf.EXP_PATH, columns=[
            "race_group_id", "market_uid", "as_of", "price", "outcome", "platform"])
        sp = pd.read_parquet(pf.SPLIT_PATH)
        amap = dict(zip(sp["cluster_id"], sp["split"]))
        df["cluster_id"] = "exp::" + df["race_group_id"].astype(str)
        df["split"] = df["cluster_id"].map(amap)
        df = df[df["split"] == "holdout"].copy()  # HOLDOUT
        df = df.dropna(subset=["price", "outcome", "as_of"])
        df["price"] = df["price"].astype(float).clip(0.0001, 0.9999)
        df["outcome"] = df["outcome"].astype(int)
        df["venue"] = df["platform"].astype(str).str.lower()
        df = df.sort_values(["market_uid", "as_of"]).reset_index(drop=True)
        return df

    pf.load_decision_panel = holdout_load
    try:
        df = pf.load_decision_panel()
        markets = pf.build_market_arrays(df)
        variants = {t[0]: t for t in pf.make_variants(markets)}
        results = []
        for r in want:
            v = variants.get(r["name"])
            if v is None:
                results.append({**r, "holdout_status": "variant-not-found"})
                continue
            name, registry_id, cls, signal_fn, k_back, min_quotes = v
            res = pf.score_variant(markets, signal_fn, k_back, min_quotes,
                                   name, registry_id, cls, do_placebo=True)
            results.append(_pack(r, res, ev_key="net_ev"))
    finally:
        pf.load_decision_panel = orig_load
    return results


# ===========================================================================
# Packers + verdict
# ===========================================================================

def _confirm(net_ev, ci_lo, ci_hi, leak):
    if net_ev is None or not np.isfinite(net_ev):
        return False
    if ci_lo is None or ci_hi is None or not (np.isfinite(ci_lo) and np.isfinite(ci_hi)):
        return False
    ci_excl = (ci_lo > 0) or (ci_hi < 0)
    return bool(net_ev > 0 and ci_excl and not bool(leak))


def _pack(r, res, ev_key="net_ev"):
    net = res.get(ev_key)
    net = float(net) if (net is not None and np.isfinite(float(net))) else None
    lo, hi = res.get("ci_lo"), res.get("ci_hi")
    lo = float(lo) if (lo is not None and np.isfinite(float(lo))) else None
    hi = float(hi) if (hi is not None and np.isfinite(float(hi))) else None
    leak = bool(res.get("placebo_leak"))
    return {
        "name": r["name"], "class": r["class"],
        "discovery_net_ev": r["net_ev"], "discovery_ci": [r["ci_lo"], r["ci_hi"]],
        "discovery_n_clusters": r["n_clusters"], "discovery_bh_q": r["bh_q"],
        "holdout_net_ev": net, "holdout_ci_lo": lo, "holdout_ci_hi": hi,
        "holdout_n_trades": res.get("n_trades"),
        "holdout_n_clusters": res.get("n_clusters"),
        "holdout_p": res.get("p_two_sided") or res.get("p"),
        "holdout_placebo_null_mean": res.get("placebo_null_mean"),
        "holdout_placebo_leak": leak,
        "holdout_status": res.get("status", "ok"),
        "confirms": _confirm(net, lo, hi, leak),
    }


def _pack_flb(r, res):
    net = res.get("net_ev")
    net = float(net) if (net is not None and np.isfinite(float(net))) else None
    lo, hi = res.get("ci_lo"), res.get("ci_hi")
    lo = float(lo) if (lo is not None and np.isfinite(float(lo))) else None
    hi = float(hi) if (hi is not None and np.isfinite(float(hi))) else None
    leak = bool(res.get("placebo_leak_suspected"))
    return {
        "name": r["name"], "class": r["class"],
        "discovery_net_ev": r["net_ev"], "discovery_ci": [r["ci_lo"], r["ci_hi"]],
        "discovery_n_clusters": r["n_clusters"], "discovery_bh_q": r["bh_q"],
        "holdout_net_ev": net, "holdout_ci_lo": lo, "holdout_ci_hi": hi,
        "holdout_n_trades": res.get("n_trades"),
        "holdout_n_clusters": res.get("n_clusters"),
        "holdout_p": res.get("p_two_sided"),
        "holdout_placebo_null_mean": res.get("placebo_null_mean"),
        "holdout_placebo_leak": leak,
        "holdout_status": res.get("skipped", "ok"),
        "confirms": _confirm(net, lo, hi, leak),
    }


def main():
    survivors = _load_survivors()
    print(f"survivors to confirm: {len(survivors)}")
    by_class = {}
    for r in survivors:
        by_class.setdefault(r["class"], 0)
        by_class[r["class"]] += 1
    print("by class:", by_class)

    all_results = []
    print("\n== CROSS-DOMAIN ==", flush=True)
    all_results += run_cross_domain_holdout(survivors)
    print(f"  done ({sum(1 for x in all_results if x['class']=='cross-domain')})", flush=True)

    print("== FAVORITE-LONGSHOT ==", flush=True)
    all_results += run_flb_holdout(survivors)
    print("  done", flush=True)

    print("== CARRY ==", flush=True)
    all_results += run_carry_holdout(survivors)
    print("  done", flush=True)

    print("== PORTFOLIO ==", flush=True)
    all_results += run_portfolio_holdout(survivors)
    print("  done", flush=True)

    n_conf = sum(1 for r in all_results if r.get("confirms"))
    print(f"\n=== CONFIRMED ON HOLDOUT: {n_conf} / {len(all_results)} ===")
    for r in sorted(all_results, key=lambda x: -(x["holdout_net_ev"] or -9)):
        hv = r["holdout_net_ev"]
        hs = f"{hv:+.4f}" if hv is not None else "  n/a "
        clo = r["holdout_ci_lo"]; chi = r["holdout_ci_hi"]
        cis = f"[{clo:+.4f},{chi:+.4f}]" if (clo is not None and chi is not None) else "[   n/a   ]"
        flag = "CONFIRM" if r["confirms"] else "       "
        print(f"  {flag} disc={r['discovery_net_ev']:+.4f} hold={hs} {cis} "
              f"ncl={r.get('holdout_n_clusters')} leak={r['holdout_placebo_leak']} "
              f":: {r['name'][:50]}")

    json.dump({"n_survivors": len(survivors), "n_confirmed": n_conf,
               "results": all_results}, open(OUT, "w"), indent=2, default=str)
    print("wrote", OUT)
    return all_results


if __name__ == "__main__":
    main()
