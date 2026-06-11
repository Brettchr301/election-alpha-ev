"""
build_universe_200.py -- deterministically enumerate the FROZEN ~200-config
strategy universe across the 16 pre-registered families and write
config/universe_200.json.

DEFERRAL RULE (checked at build time, recorded in the JSON):
  * F12 polls-vs-market   -> DEFERRED unless a polls table is present.
  * F16 smart-money/flow  -> DEFERRED unless historical/onchain/oc_series.parquet
                             exists (the on-chain fills series).
Deferred families contribute ZERO configs to the run count. The run count is the
number of configs across the ENABLED families only -- that is the N that the
data-snooping correction (Reality Check / SPA / Deflated Sharpe) must account for.

Each config is one fully-bound strategy: family + params + sizing. The engine
reads this same file so the JSON and the executed grid are the same object.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

HIST = Path(r"./historical")
OC_SERIES = HIST / "onchain" / "oc_series.parquet"
STRAT_DIR = Path(r"./strategy")
OUT = STRAT_DIR / "config" / "universe_200.json"


def _polls_present() -> bool:
    """A usable polls table would be a parquet/csv with poll-update timestamps.
    None of these exist in historical/, so F12 is deferred."""
    cands = [
        HIST / "polls.parquet",
        HIST / "polls.csv",
        HIST / "polling.parquet",
        HIST / "finegrain" / "polls.parquet",
    ]
    return any(p.exists() for p in cands)


def _onchain_present() -> bool:
    return OC_SERIES.exists()


# ---------------------------------------------------------------------------
# FROZEN parameter grids per family (enabled families only enumerate configs).
# ---------------------------------------------------------------------------
def _enabled_configs() -> list[dict]:
    cfgs: list[dict] = []

    def add(family, name, params, sizings):
        for sz in sizings:
            cfgs.append({"family": family, "name": name,
                         "params": dict(params), "sizing": sz})

    # F1 favorite-longshot: 8 thr x 2 side x {flat,kelly} = 32
    for thr, side in itertools.product(
            [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
            ["long_favorite", "short_longshot"]):
        add("F1", "favorite_longshot", {"threshold": thr, "side": side},
            ["flat", "frac_kelly"])

    # F2 time-to-resolution: 4 eT x 2 side x 2 band x 2 exit x {flat} = 32
    for eT, side, band, ex in itertools.product(
            [45, 21, 7, 2], ["favorite", "underdog"], [0.60, 0.80],
            ["hold_to_resolution", "exit_at_inner_Tk"]):
        add("F2", "time_to_resolution",
            {"entry_T": eT, "side": side, "band": band, "exit": ex}, ["flat"])

    # F3 momentum: 3 L x 2 m x 2 H x 2 exit x {flat} = 24
    for L, m, H, ex in itertools.product(
            [3, 7, 14], [0.05, 0.12], [5, 14], ["fixed_H", "reversal_stop"]):
        add("F3", "momentum", {"L": L, "m": m, "H": H, "exit": ex}, ["flat"])

    # F4 mean-reversion: 2 L x 2 m x 2 H x 2 exit x {flat} = 16
    for L, m, H, ex in itertools.product(
            [2, 7], [0.06, 0.12], [5, 14], ["partial_revert", "fixed_H"]):
        add("F4", "mean_reversion", {"L": L, "m": m, "H": H, "exit": ex}, ["flat"])

    # F5 carry/stale: 2 W x 2 eps x 2 D x {flat} = 8
    for W, eps, D in itertools.product([10, 30], [0.03, 0.06], [10, 4]):
        add("F5", "carry_stale", {"W": W, "eps": eps, "D": D}, ["flat"])

    # F7 extreme-favorite carry / sell-insurance: 3 thr x 2 exit x {flat,kelly} = 12
    for thr, ex in itertools.product([0.90, 0.93, 0.96],
                                     ["hold_to_resolution", "exit_Tk"]):
        add("F7", "extreme_favorite_carry", {"threshold": thr, "exit": ex},
            ["flat", "frac_kelly"])

    # F8 cross-market pairs (cointegrated races): 2 zthr x 2 horizon x 2 exit x {flat} = 8
    for z, hz, ex in itertools.product([2.0, 2.5], [10, 30],
                                       ["converge", "hold_res"]):
        add("F8", "cross_market_pairs", {"z_entry": z, "horizon": hz, "exit": ex},
            ["flat"])

    # F9 lead-lag (liquid leads down-ballot): 2 lag x 2 thr x 2 exit x {flat} = 8
    for lag, thr, ex in itertools.product([2, 5], [0.08, 0.15],
                                          ["hold_res", "fixed_H"]):
        add("F9", "lead_lag", {"lag": lag, "move": thr, "exit": ex}, ["flat"])

    # F10 term-structure / calendar spreads: 2 near x 2 far x 2 side x {flat} = 8
    for near, far, side in itertools.product([7, 21], [45, 90],
                                             ["long_near", "short_near"]):
        add("F10", "term_structure", {"near_T": near, "far_T": far, "side": side},
            ["flat"])

    # F11 vol-regime: 2 volwin x 2 regime x 2 action x {flat} = 8
    for vw, reg, act in itertools.product([14, 30], ["low", "high"],
                                          ["carry", "breakout"]):
        add("F11", "vol_regime", {"vol_win": vw, "regime": reg, "action": act},
            ["flat"])

    # F13 round-number / threshold behavior: 2 level x 2 mode x 2 H x {flat} = 8
    for lvl, mode, H in itertools.product([0.50, 0.90], ["stick", "break"],
                                          [5, 14]):
        add("F13", "round_number", {"level": lvl, "mode": mode, "H": H}, ["flat"])

    # F14 resolution-bracket RV: 2 zthr x 2 exit x {flat} = 4
    for z, ex in itertools.product([1.5, 2.5], ["hold_res", "converge"]):
        add("F14", "bracket_rv", {"z_entry": z, "exit": ex}, ["flat"])

    # F15 ML return-prediction: 3 model x 2 horizon x 2 thr x {flat,kelly} = 24
    for model, hz, thr in itertools.product(["ridge", "gbm", "rf"], [1, 5],
                                            [0.02, 0.05]):
        add("F15", "ml_return_pred", {"model": model, "horizon": hz, "pred_thr": thr},
            ["flat", "frac_kelly"])

    return cfgs


FAMILY_META = {
    "F1": "Favorite-longshot bias (buy fav / short longshot, hold-to-res)",
    "F2": "Time-to-resolution convergence drift",
    "F3": "Momentum (lookback L x move m x hold H)",
    "F4": "Mean-reversion (fade move, partial-revert / fixed-H)",
    "F5": "Carry / stale-price (flat path near resolution)",
    "F6": "Calendar/event windows -- DROPPED (no derivable event windows beyond election_date already used by F2)",
    "F7": "Extreme-favorite carry / sell-insurance (p>=0.90)",
    "F8": "Cross-market relative-value / pairs (same race_group cointegration)",
    "F9": "Lead-lag (liquid national/presidential leads down-ballot in same group)",
    "F10": "Term-structure / calendar spreads (same race, near vs far horizon)",
    "F11": "Volatility regimes (low-vol carry vs high-vol breakout)",
    "F12": "Polls-vs-market divergence",
    "F13": "Round-number / threshold behavior (0.50 / 0.90 stickiness vs breakout)",
    "F14": "Resolution-bracket relative-value (adjacent-bracket implied-distribution smoothing)",
    "F15": "ML return-prediction / stat-arb (ridge/gbm/rf on path features, strict walk-forward)",
    "F16": "Smart-money follow (on-chain wallet PnL ranking)",
}


def build() -> dict:
    polls = _polls_present()
    onchain = _onchain_present()

    deferred = {}
    if not polls:
        deferred["F12"] = ("DEFERRED: no polls table found in historical/ "
                           "(checked polls.parquet/csv, polling.parquet, "
                           "finegrain/polls.parquet). Excluded from run count.")
    if not onchain:
        deferred["F16"] = (f"DEFERRED: on-chain fills series absent "
                           f"({OC_SERIES} does not exist). Smart-money & flow "
                           f"families excluded from run count.")
    # F6 is intentionally DROPPED (not deferred for data): no event windows
    # exist beyond election_date, which F2 already exploits. Documented, 0 configs.

    cfgs = _enabled_configs()
    # assign a stable global config_id (the trial index for the snooping correction)
    for i, c in enumerate(cfgs):
        c["config_id"] = i

    by_family: dict[str, int] = {}
    for c in cfgs:
        by_family[c["family"]] = by_family.get(c["family"], 0) + 1

    universe = {
        "schema_version": "2.0",
        "frozen": True,
        "frozen_at_utc": "2026-06-05",
        "frozen_by": "PREREGISTRATION_200.md",
        "mission": ("Pre-registered universe of ~200 DIRECTIONAL strategies on "
                    "resolved election prediction markets; find any with REAL, "
                    "fee-surviving, OUT-OF-SAMPLE, data-snooping-CORRECTED positive "
                    "risk-adjusted EV, or prove none exists. The correction "
                    "accounts for ALL enabled configs (N below)."),
        "data": {
            "panel": str(HIST / "resolved_markets_expanded.parquet"),
            "venues_real_money": ["predictit", "polymarket"],
            "fees_module": str(HIST / "fees.py"),
            "fees_applied_on": ["entry", "exit"],
        },
        "deferral_checks": {
            "polls_table_present": polls,
            "oc_series_parquet": str(OC_SERIES),
            "oc_series_present": onchain,
        },
        "deferred_families": deferred,
        "dropped_families": {
            "F6": "No derivable event windows beyond election_date (already used by F2). 0 configs."
        },
        "family_descriptions": FAMILY_META,
        "n_configs_total_enabled": len(cfgs),
        "configs_by_family": by_family,
        "sizing_options": {
            "flat": "fixed unit notional",
            "frac_kelly": "quarter-Kelly using TRAIN-only edge estimate",
        },
        "anti_overfit": {
            "walk_forward": "TRAIN on earlier cycles, EVALUATE on held-out later cycle",
            "splits": [
                {"train": [2018], "test": 2020},
                {"train": [2018, 2020], "test": 2022},
                {"train": [2018, 2020, 2022], "test": 2024},
            ],
            "corrections": ["Whites_Reality_Check", "Hansen_SPA", "Deflated_Sharpe_Ratio"],
            "correction_trial_count": len(cfgs),
            "placebo": "shuffle outcome within race_group_id -> EV collapses to ~0",
            "no_skill_control": "random side + random interior entry, hold-to-res -> EV ~ 0 (<=0 after fees)",
        },
        "configs": cfgs,
    }
    return universe


if __name__ == "__main__":
    u = build()
    OUT.write_text(json.dumps(u, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"ENABLED configs (RUN COUNT N) = {u['n_configs_total_enabled']}")
    print(f"by family = {u['configs_by_family']}")
    print(f"deferred = {list(u['deferred_families'].keys())}")
    print(f"dropped  = {list(u['dropped_families'].keys())}")
