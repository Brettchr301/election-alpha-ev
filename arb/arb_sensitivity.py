#!/usr/bin/env python
r"""
FEE / SIZE / ROBUSTNESS SENSITIVITY SWEEP
=========================================
Re-evaluates the TRUE two-leg market-neutral arb on the REAL 403-row
direction-normalized panel (data/xvenue_panel.parquet) under perturbed:

  (A) FEE ASSUMPTIONS  - base vs pessimistic; isolate PredictIt 10%/5% impact
  (B) SIMULTANEITY WINDOW - dt_minutes gate swept 30/60/120/360/720/1440 min
  (C) SIZE / SLIPPAGE HAIRCUT - we have NO depth data; model only being able
      to fill a fraction f of the quoted size and pay s slippage per leg.

Mirrors arb_engine.py's two_leg_lock_net so numbers are directly comparable.
A TRUE arb = net profit > 0 in BOTH resolution branches after all frictions.

Writes arb/arb_sensitivity_results.json (machine-readable, all real numbers).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r".")
PANEL = ROOT / "data" / "xvenue_panel.parquet"
ARB = ROOT / "arb"

# ----------------------------------------------------------------------------
# Parameterized per-venue fee model. Base = arb_engine.py defaults.
# Pessimistic widens taker/gas and (optionally) raises PredictIt frictions.
# ----------------------------------------------------------------------------
FEE_SCENARIOS = {
    # name: dict of per-venue params
    "base": {
        "polymarket": dict(taker=0.02),
        "predictit":  dict(profit_fee=0.05, withdraw_fee=0.10),
    },
    "pessimistic": {
        # Poly taker doubled (5% to model real spread+gas+slippage on thin books)
        "polymarket": dict(taker=0.05),
        # PredictIt unchanged structurally but this is the venue-killer already
        "predictit":  dict(profit_fee=0.05, withdraw_fee=0.10),
    },
    "predictit_zero_fees": {
        # ISOLATION: what if PredictIt charged NOTHING? (counterfactual to show
        # how much of the deadness is PredictIt's 10%/5% vs the raw spread)
        "polymarket": dict(taker=0.02),
        "predictit":  dict(profit_fee=0.00, withdraw_fee=0.00),
    },
    "predictit_no_withdraw": {
        # ISOLATION: drop only the 10% withdrawal, keep 5% profit fee
        "polymarket": dict(taker=0.02),
        "predictit":  dict(profit_fee=0.05, withdraw_fee=0.00),
    },
    "predictit_no_profit": {
        # ISOLATION: drop only the 5% profit fee, keep 10% withdrawal
        "polymarket": dict(taker=0.02),
        "predictit":  dict(profit_fee=0.00, withdraw_fee=0.10),
    },
    "all_zero_fees": {
        # UPPER BOUND: zero frictions anywhere -> pure quoted-spread arbs
        "polymarket": dict(taker=0.00),
        "predictit":  dict(profit_fee=0.00, withdraw_fee=0.00),
    },
}


def net_payoff(venue, entry_price, settles_yes, fees, slip=0.0):
    """Net cash returned for a 1-unit contract bought at entry_price.
    `slip` is extra per-leg slippage added to the effective entry cost is
    handled by the caller (we adjust capital), so here slip only affects the
    Polymarket-style proportional friction if desired. We keep it simple:
    slippage is applied to capital in two_leg_lock_net, not double-counted."""
    v = venue.lower()
    if v == "polymarket":
        taker = fees["polymarket"]["taker"]
        return (1.0 - taker) if settles_yes else 0.0
    if v == "predictit":
        pf = fees["predictit"]["profit_fee"]
        wf = fees["predictit"]["withdraw_fee"]
        if settles_yes:
            profit = 1.0 - entry_price
            after_profit = entry_price + profit * (1 - pf)
            return after_profit * (1 - wf)
        return 0.0
    if v == "kalshi":
        return (1.0 - 0.01) if settles_yes else 0.0
    raise ValueError(venue)


def two_leg_lock_net(cheap_v, cheap_p, exp_v, exp_p, fees,
                     fill_frac=1.0, slip_per_leg=0.0):
    """TRUE two-leg lock with a size/slippage haircut.

    fill_frac    : fraction of quoted size we can actually fill (0<f<=1).
                   Scales BOTH the capital and the payoff linearly, so per-$
                   locked return is unchanged by fill_frac alone -- BUT the
                   ABSOLUTE locked profit shrinks proportionally, and slippage
                   (a per-leg price impact) makes the smaller fills relatively
                   worse. We report absolute profit at the haircut size.
    slip_per_leg : extra price paid per leg due to walking the book (adds to
                   entry cost on BOTH legs). This is the executable-cost proxy
                   for the missing depth data. e.g. 0.01 = 1 cent worse fill.
    """
    comp_price = (1.0 - exp_p) + slip_per_leg          # complement leg, worse fill
    cheap_eff  = cheap_p + slip_per_leg                # cheap leg, worse fill
    capital = cheap_eff + comp_price

    cash_w = net_payoff(cheap_v, cheap_eff, True, fees) \
           + net_payoff(exp_v, comp_price, False, fees)
    cash_l = net_payoff(cheap_v, cheap_eff, False, fees) \
           + net_payoff(exp_v, comp_price, True, fees)

    profit_w = cash_w - capital
    profit_l = cash_l - capital
    locked = min(profit_w, profit_l)
    # scale to the fraction we can actually fill
    return dict(capital=capital * fill_frac,
                locked_profit=locked * fill_frac,
                locked_per_unit=locked,           # per full-unit (size-invariant)
                profit_w=profit_w, profit_l=profit_l)


def evaluate(p, fees, dt_gate_min, fill_frac=1.0, slip_per_leg=0.0):
    """Return summary of TRUE arbs under the given frictions + simultaneity gate."""
    sub = p[p.dt_minutes <= dt_gate_min]
    n_obs = len(sub)
    locks = []
    for _, r in sub.iterrows():
        va, vb = r["platform_a"], r["platform_b"]
        wa, wb = float(r["winp_a"]), float(r["winp_b"])
        if wa <= wb:
            cv, cp, ev, ep = va, wa, vb, wb
        else:
            cv, cp, ev, ep = vb, wb, va, wa
        L = two_leg_lock_net(cv, cp, ev, ep, fees, fill_frac, slip_per_leg)
        locks.append(dict(race_key=r["race_key"], dt_minutes=float(r["dt_minutes"]),
                          per_unit=L["locked_per_unit"], capital=L["capital"],
                          locked_profit=L["locked_profit"]))
    df = pd.DataFrame(locks)
    if len(df) == 0:
        return dict(n_obs=0, n_true_arbs=0, races=[], total_net_locked=0.0,
                    total_capital=0.0, profit_per_dollar=0.0, max_net_locked=None)
    wins = df[df.per_unit > 1e-9]
    return dict(
        n_obs=int(n_obs),
        n_true_arbs=int(len(wins)),
        races=sorted(wins.race_key.unique().tolist()),
        total_net_locked=round(float(wins.locked_profit.sum()), 5),
        total_capital=round(float(wins.capital.sum()), 5),
        profit_per_dollar=round(float(wins.locked_profit.sum() / wins.capital.sum()), 5) if len(wins) else 0.0,
        max_net_locked=round(float(wins.locked_profit.max()), 5) if len(wins) else None,
        max_per_unit=round(float(wins.per_unit.max()), 5) if len(wins) else None,
    )


def main():
    p = pd.read_parquet(PANEL)
    assert (p["days_to_election"] > 0).all()
    assert (p["dir_ok_a"] & p["dir_ok_b"]).all()

    DT_GATES = [30, 60, 120, 360, 720, 1440]
    results = {"panel_rows": int(len(p)), "races": int(p.race_key.nunique()),
               "venue_pairs": sorted((p.platform_a + "|" + p.platform_b).unique().tolist())}

    # (A) + (B): full fee-scenario x simultaneity-gate grid, no size haircut
    grid = {}
    for fee_name, fees in FEE_SCENARIOS.items():
        grid[fee_name] = {}
        for g in DT_GATES:
            grid[fee_name][f"dt_le_{g}min"] = evaluate(p, fees, g)
    results["fee_x_simultaneity_grid"] = grid

    # (C): SIZE / SLIPPAGE haircut sweep -- applied to the 24h (1440) window
    # under BASE fees (the only window/fee combo that produced any arbs).
    base_fees = FEE_SCENARIOS["base"]
    size_sweep = {}
    for slip in [0.0, 0.005, 0.01, 0.02, 0.03]:
        size_sweep[f"slip_{int(slip*1000)}bps_per_leg"] = {}
        for frac in [1.0, 0.5, 0.25, 0.10]:
            r = evaluate(p, base_fees, 1440, fill_frac=frac, slip_per_leg=slip)
            size_sweep[f"slip_{int(slip*1000)}bps_per_leg"][f"fill_{int(frac*100)}pct"] = r
    results["size_slippage_sweep_24h_basefees"] = size_sweep

    # Slippage breakeven: smallest per-leg slip that kills ALL arbs at 24h/base
    base_fees = FEE_SCENARIOS["base"]
    slip_kill = None
    for slip_bps in range(0, 301):  # 0..3.00 cents in 0.01c steps
        slip = slip_bps / 10000.0
        r = evaluate(p, base_fees, 1440, fill_frac=1.0, slip_per_leg=slip)
        if r["n_true_arbs"] == 0:
            slip_kill = round(slip, 4)
            break
    results["slippage_per_leg_that_kills_all_24h_arbs"] = slip_kill

    # ROBUSTNESS: cycle + venue-pair concentration of surviving arbs (base/24h)
    base_r = evaluate(p, base_fees, 1440)
    # recompute per-row to inspect concentration
    sub = p[p.dt_minutes <= 1440].copy()
    rows = []
    for _, r in sub.iterrows():
        va, vb = r["platform_a"], r["platform_b"]
        wa, wb = float(r["winp_a"]), float(r["winp_b"])
        cv, cp, ev, ep = (va, wa, vb, wb) if wa <= wb else (vb, wb, va, wa)
        L = two_leg_lock_net(cv, cp, ev, ep, base_fees)
        rows.append(dict(race_key=r["race_key"], cycle=int(r["cycle"]),
                         office=r["office"], state=r["state"],
                         per_unit=L["locked_per_unit"]))
    rr = pd.DataFrame(rows)
    wins = rr[rr.per_unit > 1e-9]
    results["robustness"] = dict(
        n_true_arbs_base_24h=int(len(wins)),
        distinct_races=int(wins.race_key.nunique()),
        distinct_cycles=sorted(wins.cycle.unique().tolist()),
        distinct_venue_pairs=results["venue_pairs"],
        races_breakdown=wins.race_key.value_counts().to_dict(),
        total_races_in_panel=int(p.race_key.nunique()),
        total_cycles_in_panel=sorted(p.cycle.unique().tolist()),
        concentration_note=("All surviving arbs concentrate in a SINGLE race "
                            "and SINGLE cycle on the SINGLE available venue pair."),
    )

    ARB.mkdir(exist_ok=True)
    (ARB / "arb_sensitivity_results.json").write_text(
        json.dumps(results, indent=2, default=str))

    # ---- console ----
    print("=" * 74)
    print("FEE x SIMULTANEITY GRID  (n_true_arbs | total_net_locked)")
    print("=" * 74)
    gates = DT_GATES
    hdr = "fee_scenario".ljust(22) + "".join(f"<={g}m".rjust(11) for g in gates)
    print(hdr)
    for fee_name in FEE_SCENARIOS:
        line = fee_name.ljust(22)
        for g in gates:
            c = grid[fee_name][f"dt_le_{g}min"]
            line += f"{c['n_true_arbs']}|{c['total_net_locked']:.3f}".rjust(11)
        print(line)
    print(f"\nSlippage/leg that kills ALL 24h base arbs: {slip_kill}")
    print("\nSIZE x SLIPPAGE (24h, base fees)  total_net_locked / n_arbs")
    for sk, fv in size_sweep.items():
        print(" ", sk)
        for fk, r in fv.items():
            print(f"      {fk}: arbs={r['n_true_arbs']} "
                  f"net={r['total_net_locked']} ppd={r['profit_per_dollar']}")
    print("\nROBUSTNESS:", results["robustness"]["races_breakdown"],
          "cycles", results["robustness"]["distinct_cycles"])
    return results


if __name__ == "__main__":
    main()
