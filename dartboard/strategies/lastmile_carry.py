"""
lastmile_carry -- last-mile settlement carry on near-certain political contracts.

Hypothesis under test: a YES contract trading at a high-but-not-1.0 price (e.g.
0.93) some days before it settles still carries a small "last mile" to $1.00 that
the market leaves on the table as compensation for capital lock-up + tail risk.
Buying these near-certain favorites and holding to settlement should harvest that
carry as positive net EV, plus a capital-locked annualized yield.

Rule:
  - Universe: FEE-FREE POLITICS only (fee_free_politics == True, real money).
    This is deliberate: a few-cent carry cannot survive a fee venue's bite, so the
    dart is designed to DIE on fee venues and is only given a fair shot where entry
    is fee-free. In this dataset that universe is PredictIt politics (Manifold is
    play-money and excluded as non-real).
  - Entry window: days_to_resolution in [ENTRY_LO_D, ENTRY_HI_D]. Within that
    window, take the EARLIEST quote (largest days_to_resolution) whose YES price is
    in the near-certain band [BAND_LO, BAND_HI]. One entry per market: you buy YES
    as soon as it becomes near-certain inside the window.
  - Hold to resolution (the harness settles YES->$1 if it wins else $0).

Reported alongside the harness's net EV/trade and cluster-robust CI:
  - capital-locked simple yield = net_pnl / price_paid (return on dollars at risk),
  - annualized yield = (1 + per-contract simple yield) ** (365 / mean_hold_days) - 1,
    using the mean days_to_resolution at entry as the hold period.

HONESTY NOTE (measured, not assumed): in the on-hand data the fee-free politics
universe with near-certain quotes is *extremely* sparse (a handful of markets /
clusters). The harness will therefore report a tiny n with a CI that spans 0 -- a
NULL / underpowered result. PredictIt's settlement fees (10% on profit + 5% on the
withdrawn payout) also eat almost the entire few-cent carry even on a win. This
dart is expected to read NULL, and saying so is the point.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

# near-certain band (BUY YES when the favorite is already very likely but < 1.0)
BAND_LO, BAND_HI = 0.90, 0.985
# entry window in days before resolution ("some days before resolution")
ENTRY_LO_D, ENTRY_HI_D = 1.0, 30.0


class LastMileCarry(Strategy):
    name = "lastmile_carry"
    description = ("BUY YES on near-certain fee-free political contracts "
                   "(price in [0.90,0.985]) within 1-30d of resolution, hold to "
                   "settle; harvest the last-mile carry. Dies on fee venues.")

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        # NEVER read the holdout unless the runner explicitly passed it.
        df = data.for_split(split).dropna(subset=["days_to_resolution"]).copy()
        if df.empty:
            return empty_trades()

        # fee-free politics, real money only (Manifold play-money excluded).
        df = df[df["fee_free_politics"].astype(bool)
                & ~df["is_play_money"].astype(bool)].copy()
        if df.empty:
            return empty_trades()

        # entry window: some days before resolution.
        df = df[(df["days_to_resolution"] >= ENTRY_LO_D)
                & (df["days_to_resolution"] <= ENTRY_HI_D)]
        # near-certain band.
        df = df[(df["yes_price"] >= BAND_LO) & (df["yes_price"] <= BAND_HI)].copy()
        if df.empty:
            return empty_trades()

        # one entry per market: the EARLIEST qualifying quote (enter as soon as it
        # becomes near-certain inside the window = the largest days_to_resolution).
        df = df.sort_values(["canonical_market_uid", "days_to_resolution"],
                            ascending=[True, False])
        first = df.groupby("canonical_market_uid", as_index=False).first()
        if first.empty:
            return empty_trades()

        return trades_from_panel(first, side="YES", size=1.0, strat_name=self.name)
