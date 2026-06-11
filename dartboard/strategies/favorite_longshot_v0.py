"""
favorite_longshot_v0 -- favorite-longshot bias probe (fee-free politics only).

Hypothesis under test: prediction markets exhibit a favorite-longshot bias --
extreme favorites are UNDER-priced (win more often than their price implies) and
extreme longshots are OVER-priced (win less often). If true, buying deep
favorites and FADING deep longshots earns positive net EV.

Rule (at T-7, fee-free politics venues only so fees can't mask the effect):
  - YES price in [0.80, 0.97]      -> buy YES  (back the favorite)
  - YES price in [0.03, 0.20]      -> buy NO   (fade the longshot)
  Hold to resolution. fee_free_politics == True only (e.g. PredictIt entry).

This is a v0 dart: a directional bias probe, NOT a tuned strategy. It exists to
prove the harness scores a non-trivial dart end-to-end and to see whether the
bias survives the cluster-robust CI + placebo on DISCOVERY.
"""
from __future__ import annotations

import pandas as pd

from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

HORIZON_DAYS = 7
FAV_LO, FAV_HI = 0.80, 0.97
DOG_LO, DOG_HI = 0.03, 0.20


class FavoriteLongshotV0(Strategy):
    name = "favorite_longshot_v0"
    description = ("Buy YES in [0.80,0.97], buy NO when yes_price in "
                   "[0.03,0.20], at T-7, fee-free politics only.")

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        snap = data.at_horizon(split, HORIZON_DAYS)
        if snap.empty:
            return empty_trades()
        snap = snap[snap["fee_free_politics"].astype(bool) &
                    ~snap["is_play_money"].astype(bool)].copy()
        if snap.empty:
            return empty_trades()

        fav = snap[(snap["yes_price"] >= FAV_LO) & (snap["yes_price"] <= FAV_HI)].copy()
        dog = snap[(snap["yes_price"] >= DOG_LO) & (snap["yes_price"] <= DOG_HI)].copy()

        parts = []
        if not fav.empty:
            parts.append(trades_from_panel(fav, side="YES", size=1.0, strat_name=self.name))
        if not dog.empty:
            parts.append(trades_from_panel(dog, side="NO", size=1.0, strat_name=self.name))
        if not parts:
            return empty_trades()
        return pd.concat(parts, ignore_index=True)
