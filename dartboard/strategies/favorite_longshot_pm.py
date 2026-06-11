"""
favorite_longshot_pm -- favorite-longshot bias HARVEST on the REAL Polymarket
per-fill tape (FEE-FREE venue).

Same bands as favorite_longshot, priced on pm_trades_sample (the fee-free venue).
Only markets whose YES outcome is known (those in the on-chain tape, ~25.6%) are
tradeable. Entry = last fill per market; held to resolution. venue routed to
'manifold' in the fee model so NO trading fee is charged (PM is fee-free in this
study). Own-clusters by market (discovery-only).
"""
from __future__ import annotations

import pandas as pd

from ..base import Strategy, empty_trades
from ..data import DartData
from ._intraday_util import pm_entry_snapshot, build_trades

FAV_LO, FAV_HI = 0.80, 0.97
DOG_LO, DOG_HI = 0.03, 0.20


class FavoriteLongshotPM(Strategy):
    name = "favorite_longshot_pm"
    description = ("FL harvest on REAL Polymarket fills (fee-FREE venue): BUY "
                   "YES [0.80,0.97], BUY NO [0.03,0.20] at last fill; hold to "
                   "settle. Resolved-only subset.")
    requires_real_money = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        if split == "holdout":
            return empty_trades()
        snap = pm_entry_snapshot(data, resolved_only=True)
        if snap.empty:
            return empty_trades()
        fav = snap[(snap["yes_price"] >= FAV_LO) & (snap["yes_price"] <= FAV_HI)]
        dog = snap[(snap["yes_price"] >= DOG_LO) & (snap["yes_price"] <= DOG_HI)]
        parts = []
        if not fav.empty:
            parts.append(build_trades(fav, "YES", self.name, venue="manifold"))
        if not dog.empty:
            parts.append(build_trades(dog, "NO", self.name, venue="manifold"))
        if not parts:
            return empty_trades()
        return pd.concat(parts, ignore_index=True)
