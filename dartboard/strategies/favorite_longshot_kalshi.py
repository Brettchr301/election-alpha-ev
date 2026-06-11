"""
favorite_longshot_kalshi -- favorite-longshot bias HARVEST on the REAL Kalshi
intraday tape (fee-APPLIED).

Same bands as favorite_longshot (BUY YES on favorites in [0.80,0.97], BUY NO on
longshots in [0.03,0.20]) but priced on the newly-acquired Kalshi per-fill tape
(152 settled political markets, 2024-10 -> 2025-05). Entry = the LAST
pre-resolution quote per market. Kalshi's parabolic taker fee is applied by the
scorer (fee-APPLIED leg). Own-clusters by market (discovery-only). Held to the
ground-truth resolution carried on every fill.
"""
from __future__ import annotations

import pandas as pd

from ..base import Strategy, empty_trades
from ..data import DartData
from ._intraday_util import kalshi_entry_snapshot, build_trades

FAV_LO, FAV_HI = 0.80, 0.97
DOG_LO, DOG_HI = 0.03, 0.20


class FavoriteLongshotKalshi(Strategy):
    name = "favorite_longshot_kalshi"
    description = ("FL harvest on REAL Kalshi intraday fills (152 settled "
                   "political markets), fee-APPLIED: BUY YES [0.80,0.97], BUY NO "
                   "[0.03,0.20] at last pre-resolution quote; hold to settle.")
    requires_real_money = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        if split == "holdout":
            return empty_trades()
        snap = kalshi_entry_snapshot(data, source="fills")
        if snap.empty:
            return empty_trades()
        fav = snap[(snap["yes_price"] >= FAV_LO) & (snap["yes_price"] <= FAV_HI)]
        dog = snap[(snap["yes_price"] >= DOG_LO) & (snap["yes_price"] <= DOG_HI)]
        parts = []
        if not fav.empty:
            parts.append(build_trades(fav, "YES", self.name))
        if not dog.empty:
            parts.append(build_trades(dog, "NO", self.name))
        if not parts:
            return empty_trades()
        return pd.concat(parts, ignore_index=True)
