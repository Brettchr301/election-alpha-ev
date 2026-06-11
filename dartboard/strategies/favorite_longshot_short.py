"""
favorite_longshot_short -- the LONGSHOT-SHORT leg of the FL bias IN ISOLATION,
on the REAL Kalshi intraday tape (fee-APPLIED).

Only the fade-the-longshot leg: BUY NO when yes_price in [0.03,0.20]. This is the
half of the FL trade that the literature says carries most of the bias (longshots
are over-priced). Isolating it lets us see whether the longshot-short alone
survives the hardened gate, separate from the favorite-back leg. Kalshi 152
settled markets, fee-applied, last pre-resolution quote, held to resolution.
"""
from __future__ import annotations

from ..base import Strategy, empty_trades
from ..data import DartData
from ._intraday_util import kalshi_entry_snapshot, build_trades

DOG_LO, DOG_HI = 0.03, 0.20


class FavoriteLongshotShort(Strategy):
    name = "favorite_longshot_short"
    description = ("Longshot-SHORT leg in isolation on REAL Kalshi fills: BUY NO "
                   "when yes_price in [0.03,0.20] at last pre-resolution quote; "
                   "hold to settle. Fee-applied.")
    requires_real_money = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> "object":
        if split == "holdout":
            return empty_trades()
        snap = kalshi_entry_snapshot(data, source="fills")
        if snap.empty:
            return empty_trades()
        dog = snap[(snap["yes_price"] >= DOG_LO) & (snap["yes_price"] <= DOG_HI)]
        if dog.empty:
            return empty_trades()
        return build_trades(dog, "NO", self.name)
