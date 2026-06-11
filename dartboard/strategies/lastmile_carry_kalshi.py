"""
lastmile_carry_kalshi -- last-mile settlement carry on REAL Kalshi near-certain
contracts (152 settled political markets, fee-APPLIED).

Same hypothesis as lastmile_carry (a YES contract at e.g. 0.93 still carries a
small last-mile to $1.00) but now there is REAL n: the Kalshi tape has 152 settled
political markets with intraday pre-resolution quotes. Rule: BUY YES on the LAST
pre-resolution quote whose yes_price is in the near-certain band [0.90,0.985];
hold to settle. Kalshi's parabolic taker fee is applied (the carry must beat the
fee). Own-clusters by market.

This is the fee-applied venue. The original lastmile_carry was fee-FREE PredictIt
with n=3; here we get a real cluster count to ask whether the carry survives the
hardened gate once fees bite.
"""
from __future__ import annotations

from ..base import Strategy, empty_trades
from ..data import DartData
from ._intraday_util import kalshi_entry_snapshot, build_trades

BAND_LO, BAND_HI = 0.90, 0.985


class LastMileCarryKalshi(Strategy):
    name = "lastmile_carry_kalshi"
    description = ("Last-mile carry on REAL Kalshi near-certain fills: BUY YES "
                   "when last pre-resolution quote in [0.90,0.985]; hold to "
                   "settle. Fee-applied (parabolic taker fee).")
    requires_real_money = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> "object":
        if split == "holdout":
            return empty_trades()
        snap = kalshi_entry_snapshot(data, source="fills")
        if snap.empty:
            return empty_trades()
        band = snap[(snap["yes_price"] >= BAND_LO) & (snap["yes_price"] <= BAND_HI)]
        if band.empty:
            return empty_trades()
        return build_trades(band, "YES", self.name)
