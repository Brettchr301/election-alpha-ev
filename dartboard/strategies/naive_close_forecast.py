"""
naive_close_forecast -- SANITY dart that MUST score ~null.

Rule: at T-7 (closest quote to 7 days before resolution), buy YES whenever the
YES price > 0.5. Hold to resolution. Real-money markets only.

This is the canonical "beat-the-line by trusting the favorite" strategy that the
project already proved is a known null: after fees, buying favorites at the line
has ~0 net EV (the price already encodes the favorite's win prob). If this dart
shows a large positive net EV, the harness is leaking. Its placebo null must also
collapse to ~0.
"""
from __future__ import annotations

import pandas as pd

from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

HORIZON_DAYS = 7
THRESHOLD = 0.50


class NaiveCloseForecast(Strategy):
    name = "naive_close_forecast"
    description = "Buy YES at T-7 when yes_price>0.5; hold to resolution."

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        snap = data.at_horizon(split, HORIZON_DAYS)
        if snap.empty:
            return empty_trades()
        snap = snap[~snap["is_play_money"].astype(bool)]
        pick = snap[snap["yes_price"] > THRESHOLD]
        if pick.empty:
            return empty_trades()
        return trades_from_panel(pick, side="YES", size=1.0, strat_name=self.name)
