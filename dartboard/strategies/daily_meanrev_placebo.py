"""
daily_meanrev_placebo -- daily negative-serial-correlation mean-reversion FADE.
(Catalog/research dart #10; class = mean-reversion.)

EXPECTED ~NULL. This dart is a BASELINE / placebo-adjacent CONTROL for the
leaderboard, not a candidate edge. Report it as such.

RULE
----
Work on the per-market DAILY price series (last quote of each calendar day).
For each market-day compute the one-day move in LOGIT space:
    dlogit_t = logit(p_t) - logit(p_{t-1})
When |dlogit_t| is LARGE (>= MOVE_THRESH), FADE it -- i.e. bet the move
over-shot and will revert:
    move UP   (dlogit_t > 0)  -> buy NO   (fade the rally)
    move DOWN (dlogit_t < 0)  -> buy YES  (fade the drop)
Real-money markets only. Require a small buffer to resolution (DTR_MIN days)
so the trade isn't entered on the resolution day itself.

WHY THIS IS A CONTROL / EXPECTED NULL
-------------------------------------
The dartboard scorer HOLDS every position to RESOLUTION and settles to the
final 0/1 outcome (there is no intraday "exit next day" settlement -- uniform
scoring is the whole point of the harness). So this dart is really betting that
a large one-day price move was in the WRONG direction relative to the FINAL
outcome. In an efficient, calibrated market a single day's move carries no
information that the resolved-outcome price didn't already encode, so fading it
should earn ~0 net EV after fees, with a cluster-robust CI that spans 0, and the
outcome-relabel placebo null should sit right on top of the true statistic
(no leak, p large). If instead it shows a large positive net EV whose placebo
does NOT collapse, that is a harness/decision leak to investigate -- this dart
doubles as a sanity canary.

It is reported as a BASELINE control: a positive point estimate whose CI
crosses 0 is NOT signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

MOVE_THRESH = 0.75   # |one-day logit move| to call the move "large" (~top 13%)
DTR_MIN = 2.0        # require >= this many days to resolution at entry
_EPS = 1e-4


def _logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(float), _EPS, 1.0 - _EPS)
    return np.log(x / (1.0 - x))


class DailyMeanRevPlacebo(Strategy):
    name = "daily_meanrev_placebo"
    description = ("FADE large one-day logit price moves (mean-reversion); hold "
                   "to resolution. EXPECTED-NULL baseline / placebo control.")
    requires_real_money = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        # NEVER reads holdout unless the runner explicitly passed split='holdout'.
        df = data.for_split(split)
        if df.empty:
            return empty_trades()

        # real-money only (defensive; harness also drops play-money if flagged)
        df = df[~df["is_play_money"].astype(bool)].copy()
        if df.empty:
            return empty_trades()

        # collapse to ONE quote per market per calendar day = last quote of day.
        df["day"] = df["as_of"].dt.floor("D")
        daily = (df.sort_values("as_of")
                   .groupby(["canonical_market_uid", "day"], as_index=False)
                   .last())

        # prior-day price within each market -> one-day logit move.
        daily = daily.sort_values(["canonical_market_uid", "day"])
        daily["prev_price"] = daily.groupby("canonical_market_uid")["yes_price"].shift(1)
        daily = daily.dropna(subset=["prev_price"])
        if daily.empty:
            return empty_trades()
        daily["dlogit"] = _logit(daily["yes_price"].to_numpy()) - \
                          _logit(daily["prev_price"].to_numpy())

        # large move + buffer to resolution (don't enter on resolution day).
        pick = daily[(daily["dlogit"].abs() >= MOVE_THRESH) &
                     (daily["days_to_resolution"] >= DTR_MIN)].copy()
        if pick.empty:
            return empty_trades()

        # FADE: rally (dlogit>0) -> NO ; drop (dlogit<0) -> YES.
        side = np.where(pick["dlogit"] > 0, "NO", "YES")
        side = pd.Series(side, index=pick.index)

        return trades_from_panel(pick, side=side, size=1.0, strat_name=self.name)
