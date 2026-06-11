"""
favorite_longshot -- full favorite-longshot (FL) bias HARVEST on political contracts.

Hypothesis under test (the classic FL bias): prediction markets systematically
UNDER-price deep favorites (they win MORE often than their price implies) and
OVER-price deep longshots (they win LESS often). If real, the harvest is:

  At T-7, on RESOLVED political contracts, bucket by entry YES price into bands:
    - FAVORITE band  YES in [0.80, 0.97]  -> BUY YES  (back the favorite)
    - LONGSHOT band  YES in [0.03, 0.20]  -> BUY NO   (fade the longshot)
  Hold to resolution. Pooled book = both bands.

This is the FULL harvest -- it does NOT restrict to the sparse fee-free PredictIt
subset the way favorite_longshot_v0 did (that v0 only ever found ~3 trades). Here
we trade EVERY real-money political contract in the band, on the venues actually
present in the canonical panel (Polymarket + PredictIt). The harness applies the
correct per-venue fee model in scoring:
  - PredictIt entries are fee-free on entry (fee_free_politics == True); its
    profit/withdrawal fees are charged on wins by score.py.
  - Polymarket politics carries the 0.04 parabolic taker fee -> the REAL fee drag.
NOTE: the canonical v2 panel contains NO Kalshi political contracts (verified:
0 kalshi rows), so the "Kalshi (fee-applied) separately" leg requested by the
task has no data here. The fee-APPLIED real-money venue that IS present is
Polymarket; the side-report `band_book()` below splits the harvest into the
fee-free book (PredictIt) and the fee-applied book (Polymarket) so the
distinction is reported honestly rather than fabricated.

The harness scores the POOLED emitted frame with fee + slippage + lag, a
cluster-robust (by race_cluster) 95% CI, and the outcome-relabel placebo. A
positive point estimate whose CI crosses 0 is NOT signal -- the runner's
`credible` gate (CI excludes 0 AND placebo survives BH) is the verdict.
"""
from __future__ import annotations

import pandas as pd

from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

HORIZON_DAYS = 7
FAV_LO, FAV_HI = 0.80, 0.97   # back the favorite (buy YES)
DOG_LO, DOG_HI = 0.03, 0.20   # fade the longshot (buy NO)


def _select(snap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (favorites, longshots) slices of a one-row-per-market snapshot."""
    fav = snap[(snap["yes_price"] >= FAV_LO) & (snap["yes_price"] <= FAV_HI)].copy()
    dog = snap[(snap["yes_price"] >= DOG_LO) & (snap["yes_price"] <= DOG_HI)].copy()
    return fav, dog


class FavoriteLongshot(Strategy):
    name = "favorite_longshot"
    description = ("Full FL harvest: BUY YES in [0.80,0.97], BUY NO when "
                   "yes_price in [0.03,0.20], at T-7, on all real-money "
                   "political contracts; hold to resolution.")
    requires_real_money = True   # harness drops play-money (Manifold) before EV

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        snap = data.at_horizon(split, HORIZON_DAYS)
        if snap.empty:
            return empty_trades()
        # real-money political contracts only. (Every panel row is political --
        # each carries an `office` -- so no further category filter is needed;
        # the requires_real_money flag drops play-money in Strategy.trades().)
        snap = snap[~snap["is_play_money"].astype(bool)].copy()
        if snap.empty:
            return empty_trades()

        fav, dog = _select(snap)
        parts = []
        if not fav.empty:
            parts.append(trades_from_panel(fav, side="YES", size=1.0,
                                           strat_name=self.name))
        if not dog.empty:
            parts.append(trades_from_panel(dog, side="NO", size=1.0,
                                           strat_name=self.name))
        if not parts:
            return empty_trades()
        return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Side-report helpers (NOT part of the scored decision path; used by the
# accompanying report script to break the pooled book down by band and by
# fee regime, with the harness's own fee+lag-aware scorer).
# ---------------------------------------------------------------------------

def band_books(data: DartData, split: str = "discovery") -> dict:
    """Return labelled trade sub-frames for per-band / per-fee-regime reporting.

    Keys: 'favorites', 'longshots', 'fee_free' (PredictIt entries),
    'fee_applied' (Polymarket entries), 'pooled'. Each value is a canonical
    trades frame ready to hand to score.score_trades().
    """
    strat = FavoriteLongshot()
    snap = data.at_horizon(split, HORIZON_DAYS)
    out: dict[str, pd.DataFrame] = {}
    if snap.empty:
        return {k: empty_trades() for k in
                ("favorites", "longshots", "fee_free", "fee_applied", "pooled")}
    snap = snap[~snap["is_play_money"].astype(bool)].copy()
    fav, dog = _select(snap)
    fav_t = (trades_from_panel(fav, side="YES", size=1.0, strat_name=strat.name)
             if not fav.empty else empty_trades())
    dog_t = (trades_from_panel(dog, side="NO", size=1.0, strat_name=strat.name)
             if not dog.empty else empty_trades())
    pooled = pd.concat([fav_t, dog_t], ignore_index=True) if (len(fav_t) or len(dog_t)) else empty_trades()
    out["favorites"] = fav_t
    out["longshots"] = dog_t
    out["pooled"] = pooled
    if not pooled.empty:
        out["fee_free"] = pooled[pooled["venue"] == "predictit"].copy()
        out["fee_applied"] = pooled[pooled["venue"] == "polymarket"].copy()
    else:
        out["fee_free"] = empty_trades()
        out["fee_applied"] = empty_trades()
    return out
