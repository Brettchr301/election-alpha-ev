"""
onchain_ofi_kalshi -- order-flow-imbalance tilt on the REAL Kalshi per-fill tape.

Same idea as onchain_ofi (bet the side a trailing signed-flow imbalance points to,
held to resolution) but on the newly-acquired Kalshi fills (152 settled political
markets, real two-sided book). signed_yes_flow is carried on every fill
(taker_side=='yes' -> +count, =='no' -> -count). Fills are bucketed into BAR_MIN
bars per market; at each bar close, if trailing OFI clears the dead-zone, take the
indicated side at the bar-close yes price. Held to the ground-truth resolution.

The execution-LAG re-price (now engaged on the real Kalshi intraday quote book)
fills you at the NEXT real quote within lag_min minutes, not the bar-close quote
-- so the dart pays a realistic late fill.

TAKER variant pays the Kalshi parabolic taker fee. The MAKER variant
(onchain_ofi_kalshi_maker) routes to a zero-fee model (passive-fill upper bound).
Own-clusters by (market, UTC-day) -- the real independence block on this tape.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Strategy, validate_trades, empty_trades, TRADE_COLUMNS
from ..data import DartData
from ._intraday_util import _tid

BAR_MIN = 60
TRAIL_BARS = 1
THRESH = 200.0       # |OFI| dead-zone in contracts (Kalshi 'count' units)


def _build_bars(fills: pd.DataFrame) -> pd.DataFrame:
    f = fills.copy()
    if "pre_resolution" in f.columns:
        f = f[f["pre_resolution"].astype(bool)]
    f = f.dropna(subset=["yes_close", "ts", "signed_yes_flow"])
    if f.empty:
        return pd.DataFrame()
    out = []
    for mu, g in f.groupby("market_uid"):
        g = g.sort_values("ts").set_index("ts")
        res = int(g["resolved_outcome"].dropna().iloc[-1])
        cluster = str(g["race_cluster"].iloc[0])
        bars = g.resample(f"{BAR_MIN}min").agg(
            ofi_bar=("signed_yes_flow", "sum"),
            yes_close=("yes_close", "last"),
            n=("yes_close", "size"),
        )
        bars = bars[bars["n"] > 0].dropna(subset=["yes_close"]).copy()
        if bars.empty:
            continue
        bars["ofi"] = bars["ofi_bar"].rolling(TRAIL_BARS, min_periods=1).sum()
        bars["market_uid"] = str(mu)
        bars["resolved_outcome"] = res
        bars = bars.reset_index().rename(columns={"ts": "entry_as_of"})
        bars["mkt_day_cluster"] = (bars["market_uid"] + "|" +
                                   bars["entry_as_of"].dt.strftime("%Y-%m-%d"))
        out.append(bars)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


class OnchainOFIKalshi(Strategy):
    name = "onchain_ofi_kalshi"
    description = ("OFI tilt on REAL Kalshi fills: bet the side a trailing signed "
                   "taker-flow imbalance points to; held to resolution. TAKER "
                   "variant (Kalshi parabolic taker fee). Lag re-price engaged.")
    requires_real_money = True
    pays_taker_fee = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        if split == "holdout":
            return empty_trades()
        bars = _build_bars(data.kalshi_fills)
        if bars.empty:
            return empty_trades()
        pos = bars[bars["ofi"] >= THRESH]
        neg = bars[bars["ofi"] <= -THRESH]

        def _mk(rows, side):
            if rows.empty:
                return empty_trades()
            o = pd.DataFrame({
                "market_uid": rows["market_uid"].astype(str).values,
                "race_cluster": rows["mkt_day_cluster"].values,
                "entry_as_of": rows["entry_as_of"].values,
                "entry_price": rows["yes_close"].astype(float).clip(0, 1).values,
                "side": side,
                "size": 1.0,
                "venue": "kalshi",
                "resolved_outcome": rows["resolved_outcome"].astype(int).values,
                "category": "politics",
            })
            o["trade_id"] = [_tid(self.name, side, mu, ts)
                             for mu, ts in zip(o["market_uid"], o["entry_as_of"])]
            return o

        trades = pd.concat([_mk(pos, "YES"), _mk(neg, "NO")], ignore_index=True)
        if trades.empty:
            return empty_trades()
        if not self.pays_taker_fee:
            trades["venue"] = "manifold"
            trades["is_play_money"] = False
        cols = TRADE_COLUMNS + [c for c in trades.columns if c not in TRADE_COLUMNS]
        return validate_trades(trades[cols])
