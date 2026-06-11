"""
onchain_ofi_pm_real -- order-flow-imbalance tilt on the REAL Polymarket per-fill
tape (pm_trades_sample, FEE-FREE venue).

Same OFI methodology as onchain_ofi_kalshi but on the Polymarket fills. PM is the
fee-free venue (routed to the zero-fee fee model). Only markets whose YES outcome
is known (~25.6%, those in the on-chain tape) are tradeable. signed_yes_flow is
carried per fill (BUY Yes / SELL No -> +size; SELL Yes / BUY No -> -size). Bars,
trailing OFI dead-zone, bet the indicated side at bar close, held to resolution.
Own-clusters by (market, UTC-day).

TAKER vs MAKER is moot on a fee-free venue, so a single variant is reported; the
lag re-price (engaged on the PM on-chain quote book) still applies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Strategy, validate_trades, empty_trades, TRADE_COLUMNS
from ..data import DartData
from ._intraday_util import _tid

BAR_MIN = 60
TRAIL_BARS = 1
THRESH = 200.0       # |OFI| dead-zone (PM size units, shares)


def _build_bars(fills: pd.DataFrame) -> pd.DataFrame:
    f = fills.copy()
    f = f[f["resolved_outcome"].notna()]
    f = f.dropna(subset=["yes_price", "ts", "signed_yes_flow"])
    if f.empty:
        return pd.DataFrame()
    out = []
    for mu, g in f.groupby("market_uid"):
        g = g.sort_values("ts").set_index("ts")
        res = int(g["resolved_outcome"].dropna().iloc[-1])
        bars = g.resample(f"{BAR_MIN}min").agg(
            ofi_bar=("signed_yes_flow", "sum"),
            yes_close=("yes_price", "last"),
            n=("yes_price", "size"),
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


class OnchainOFIPMReal(Strategy):
    name = "onchain_ofi_pm_real"
    description = ("OFI tilt on REAL Polymarket fills (fee-FREE): bet the side a "
                   "trailing signed-flow imbalance points to; held to resolution. "
                   "Resolved-only subset. Lag re-price engaged.")
    requires_real_money = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        if split == "holdout":
            return empty_trades()
        bars = _build_bars(data.pm_fills)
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
                "venue": "manifold",   # PM fee-free -> zero-fee fee model
                "is_play_money": False,
                "resolved_outcome": rows["resolved_outcome"].astype(int).values,
                "category": "politics",
            })
            o["trade_id"] = [_tid(self.name, side, mu, ts)
                             for mu, ts in zip(o["market_uid"], o["entry_as_of"])]
            return o

        trades = pd.concat([_mk(pos, "YES"), _mk(neg, "NO")], ignore_index=True)
        if trades.empty:
            return empty_trades()
        cols = TRADE_COLUMNS + [c for c in trades.columns if c not in TRADE_COLUMNS]
        return validate_trades(trades[cols])
