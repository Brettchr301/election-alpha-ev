"""
_intraday_util -- shared helpers for the REAL-intraday dart variants.

These helpers turn the newly-acquired intraday tapes (data.kalshi_candles,
data.kalshi_fills, data.pm_fills) into canonical trades frames. The intraday
venues OWN-CLUSTER by market (race_cluster = '<venue>::<market_ticker>',
split=NaN) so they are DISCOVERY-ONLY by convention and score with HONEST (small)
cluster counts. Every entry is a real pre-resolution quote; settlement is to the
ground-truth resolved_outcome carried on every row.

Entry convention: one entry per market, the LAST pre-resolution quote at or
before a target horizon (so we trade "near close" but strictly before
resolution). For candles we have a real two-sided book (yes_bid/yes_ask); for
fills the per-fill yes_close is used. We never read the resolved_outcome to pick
a side (only the price), so the outcome-relabel placebo can perturb the dart.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ..base import TRADE_COLUMNS, validate_trades, empty_trades


def _tid(*parts) -> str:
    s = "|".join(str(p) for p in parts)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def kalshi_entry_snapshot(data, source: str = "candles",
                          horizon_min_before_close: float = 0.0) -> pd.DataFrame:
    """One row per Kalshi market: the LAST pre-resolution quote.

    source='candles' -> two-sided candle book (10 markets);
    source='fills'   -> per-fill tape (152 settled markets).
    Returns a frame with: market_uid, race_cluster, ts (entry_as_of),
    yes_price, yes_bid, yes_ask (where present), resolved_outcome, venue.
    horizon_min_before_close: if >0, restrict to quotes whose ts is at least this
    many minutes before close_time (avoid the very last tick); we then take the
    last remaining pre-resolution quote.
    """
    if source == "candles":
        df = data.kalshi_candles.copy()
        px_col = "yes_close"
    elif source == "fills":
        df = data.kalshi_fills.copy()
        px_col = "yes_close"
    else:
        raise ValueError(source)
    if df.empty:
        return df
    df = df[df["pre_resolution"].astype(bool)].copy()
    if horizon_min_before_close > 0 and "close_time" in df.columns:
        cutoff = pd.to_datetime(df["close_time"], utc=True) - pd.Timedelta(
            minutes=horizon_min_before_close)
        df = df[df["ts"] <= cutoff]
    if df.empty:
        return df
    df = df.dropna(subset=[px_col, "resolved_outcome"])
    if df.empty:
        return df
    # LAST pre-resolution quote per market
    df = df.sort_values(["market_uid", "ts"])
    last = df.groupby("market_uid", as_index=False).last()
    last["yes_price"] = last[px_col].astype(float).clip(0.0, 1.0)
    last["venue"] = "kalshi"
    return last


def pm_entry_snapshot(data, resolved_only: bool = True) -> pd.DataFrame:
    """One row per Polymarket market: the LAST fill (per-fill tape).

    resolved_only=True keeps only markets whose YES outcome is known (those in
    the on-chain tape, 25.6%). venue='polymarket' but PM is the FEE-FREE venue in
    this study -> caller may route to a zero-fee fee model by setting venue.
    """
    pf = data.pm_fills.copy()
    if pf.empty:
        return pf
    if resolved_only:
        pf = pf[pf["resolved_outcome"].notna()].copy()
    if pf.empty:
        return pf
    pf = pf.sort_values(["market_uid", "ts"])
    last = pf.groupby("market_uid", as_index=False).last()
    last["venue"] = "polymarket"
    return last


def build_trades(rows: pd.DataFrame, side, strat_name: str,
                 venue: str | None = None) -> pd.DataFrame:
    """Canonical trades frame from an intraday snapshot (rows must carry
    market_uid, race_cluster, ts, yes_price, resolved_outcome, venue).

    side: 'YES'/'NO' constant or per-row Series aligned to rows.index.
    venue: override the fee-model venue (e.g. 'manifold' for a fee-free/maker
    upper bound). Trades are category='politics'."""
    if rows is None or rows.empty:
        return empty_trades()
    n = len(rows)
    if isinstance(side, str):
        side_arr = np.array([side] * n)
    else:
        side_arr = np.asarray(side)
    v = venue if venue is not None else rows["venue"].astype(str).values
    out = pd.DataFrame({
        "market_uid": rows["market_uid"].astype(str).values,
        "race_cluster": rows["race_cluster"].astype(str).values,
        "entry_as_of": rows["ts"].values,
        "entry_price": rows["yes_price"].astype(float).clip(0.0, 1.0).values,
        "side": side_arr,
        "size": 1.0,
        "venue": v,
        "resolved_outcome": rows["resolved_outcome"].astype(int).values,
        "category": "politics",
    })
    out["trade_id"] = [
        _tid(strat_name, mu, ao) for mu, ao in zip(out["market_uid"],
                                                   out["entry_as_of"])
    ]
    cols = TRADE_COLUMNS + [c for c in out.columns if c not in TRADE_COLUMNS]
    return validate_trades(out[cols])
