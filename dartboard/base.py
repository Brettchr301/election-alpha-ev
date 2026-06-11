"""
base.py -- Strategy interface every dart implements.

A "dart" subclasses `Strategy` and implements generate_trades(data, split).
It returns a TRADES frame with the canonical columns below. The harness then
scores that frame uniformly (fees, slippage, lag, cluster-robust CI, placebo).

CANONICAL TRADES SCHEMA (one row per intended trade):
  trade_id          : unique str id for the trade
  market_uid        : canonical_market_uid of the market traded
  race_cluster      : the holdout cluster (== race_key); REQUIRED for cluster
                      -robust CI and placebo. Never omit.
  entry_as_of       : timestamp of the quote acted on (decision time)
  entry_price       : YES price observed at entry, in [0,1]
  side              : 'YES' or 'NO' (the side being BOUGHT)
  size              : number of contracts/shares (>0). Use 1.0 for flat-unit.
  venue             : fee-model venue name ('polymarket'|'predictit'|
                      'kalshi'|'manifold') -- use data.platform_to_venue / the
                      panel's `venue` column.
  resolved_outcome  : the market's resolved YES label (0/1). REQUIRED so the
                      harness can settle to $0/$1 and run the placebo.

Optional columns a dart MAY add (used if present):
  category          : Polymarket fee category (default 'politics')
  is_play_money     : bool; play-money trades are flagged & excluded from real EV
  fee_free_politics : bool passthrough from the panel
  cycle             : election cycle (for walk-forward / stratified reporting)

HELPERS provided:
  to_trade_yes / to_trade_no : build a canonical row from a panel row.
  trades_from_panel          : vectorized builder given a side rule.
"""
from __future__ import annotations

import abc
import hashlib
from typing import Iterable

import numpy as np
import pandas as pd

from .data import DartData

TRADE_COLUMNS = [
    "trade_id", "market_uid", "race_cluster", "entry_as_of", "entry_price",
    "side", "size", "venue", "resolved_outcome",
]


def _tid(*parts) -> str:
    s = "|".join(str(p) for p in parts)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADE_COLUMNS)


def trades_from_panel(
    rows: pd.DataFrame,
    side: str | pd.Series,
    size: float | pd.Series = 1.0,
    strat_name: str = "dart",
) -> pd.DataFrame:
    """Build a canonical trades frame from selected panel rows.

    rows : subset of DartData.panel (must carry canonical_market_uid, race_cluster,
           as_of, yes_price, venue, yes_label; optionally cycle/category/flags).
    side : 'YES'/'NO' constant or a per-row Series aligned to rows.index.
    size : constant or per-row Series.
    """
    if rows.empty:
        return empty_trades()
    n = len(rows)
    side_ser = pd.Series([side] * n, index=rows.index) if isinstance(side, str) else side.reindex(rows.index)
    size_ser = pd.Series([size] * n, index=rows.index) if np.isscalar(size) else size.reindex(rows.index)

    out = pd.DataFrame({
        "market_uid": rows["canonical_market_uid"].values,
        "race_cluster": rows["race_cluster"].values,
        "entry_as_of": rows["as_of"].values,
        "entry_price": rows["yes_price"].astype(float).values,
        "side": side_ser.values,
        "size": size_ser.astype(float).values,
        "venue": rows["venue"].values,
        "resolved_outcome": rows["yes_label"].astype(int).values,
    })
    # optional passthroughs
    for opt in ("cycle", "category", "is_play_money", "fee_free_politics"):
        if opt in rows.columns:
            out[opt] = rows[opt].values
    out["trade_id"] = [
        _tid(strat_name, mu, ao) for mu, ao in zip(out["market_uid"], out["entry_as_of"])
    ]
    # canonical column order first, extras after
    cols = TRADE_COLUMNS + [c for c in out.columns if c not in TRADE_COLUMNS]
    return out[cols]


def validate_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Assert the canonical schema and basic sanity; return the frame unchanged."""
    missing = [c for c in TRADE_COLUMNS if c not in trades.columns]
    if missing:
        raise ValueError(f"trades missing required columns: {missing}")
    if trades.empty:
        return trades
    if not trades["side"].isin(["YES", "NO"]).all():
        bad = sorted(set(trades["side"]) - {"YES", "NO"})
        raise ValueError(f"side must be YES/NO; saw {bad}")
    p = trades["entry_price"].astype(float)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("entry_price out of [0,1]")
    if not trades["resolved_outcome"].isin([0, 1]).all():
        raise ValueError("resolved_outcome must be 0/1")
    if (trades["size"].astype(float) <= 0).any():
        raise ValueError("size must be > 0")
    if trades["race_cluster"].isna().any():
        raise ValueError("race_cluster required on every trade (cluster-robust CI)")
    return trades


class Strategy(abc.ABC):
    """Base class for a dart.

    Subclass and implement generate_trades. Set a unique `name`. Optionally set
    `requires_real_money = True` (default) to have the harness drop play-money
    trades before scoring real EV.
    """
    name: str = "unnamed_dart"
    description: str = ""
    requires_real_money: bool = True

    @abc.abstractmethod
    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        """Return a canonical trades frame (see TRADE_COLUMNS) for `split`.
        MUST only read data.for_split(split)/at_horizon(split,...) etc. -- never
        the holdout unless split=='holdout' is explicitly requested by the runner.
        """
        raise NotImplementedError

    # convenience: produce + validate (+ optionally drop play money)
    def trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        t = self.generate_trades(data, split=split)
        t = validate_trades(t)
        if self.requires_real_money and "is_play_money" in t.columns:
            t = t[~t["is_play_money"].astype(bool)].copy()
        return t.reset_index(drop=True)
