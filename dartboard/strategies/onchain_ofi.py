"""
onchain_ofi -- Microstructure dart #13/#3: on-chain Order-Flow-Imbalance tilt.

IDEA
----
On Polymarket's per-FILL tape (oc_primary), compute a signed taker order-flow
imbalance (OFI) over a trailing time window per market, and bet in the direction
the imbalance points for the NEXT window. Net buying of YES-exposure (positive
OFI) should -- IF order flow carries information -- predict the YES side winning
more often than the entry price implies. Test BOTH a TAKER variant (pays the
Polymarket parabolic taker fee) and a MAKER variant (no taker fee modeled).

HOW SIGNED FLOW IS BUILT (the tape only has side=='SELL')
--------------------------------------------------------
Every fill in oc_primary is a taker SELL of a specific outcome token:
  outcome=='Yes' : a SELL of the YES token  -> downward pressure on YES price
                   -> signed YES flow = -size_usdc
  outcome=='No'  : a SELL of the NO  token  -> the seller is exiting NO, which is
                   economically YES-positive  -> signed YES flow = +size_usdc
We normalize every fill's price to the YES-token price:
  yes_price = price        if outcome=='Yes'
            = 1 - price     if outcome=='No'

BARS / SIGNAL
-------------
Fills are bucketed into fixed `BAR_MIN`-minute bars per market. For bar t:
  ofi(t)   = sum(signed_yes_flow)        (USDC)
  px(t)    = last yes_price in the bar    (the close = the quote we act on)
The DECISION at the close of bar t: if ofi(t) >= +THRESH_USDC -> buy YES at px(t);
if ofi(t) <= -THRESH_USDC -> buy NO at (1-px(t)); else no trade. (We act at the
bar close on bar-t's own imbalance; the held position settles to RESOLUTION.)

SETTLEMENT & WHY
----------------
The dartboard scorer settles every position to resolution ($1 if the chosen side
won, else $0) after fees+slippage+lag. So this dart tests the falsifiable claim:
"does a trailing taker-flow imbalance pick the eventual winner at a price cheap
enough to beat fees?" The TAKER variant pays the Polymarket taker fee; the MAKER
variant models a passive fill with no taker fee (best case for the signal).

HONESTY / KNOWN CONSTRAINTS (read before trusting any number this prints)
------------------------------------------------------------------------
1. COVERAGE: the on-chain tape on hand covers only the 2024 US presidential
   complex -- 2 race_keys / 3 token-markets (presidential-election-winner-2024
   and who-will-be-inaugurated-as-president). There are effectively ONE-TO-TWO
   independent race outcomes here. Cluster-robust inference by race_key is
   therefore degenerate (n_race_clusters<=2). To give the block bootstrap any
   real blocks at all we cluster by (market, UTC calendar-day): trades inside one
   market-day share microstructure AND the same eventual outcome, so they are the
   natural non-independent block. We REPORT n_clusters honestly; it is the true
   sample size, and it is small.
2. SPLIT: these race_keys are NOT in split.parquet (the canonical race-cluster
   DISCOVERY/HOLDOUT split was never built over the on-chain source). The HOLDOUT
   contains NONE of this tape, so running the whole tape on the discovery split
   cannot leak into holdout. We therefore treat the entire tape as discovery-only
   and refuse to emit anything when split=='holdout'.
3. PLACEBO: the harness placebo permutes the PANEL's yes_label, which this dart
   never reads (it reads the tape's own outcome_won). So the standard placebo
   cannot perturb this dart and its p is uninformative for THIS dart -- a known
   limitation, not a pass. The real leak guard here is (a) entry strictly before
   resolution (pre_resolution==True for all fills) and (b) the small-cluster CI.
4. EXPECTATION: for the TAKER variant this is very likely NULL after the parabolic
   fee. We report the measured numbers either way; a positive point estimate whose
   cluster-robust CI crosses 0 is NOT signal.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from ..base import Strategy, validate_trades, empty_trades, TRADE_COLUMNS, _tid
from ..data import DartData

BAR_MIN = 60          # bar width in minutes
TRAIL_BARS = 1        # trailing window length (bars) for the OFI sum
THRESH_USDC = 500.0   # |OFI| dead-zone: ignore bars with weak net flow
PAYS_TAKER_FEE = True  # set False for the MAKER (passive) variant


def _build_bars(fills: pd.DataFrame) -> pd.DataFrame:
    """Per-market OFI/price bars from the raw fill tape.

    Returns one row per (market_uid, bar) with: race_cluster, entry_as_of (bar
    close ts), yes_close, ofi (trailing-window signed YES flow), resolved_outcome
    (the YES-side resolution for that market), and a (market,day) cluster key.
    """
    f = fills.copy()
    # only pre-resolution fills may ever be acted on (no settlement leakage)
    if "pre_resolution" in f.columns:
        f = f[f["pre_resolution"].astype(bool)]
    f = f.dropna(subset=["price", "size_usdc", "block_ts"])
    if f.empty:
        return pd.DataFrame()

    # normalize to YES-token price + signed YES flow
    is_yes = f["outcome"].astype(str).str.lower().eq("yes")
    f["yes_price"] = np.where(is_yes, f["price"], 1.0 - f["price"]).astype(float)
    f["signed_yes_flow"] = np.where(is_yes, -f["size_usdc"], f["size_usdc"]).astype(float)
    f["dt"] = pd.to_datetime(f["block_ts"], unit="s", utc=True)

    # YES resolution label for the market: outcome_won is per-token; for a Yes-token
    # fill outcome_won is the YES result; for a No-token fill it's the NO result, so
    # flip it to recover the YES label.
    f["yes_label"] = np.where(is_yes, f["outcome_won"], 1 - f["outcome_won"]).astype(int)

    out = []
    for mu, g in f.groupby("market_uid"):
        g = g.sort_values("dt").set_index("dt")
        bars = g.resample(f"{BAR_MIN}min").agg(
            ofi_bar=("signed_yes_flow", "sum"),
            vol=("size_usdc", "sum"),
            yes_close=("yes_price", "last"),
            n=("yes_price", "size"),
            race_cluster=("race_key", "last"),
            yes_label=("yes_label", "last"),
        )
        bars = bars[bars["n"] > 0].dropna(subset=["yes_close"]).copy()
        if bars.empty:
            continue
        # trailing-window OFI = rolling sum over TRAIL_BARS bars (incl. current)
        bars["ofi"] = bars["ofi_bar"].rolling(TRAIL_BARS, min_periods=1).sum()
        bars["market_uid"] = mu
        # per-market constant resolution label (use the modal/last non-null)
        lbl = int(round(g["yes_label"].dropna().mean()))
        bars["resolved_outcome"] = lbl
        bars["race_cluster"] = bars["race_cluster"].ffill().bfill()
        bars = bars.reset_index().rename(columns={"dt": "entry_as_of"})
        # (market, UTC-day) block cluster -- the real independence unit on this tape
        bars["mkt_day_cluster"] = (
            bars["market_uid"].astype(str) + "|" +
            bars["entry_as_of"].dt.strftime("%Y-%m-%d")
        )
        out.append(bars)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


class OnchainOFI(Strategy):
    name = "onchain_ofi"
    description = ("On-chain taker order-flow-imbalance tilt: bet the side a "
                   "trailing signed-flow imbalance points to; held to resolution. "
                   "TAKER variant (pays Polymarket taker fee).")
    requires_real_money = True

    # toggle for the maker variant (see onchain_ofi_maker subclass below)
    pays_taker_fee = PAYS_TAKER_FEE

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        # The on-chain tape is discovery-only (none of it is in the holdout split).
        if split == "holdout":
            return empty_trades()

        fills = data.onchain_fills
        bars = _build_bars(fills)
        if bars.empty:
            return empty_trades()

        # decision rule: act on bars whose trailing OFI clears the dead-zone
        pos = bars[bars["ofi"] >= THRESH_USDC].copy()
        neg = bars[bars["ofi"] <= -THRESH_USDC].copy()

        def _mk(rows: pd.DataFrame, side: str) -> pd.DataFrame:
            if rows.empty:
                return empty_trades()
            o = pd.DataFrame({
                "market_uid": rows["market_uid"].astype(str).values,
                "race_cluster": rows["mkt_day_cluster"].values,  # real block unit
                "entry_as_of": rows["entry_as_of"].values,
                "entry_price": rows["yes_close"].astype(float).clip(0.0, 1.0).values,
                "side": side,
                "size": 1.0,
                "venue": "polymarket",
                "resolved_outcome": rows["resolved_outcome"].astype(int).values,
                "category": "politics",
            })
            o["trade_id"] = [
                _tid(self.name, side, mu, ts)
                for mu, ts in zip(o["market_uid"], o["entry_as_of"])
            ]
            return o

        trades = pd.concat([_mk(pos, "YES"), _mk(neg, "NO")], ignore_index=True)
        if trades.empty:
            return empty_trades()

        # MAKER variant: model a passive fill that pays no taker fee. We approximate
        # "no taker fee" by routing the trade to a zero-fee venue (manifold's fee
        # model is 0) while KEEPING real-money economics (settlement to $0/$1).
        # This is the best-case-for-signal upper bound; the TAKER variant is the
        # tradeable reality on Polymarket.
        if not self.pays_taker_fee:
            trades["venue"] = "manifold"        # fees.py -> 0 fee
            trades["is_play_money"] = False     # keep it in real EV (not dropped)

        cols = TRADE_COLUMNS + [c for c in trades.columns if c not in TRADE_COLUMNS]
        return validate_trades(trades[cols])
