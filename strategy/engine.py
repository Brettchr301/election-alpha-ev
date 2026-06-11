"""
engine.py -- Holding-period DIRECTIONAL backtest engine for resolved election
prediction markets.

Mission (see PREREGISTRATION_STRAT.md / config/strat_grid.json, both FROZEN):
    Find a systematic directional strategy (entry signal + exit rule + holding
    period + sizing) with REAL, fee-surviving, OUT-OF-SAMPLE,
    data-snooping-CORRECTED positive risk-adjusted EV -- or prove none exists.
    NOT arbitrage; NOT beat-the-closing-line. Tests whether PRICE-PATH PATTERNS
    over a holding period are exploitable.

What this file provides
-----------------------
1. Data loader + per-market price-path builder + walk-forward cycle assignment.
2. Six pre-registered strategy families (F1..F6) as pure signal generators that
   emit (entry_idx, exit_idx, side) per market using ONLY as_of<=t information.
   F6 is CONDITIONAL on derivable event dates (dropped here -> N=512; see below).
3. A trade simulator that:
     - enters at the REAL entry price, exits at the rule's REAL price
       (fixed-H-later / target / stop / resolution settlement),
     - applies fees.py on BOTH entry and exit (per venue),
     - accounts for capital lockup by ANNUALIZING net return over holding days,
     - records full per-trade PnL.
4. Walk-forward driver (train cycles -> evaluate held-out cycle), per-strategy
   metrics {EV/bet net, total return, Sharpe, max DD, win rate, mean holding
   days, n trades, per-cycle breakdown}.
5. A no-skill CONTROL harness: random / always-flat strategy must net ~0, and a
   placebo (outcome shuffled within race_group_id) must collapse every family's
   EV to ~0. `verify_controls()` RUNS these and prints the numbers.

INTEGRITY (enforced in code):
    * `outcome` is used ONLY for settlement PnL (and only when an exit lands on
      resolution). It NEVER enters a signal, threshold, or parameter choice.
    * No look-ahead: every signal at as_of t uses only rows with as_of <= t.
      Exits at as_of t' use the price at t' (which is realized by then).
    * frac-Kelly edge is estimated on TRAIN cycles only.

Author: election-alpha-ev / strategy stage, 2026-06-05.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

# --- import the FROZEN per-venue fee model ---------------------------------
HIST_DIR = Path(r"./historical")
sys.path.insert(0, str(HIST_DIR))
import fees as feemod  # noqa: E402

PANEL_PATH = HIST_DIR / "resolved_markets_expanded.parquet"

# Walk-forward cycles (frozen).
CYCLES = [2018, 2020, 2022, 2024]
OFF_YEAR_TO_CYCLE = {2019: 2018, 2021: 2020, 2023: 2022, 2025: 2024}
TRAIN_TEST_SPLITS = [
    {"train": [2018], "test": 2020},
    {"train": [2018, 2020], "test": 2022},
    {"train": [2018, 2020, 2022], "test": 2024},
]

KELLY_CAP = 0.25  # quarter-Kelly
DAYS_PER_YEAR = 365.0
MIN_HOLD_DAYS = 1.0 / 24.0  # floor so same-day exits don't blow up annualization


# ===========================================================================
# 1. DATA
# ===========================================================================

@dataclass
class Market:
    """One market's sorted daily price path + static metadata + outcome."""
    market_uid: str
    platform: str          # 'polymarket' | 'predictit' -> fees.py venue
    office: str
    state: object
    level: str
    race_group_id: str
    cycle: int             # walk-forward cycle bucket (2018/2020/2022/2024)
    as_of: np.ndarray      # datetime64[ns], sorted ascending, unique-day
    days: np.ndarray       # float days since first as_of (for holding math)
    price: np.ndarray      # YES price in [0,1] aligned to as_of
    outcome: float         # 0.0 / 1.0 realized (settlement ONLY)
    election_date: object  # pd.Timestamp or NaT
    resolution_date: object
    res_day: float         # days-offset of resolution_date relative to as_of[0]
    elec_day: float        # days-offset of election_date relative to as_of[0]


def _cycle_for_year(y: float) -> Optional[int]:
    if pd.isna(y):
        return None
    y = int(y)
    if y in CYCLES:
        return y
    if y in OFF_YEAR_TO_CYCLE:
        return OFF_YEAR_TO_CYCLE[y]
    return None


def assign_cycle(election_date, as_of_first) -> Optional[int]:
    """Cycle bucket by election_date year if present, else by as_of year.

    Off-years bucket to the nearest preceding even cycle so nothing leaks
    forward. 2026 (and anything not mapping into 2018..2024) is excluded.
    """
    y = None
    if not pd.isna(election_date):
        y = election_date.year
    else:
        y = as_of_first.year
    return _cycle_for_year(y)


def load_markets(
    panel_path: Path = PANEL_PATH,
    min_quotes: int = 3,
) -> list[Market]:
    """Load the panel, build per-market price paths, assign walk-forward cycles.

    Excludes markets that don't map into a 2018..2024 cycle (e.g. 2026), and
    markets with fewer than `min_quotes` daily observations (need a path).
    """
    df = pd.read_parquet(panel_path)
    # real-money only (already filtered in the panel, but be explicit)
    df = df[~df["is_play_money"].astype(bool)].copy()
    df = df[df["platform"].isin(("polymarket", "predictit"))].copy()
    # need a clean 0/1 outcome and a valid price
    df = df[df["outcome"].isin((0.0, 1.0))]
    df = df[(df["price"] >= 0.0) & (df["price"] <= 1.0)]

    out: list[Market] = []
    for uid, g in df.groupby("market_uid", sort=False):
        g = g.sort_values("as_of")
        # collapse to one row per day (keep last quote of the day)
        g = g.drop_duplicates(subset=["as_of"], keep="last")
        if len(g) < min_quotes:
            continue
        as_of = g["as_of"].to_numpy()
        t0 = g["as_of"].iloc[0]
        days = (g["as_of"] - t0).dt.total_seconds().to_numpy() / 86400.0
        price = g["price"].to_numpy(dtype=float)
        outcome = float(g["outcome"].iloc[0])
        ed = g["election_date"].iloc[0]
        rd = g["resolution_date"].iloc[0]
        cyc = assign_cycle(ed, t0)
        if cyc is None:
            continue
        res_day = (
            (rd - t0).total_seconds() / 86400.0 if not pd.isna(rd) else np.nan
        )
        elec_day = (
            (ed - t0).total_seconds() / 86400.0 if not pd.isna(ed) else np.nan
        )
        out.append(
            Market(
                market_uid=uid,
                platform=g["platform"].iloc[0],
                office=g["office"].iloc[0],
                state=g["state"].iloc[0],
                level=g["level"].iloc[0],
                race_group_id=g["race_group_id"].iloc[0],
                cycle=cyc,
                as_of=as_of,
                days=days,
                price=price,
                outcome=outcome,
                election_date=ed,
                resolution_date=rd,
                res_day=res_day,
                elec_day=elec_day,
            )
        )
    return out


# ===========================================================================
# 2. SIGNALS  (each family -> list of Signal per market)
# ===========================================================================
# A Signal says: enter at index i_entry on `side`, plan to exit per a rule that
# resolves to an index i_exit (or settlement). Sides:
#   'long'  -> buy the YES contract at price p; pays 1 if outcome==1.
#   'short' -> buy the COMPLEMENT (NO) at price (1-p); pays 1 if outcome==0.
# We trade the contract literally available; "short longshot" == buy complement.

@dataclass
class Signal:
    i_entry: int
    side: str               # 'long' | 'short'
    exit_kind: str          # 'resolution' | 'fixed_H' | 'reversal' | 'partial' | 'inner_Tk'
    exit_param: float = 0.0  # H days, or T-k day target, or revert fraction
    # pre_level used by mean-reversion partial-revert exits
    pre_level: float = np.nan


def _idx_at_or_after_day(m: Market, target_day: float, start: int = 0) -> Optional[int]:
    """First index with days >= target_day (>= start). None if past the path."""
    j = np.searchsorted(m.days[start:], target_day, side="left")
    j = j + start
    if j >= len(m.days):
        return None
    return int(j)


def _idx_nearest_day(m: Market, target_day: float) -> Optional[int]:
    if len(m.days) == 0:
        return None
    j = int(np.argmin(np.abs(m.days - target_day)))
    return j


# ---- F1 Favorite-longshot -------------------------------------------------
def sig_F1(m: Market, threshold: float, side_kind: str) -> list[Signal]:
    """side_kind in {'long_favorite','short_longshot'}.

    long_favorite: first as_of where price>=threshold -> go long (buy YES).
    short_longshot: first as_of where price<=1-threshold -> buy complement (short).
    Exit: hold to resolution.
    """
    p = m.price
    if side_kind == "long_favorite":
        hits = np.nonzero(p >= threshold)[0]
        side = "long"
    else:  # short_longshot
        hits = np.nonzero(p <= (1.0 - threshold))[0]
        side = "short"
    if len(hits) == 0:
        return []
    i = int(hits[0])
    # must not be the very last point with no settlement reachable; resolution
    # exit always settles, so any entry index is fine.
    return [Signal(i_entry=i, side=side, exit_kind="resolution")]


# ---- F2 Time-to-resolution ------------------------------------------------
def sig_F2(m: Market, entry_T: int, side_kind: str, band: float, exit_kind: str) -> list[Signal]:
    """Needs election_date. Enter at as_of nearest (election_date - entry_T).

    side_kind 'favorite': require price>=band at entry -> long.
    side_kind 'underdog': require price<=1-band -> buy complement (short).
    exit: 'hold_to_resolution' or 'exit_at_inner_Tk' (exit at election_date - T/2,
          a strictly-later, still-pre-resolution inner checkpoint).
    """
    if pd.isna(m.elec_day):
        return []
    target = m.elec_day - entry_T
    i = _idx_nearest_day(m, target)
    if i is None:
        return []
    # only accept if the chosen point is actually at or before election (no
    # look-ahead beyond resolution); and reasonably near the target (within
    # 0.5*entry_T or 7d) so we don't grab a wildly-off point.
    tol = max(7.0, 0.5 * entry_T)
    if abs(m.days[i] - target) > tol:
        return []
    p = m.price[i]
    if side_kind == "favorite":
        if p < band:
            return []
        side = "long"
    else:
        if p > (1.0 - band):
            return []
        side = "short"
    if exit_kind == "hold_to_resolution":
        return [Signal(i_entry=i, side=side, exit_kind="resolution")]
    # inner T-k checkpoint: exit at election_date - entry_T/2 (strictly later).
    inner_day = m.elec_day - (entry_T / 2.0)
    if inner_day <= m.days[i]:
        return []
    return [Signal(i_entry=i, side=side, exit_kind="inner_Tk", exit_param=inner_day)]


# ---- F3 Momentum ----------------------------------------------------------
def sig_F3(m: Market, L: int, mthr: float, H: int, exit_kind: str) -> list[Signal]:
    """First as_of t (with a t-L lookback available) where price[t]-price[t-L]
    crosses +/-m; follow the move. Exit fixed-H or reversal stop.

    One signal per market (first qualifying entry) to keep trades independent
    and avoid overlapping re-entries inflating n.
    """
    days = m.days
    p = m.price
    n = len(p)
    for t in range(n):
        # find index L days before t
        back_day = days[t] - L
        b = np.searchsorted(days, back_day, side="right") - 1
        if b < 0 or days[t] - days[b] < L * 0.5:  # need a real lookback
            continue
        mv = p[t] - p[b]
        if mv >= mthr:
            side = "long"
        elif mv <= -mthr:
            side = "short"
        else:
            continue
        if exit_kind == "fixed_H":
            return [Signal(i_entry=t, side=side, exit_kind="fixed_H", exit_param=H)]
        else:  # reversal_stop: exit when price retraces back through entry, else fixed-H cap
            return [Signal(i_entry=t, side=side, exit_kind="reversal", exit_param=H)]
    return []


# ---- F4 Mean-reversion ----------------------------------------------------
def sig_F4(m: Market, L: int, mthr: float, H: int, exit_kind: str) -> list[Signal]:
    """First t where |price[t]-price[t-L]|>=m; FADE (take opposite side).
    Exit on partial reversion (recover `revert_frac` of the move) or fixed-H.
    """
    days = m.days
    p = m.price
    n = len(p)
    revert_frac = 0.5
    for t in range(n):
        back_day = days[t] - L
        b = np.searchsorted(days, back_day, side="right") - 1
        if b < 0 or days[t] - days[b] < L * 0.5:
            continue
        mv = p[t] - p[b]
        if abs(mv) < mthr:
            continue
        # fade: if price jumped UP, we expect reversion DOWN -> short (buy NO).
        if mv > 0:
            side = "short"
        else:
            side = "long"
        if exit_kind == "fixed_H":
            return [Signal(i_entry=t, side=side, exit_kind="fixed_H", exit_param=H)]
        else:  # partial_revert: exit when price retraces revert_frac toward pre-move
            return [Signal(i_entry=t, side=side, exit_kind="partial",
                           exit_param=H, pre_level=p[b])]
    return []


# ---- F5 Carry / stale -----------------------------------------------------
def sig_F5(m: Market, W: int, eps: float, D: int) -> list[Signal]:
    """Needs resolution_date. First t where price stayed within eps over the
    trailing W days AND days_to_resolution<=D. Take the favored side; hold-to-res.
    """
    if pd.isna(m.res_day):
        return []
    days = m.days
    p = m.price
    n = len(p)
    for t in range(n):
        dtr = m.res_day - days[t]
        if dtr > D or dtr < 0:
            continue
        win_start = days[t] - W
        b = np.searchsorted(days, win_start, side="left")
        if t - b < 1 or days[t] - days[b] < W * 0.5:
            continue
        window = p[b:t + 1]
        if (window.max() - window.min()) > eps:
            continue
        side = "long" if p[t] >= 0.5 else "short"
        return [Signal(i_entry=t, side=side, exit_kind="resolution")]
    return []


# F6 dropped (no derivable event dates) -> not implemented; N=512.


# ===========================================================================
# 3. TRADE SIMULATION  (fees on entry AND exit; annualized)
# ===========================================================================

@dataclass
class Trade:
    market_uid: str
    cycle: int
    office: str
    side: str
    entry_price: float       # price actually paid for the side bought (in [0,1])
    exit_price: float        # price the side is worth at exit (in [0,1])
    size: float              # contracts/shares
    hold_days: float
    settled: bool            # True if exit landed on resolution (outcome used)
    gross_pnl: float         # before fees, USD
    fee: float               # total entry+exit (or predictit profit/withdrawal) USD
    net_pnl: float           # after fees, USD
    notional: float          # capital deployed at entry, USD
    ret: float               # net_pnl / notional (period return)
    ann_ret: float           # annualized return (capital lockup)


def _side_price(price_yes: float, side: str) -> float:
    """Price of the contract actually bought, given the YES price and side."""
    return price_yes if side == "long" else (1.0 - price_yes)


def _exit_value(m: Market, sig: Signal, i_exit: Optional[int], side: str) -> tuple[float, bool, float]:
    """Return (exit_side_price, settled, hold_days_endpoint).

    If i_exit is None -> hold to resolution: the side is worth its settlement
    value (1.0 if the side won, 0.0 if it lost), and we use res_day (or last
    as_of) as the exit time. settled=True.
    Else exit at i_exit's market price for the side. settled=False.
    """
    if i_exit is None:
        # settlement: long wins iff outcome==1; short wins iff outcome==0.
        won = (m.outcome == 1.0) if side == "long" else (m.outcome == 0.0)
        exit_px = 1.0 if won else 0.0
        end_day = m.res_day if not pd.isna(m.res_day) else m.days[-1]
        return exit_px, True, end_day
    else:
        exit_px = _side_price(m.price[i_exit], side)
        return exit_px, False, m.days[i_exit]


def resolve_exit_index(m: Market, sig: Signal) -> Optional[int]:
    """Map a Signal's exit rule to a concrete exit index, or None for settlement.

    'resolution' -> None (settlement).
    'fixed_H'    -> first as_of >= entry_day + H; if none, settle at resolution.
    'inner_Tk'   -> first as_of >= exit_param day; if none, settle.
    'reversal'   -> first index after entry where the side's price retraces back
                    to/through the entry side-price (a loss-cut / take), capped at
                    entry_day + H; if neither triggers, settle.
    'partial'    -> first index after entry where YES price reverts exit_param
                    (revert_frac) of the move toward pre_level, capped at H; else settle.
    """
    i0 = sig.i_entry
    days = m.days
    entry_day = days[i0]
    if sig.exit_kind == "resolution":
        return None
    if sig.exit_kind == "fixed_H":
        j = _idx_at_or_after_day(m, entry_day + sig.exit_param, start=i0 + 1)
        return j  # None -> settle
    if sig.exit_kind == "inner_Tk":
        j = _idx_at_or_after_day(m, sig.exit_param, start=i0 + 1)
        return j
    if sig.exit_kind == "reversal":
        entry_side_px = _side_price(m.price[i0], sig.side)
        cap_day = entry_day + sig.exit_param
        for j in range(i0 + 1, len(days)):
            if days[j] > cap_day:
                # hit H cap without reversal -> exit at the H point (use prev j)
                return j
            cur = _side_price(m.price[j], sig.side)
            if cur <= entry_side_px:  # side moved against us back to entry
                return j
        return None  # ran to end -> settle
    if sig.exit_kind == "partial":
        # YES move from pre_level to entry; target = recover revert_frac toward pre
        p_entry = m.price[i0]
        pre = sig.pre_level
        revert_frac = 0.5
        target_yes = p_entry + revert_frac * (pre - p_entry)
        cap_day = entry_day + sig.exit_param
        up = pre < p_entry  # price jumped up -> we faded short -> want price DOWN to target
        for j in range(i0 + 1, len(days)):
            if days[j] > cap_day:
                return j
            py = m.price[j]
            if up and py <= target_yes:
                return j
            if (not up) and py >= target_yes:
                return j
        return None
    raise ValueError(f"unknown exit_kind {sig.exit_kind!r}")


def simulate_trade(m: Market, sig: Signal, size: float = 1.0) -> Optional[Trade]:
    """Enter at the real entry price, exit per the rule, fees on both legs,
    annualize by holding days. Returns a Trade or None if untradeable.
    """
    i0 = sig.i_entry
    entry_yes = m.price[i0]
    entry_px = _side_price(entry_yes, sig.side)
    if entry_px <= 0.0 or entry_px >= 1.0:
        return None  # degenerate (already settled at entry); skip
    i_exit = resolve_exit_index(m, sig)
    exit_px, settled, end_day = _exit_value(m, sig, i_exit, sig.side)
    hold_days = max(end_day - m.days[i0], MIN_HOLD_DAYS)

    notional = entry_px * size
    gross_pnl = (exit_px - entry_px) * size

    venue = m.platform  # 'polymarket' | 'predictit'
    # Fees on BOTH legs via fees.py.
    if venue == "polymarket":
        rt = feemod.round_trip_cost(
            "polymarket", entry_price=entry_px, size=size, exit_price=exit_px,
            role="taker", category="politics", include_gas=True,
        )
        fee = rt.total
    elif venue == "predictit":
        # PredictIt: no per-trade fee; 10% on net profit + 5% on withdrawal.
        # gross_profit is per-position realized profit (>=0 only charged).
        gross_profit = gross_pnl
        # withdraw the proceeds (exit value of the position) when positive.
        proceeds = exit_px * size
        rt = feemod.round_trip_cost(
            "predictit", entry_price=entry_px, size=size, exit_price=exit_px,
            gross_profit=gross_profit, amount_withdrawn=proceeds,
        )
        fee = rt.total
    else:
        return None

    net_pnl = gross_pnl - fee
    ret = net_pnl / notional if notional > 0 else 0.0
    # annualize (capital lockup): (1+ret)^(YEAR/hold) - 1, clipped for sanity.
    frac = DAYS_PER_YEAR / hold_days
    base = 1.0 + ret
    if base <= 0:
        ann_ret = -1.0  # total loss annualizes to -100% floor
    else:
        # cap the exponent so a 1-day +x% doesn't explode numerically
        frac_c = min(frac, DAYS_PER_YEAR)  # >=1 day floor already applied
        ann_ret = base ** frac_c - 1.0
        if not np.isfinite(ann_ret):
            ann_ret = -1.0 if ret < 0 else 10.0
        ann_ret = float(np.clip(ann_ret, -1.0, 10.0))  # cap +1000%/yr

    return Trade(
        market_uid=m.market_uid, cycle=m.cycle, office=m.office, side=sig.side,
        entry_price=entry_px, exit_price=exit_px, size=size, hold_days=hold_days,
        settled=settled, gross_pnl=gross_pnl, fee=fee, net_pnl=net_pnl,
        notional=notional, ret=ret, ann_ret=ann_ret,
    )


# ===========================================================================
# 4. STRATEGY DEFINITION + RUN
# ===========================================================================

@dataclass
class Strategy:
    family: str
    name: str
    sizing: str                  # 'flat' | 'frac_kelly'
    sig_fn: Callable[[Market], list[Signal]]   # market -> signals (params bound)
    params: dict

    def key(self) -> str:
        ps = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.family}|{ps}|{self.sizing}"


def run_strategy(
    strat: Strategy,
    markets: Sequence[Market],
    kelly_edge: Optional[float] = None,
) -> list[Trade]:
    """Produce the per-trade ledger for a strategy over `markets`.

    sizing 'flat' -> size=1. 'frac_kelly' -> size = quarter-Kelly fraction of a
    unit bankroll using `kelly_edge` (estimated on TRAIN only; passed in).
    """
    trades: list[Trade] = []
    for m in markets:
        sigs = strat.sig_fn(m)
        for sig in sigs:
            if strat.sizing == "flat":
                size = 1.0
            else:
                size = _kelly_size(strat, m, sig, kelly_edge)
                if size <= 0:
                    continue
            tr = simulate_trade(m, sig, size=size)
            if tr is not None:
                trades.append(tr)
    return trades


def _kelly_size(strat: Strategy, m: Market, sig: Signal, kelly_edge: Optional[float]) -> float:
    """Quarter-Kelly notional using a train-estimated edge.

    For a binary bet bought at side-price q paying 1: full-Kelly fraction is
    f* = (p_win - q) / (1 - q) where p_win is the (train-estimated) win prob.
    We don't know per-trade p_win, so we use the strategy's TRAIN edge as a
    proxy win-probability uplift over the market-implied q:  p_win = q + edge.
    Capped at quarter-Kelly (0.25). Size in 'units' (so notional ~ q*size).
    """
    if kelly_edge is None or kelly_edge <= 0:
        return 0.0
    q = _side_price(m.price[sig.i_entry], sig.side)
    if q <= 0 or q >= 1:
        return 0.0
    p_win = min(max(q + kelly_edge, 0.0), 0.999)
    f_full = (p_win - q) / (1.0 - q)
    f = max(0.0, min(f_full, 1.0)) * KELLY_CAP
    # express as a size in contracts relative to a 1-unit bankroll: deploy f of
    # bankroll, contracts = f / q.
    return f / q


# ===========================================================================
# 5. METRICS
# ===========================================================================

@dataclass
class Metrics:
    n_trades: int
    ev_per_bet_net: float        # mean net_pnl per bet (USD, per unit notional basis)
    mean_net_ret: float          # mean per-trade period return
    total_return: float          # sum(net_pnl)/sum(notional)
    sharpe_ann: float            # annualized Sharpe on per-trade annualized returns
    max_dd: float                # max drawdown of cumulative net equity
    win_rate: float
    mean_hold_days: float
    cvar5: float                 # 5% CVaR of per-trade net return (avg of worst 5%)
    worst_loss: float            # worst single-trade net return
    left_skew: float             # skew of net returns
    per_cycle: dict              # cycle -> {n, ev_net, mean_ret}

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        return d


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    return float(dd.min())  # most-negative drawdown (USD)


def compute_metrics(trades: Sequence[Trade]) -> Metrics:
    n = len(trades)
    if n == 0:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, {})
    net = np.array([t.net_pnl for t in trades])
    rets = np.array([t.ret for t in trades])
    ann = np.array([t.ann_ret for t in trades])
    notion = np.array([t.notional for t in trades])
    holds = np.array([t.hold_days for t in trades])

    ev_per_bet = float(net.mean())
    mean_ret = float(rets.mean())
    total_return = float(net.sum() / notion.sum()) if notion.sum() > 0 else 0.0

    # Sharpe on annualized per-trade returns (lockup-adjusted, dimensionless).
    sd = ann.std(ddof=1) if n > 1 else 0.0
    sharpe = float(ann.mean() / sd) if sd > 1e-12 else 0.0

    equity = np.cumsum(net)
    max_dd = _max_drawdown(equity)

    win_rate = float((net > 0).mean())
    mean_hold = float(holds.mean())

    # tail on per-trade period returns
    k = max(1, int(math.ceil(0.05 * n)))
    worst = np.sort(rets)[:k]
    cvar5 = float(worst.mean())
    worst_loss = float(rets.min())
    left_skew = float(pd.Series(rets).skew()) if n > 2 else 0.0

    per_cycle: dict = {}
    for c in CYCLES:
        cn = [t for t in trades if t.cycle == c]
        if cn:
            cnet = np.array([t.net_pnl for t in cn])
            cret = np.array([t.ret for t in cn])
            per_cycle[c] = {
                "n": len(cn),
                "ev_net": float(cnet.mean()),
                "mean_ret": float(cret.mean()),
            }
    return Metrics(
        n_trades=n, ev_per_bet_net=ev_per_bet, mean_net_ret=mean_ret,
        total_return=total_return, sharpe_ann=sharpe, max_dd=max_dd,
        win_rate=win_rate, mean_hold_days=mean_hold, cvar5=cvar5,
        worst_loss=worst_loss, left_skew=left_skew, per_cycle=per_cycle,
    )


# ===========================================================================
# 6. STRATEGY GRID  (the FROZEN N=512 universe; F6 dropped)
# ===========================================================================

def build_grid() -> list[Strategy]:
    """Construct every pre-registered strategy combo (F1..F5, F6 dropped)."""
    strats: list[Strategy] = []
    sizings = ["flat", "frac_kelly"]

    # F1: threshold x side x sizing = 8*2*2 = 32
    for thr in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        for side_kind in ["long_favorite", "short_longshot"]:
            for sz in sizings:
                p = {"threshold": thr, "side": side_kind}
                strats.append(Strategy(
                    family="F1", name="favorite_longshot", sizing=sz,
                    sig_fn=(lambda m, thr=thr, sk=side_kind: sig_F1(m, thr, sk)),
                    params=p))

    # F2: entry_T x side x band x exit x sizing = 6*2*3*2*2 = 144
    for eT in [60, 30, 14, 7, 3, 1]:
        for side_kind in ["favorite", "underdog"]:
            for band in [0.55, 0.70, 0.85]:
                for ex in ["hold_to_resolution", "exit_at_inner_Tk"]:
                    for sz in sizings:
                        p = {"entry_T": eT, "side": side_kind, "band": band, "exit": ex}
                        strats.append(Strategy(
                            family="F2", name="time_to_resolution", sizing=sz,
                            sig_fn=(lambda m, eT=eT, sk=side_kind, band=band, ex=ex:
                                    sig_F2(m, eT, sk, band, ex)),
                            params=p))

    # F3: L x m x H x exit x sizing = 4*3*4*2*2 = 192
    for L in [3, 7, 14, 30]:
        for mthr in [0.05, 0.10, 0.20]:
            for H in [3, 7, 14, 30]:
                for ex in ["fixed_H", "reversal_stop"]:
                    for sz in sizings:
                        p = {"L": L, "m": mthr, "H": H, "exit": ex}
                        strats.append(Strategy(
                            family="F3", name="momentum", sizing=sz,
                            sig_fn=(lambda m, L=L, mthr=mthr, H=H, ex=ex:
                                    sig_F3(m, L, mthr, H,
                                           "fixed_H" if ex == "fixed_H" else "reversal_stop")),
                            params=p))

    # F4: L x m x H x exit x sizing = 3*3*3*2*2 = 108
    for L in [1, 3, 7]:
        for mthr in [0.05, 0.10, 0.20]:
            for H in [3, 7, 14]:
                for ex in ["partial_revert", "fixed_H"]:
                    for sz in sizings:
                        p = {"L": L, "m": mthr, "H": H, "exit": ex}
                        strats.append(Strategy(
                            family="F4", name="mean_reversion", sizing=sz,
                            sig_fn=(lambda m, L=L, mthr=mthr, H=H, ex=ex:
                                    sig_F4(m, L, mthr, H,
                                           "fixed_H" if ex == "fixed_H" else "partial_revert")),
                            params=p))

    # F5: W x eps x D x sizing = 3*2*3*2 = 36
    for W in [7, 14, 30]:
        for eps in [0.02, 0.05]:
            for D in [14, 7, 3]:
                for sz in sizings:
                    p = {"W": W, "eps": eps, "D": D}
                    strats.append(Strategy(
                        family="F5", name="carry_stale", sizing=sz,
                        sig_fn=(lambda m, W=W, eps=eps, D=D: sig_F5(m, W, eps, D)),
                        params=p))

    return strats


# ===========================================================================
# 7. WALK-FORWARD  +  KELLY EDGE (train-only)
# ===========================================================================

def estimate_train_edge(strat: Strategy, train_markets: Sequence[Market]) -> float:
    """Edge = mean (p_win_realized - entry_q) on TRAIN trades, FLAT-sized.

    This is the only place train outcomes touch sizing; it is computed on train
    cycles ONLY and never on the held-out cycle. Returns a (clipped) edge>=0.
    """
    flat = Strategy(strat.family, strat.name, "flat", strat.sig_fn, strat.params)
    trs = run_strategy(flat, train_markets)
    if not trs:
        return 0.0
    # realized win = exit_price>entry_price proxy is wrong for settlement; use
    # the realized payoff vs entry: per-trade realized "win prob" proxy is the
    # average gross return relative to the implied. We estimate edge as the mean
    # net return of flat trades on train (a direct, honest train signal of skill).
    edge = float(np.mean([t.ret for t in trs]))
    return max(0.0, min(edge, 0.5))


def walk_forward(
    strats: Sequence[Strategy],
    markets: Sequence[Market],
    verbose: bool = False,
) -> dict:
    """For each split, train (edge) on train cycles, evaluate on the held-out
    test cycle. Returns {strat_key: {test_cycle: Metrics}} plus the pooled
    held-out ledger per strategy (concatenation of each strategy's OOS test
    trades across the three splits -- each test cycle appears exactly once).
    """
    by_cycle = {c: [m for m in markets if m.cycle == c] for c in CYCLES}
    results: dict = {}
    oos_trades: dict = {}  # strat_key -> list[Trade] (held-out only)

    for strat in strats:
        results[strat.key()] = {}
        oos_trades[strat.key()] = []

    for split in TRAIN_TEST_SPLITS:
        train_ms = [m for c in split["train"] for m in by_cycle[c]]
        test_c = split["test"]
        test_ms = by_cycle[test_c]
        for strat in strats:
            edge = None
            if strat.sizing == "frac_kelly":
                edge = estimate_train_edge(strat, train_ms)
            trs = run_strategy(strat, test_ms, kelly_edge=edge)
            results[strat.key()][test_c] = compute_metrics(trs)
            oos_trades[strat.key()].extend(trs)
        if verbose:
            print(f"  [walk-forward] train={split['train']} test={test_c}: "
                  f"{len(test_ms)} markets")
    return {"per_cycle_metrics": results, "oos_trades": oos_trades}


# ===========================================================================
# 8. CONTROLS  (placebo + no-skill) -- MUST collapse to ~0
# ===========================================================================

def shuffle_outcomes_within_group(markets: Sequence[Market], rng: np.random.Generator) -> list[Market]:
    """Return a deep-ish copy of markets with `outcome` permuted WITHIN each
    race_group_id (price paths preserved, price->outcome link destroyed).
    """
    groups: dict = {}
    for m in markets:
        groups.setdefault(m.race_group_id, []).append(m)
    shuffled: list[Market] = []
    for gid, ms in groups.items():
        outs = np.array([m.outcome for m in ms])
        perm = rng.permutation(len(outs))
        for m, o in zip(ms, outs[perm]):
            shuffled.append(_clone_with_outcome(m, float(o)))
    return shuffled


def _clone_with_outcome(m: Market, new_outcome: float) -> Market:
    return Market(
        market_uid=m.market_uid, platform=m.platform, office=m.office,
        state=m.state, level=m.level, race_group_id=m.race_group_id,
        cycle=m.cycle, as_of=m.as_of, days=m.days, price=m.price,
        outcome=new_outcome, election_date=m.election_date,
        resolution_date=m.resolution_date, res_day=m.res_day, elec_day=m.elec_day,
    )


def random_flat_control(markets: Sequence[Market], rng: np.random.Generator,
                        entry_frac: float = 0.5) -> list[Trade]:
    """No-skill control: for a random subset of markets, enter at a random
    interior as_of on a random side and hold to resolution. EV should be ~0
    after fees (actually slightly negative due to fees -- a real no-skill check).
    """
    trades: list[Trade] = []
    for m in markets:
        if rng.random() > entry_frac:
            continue
        if len(m.days) < 2:
            continue
        i = int(rng.integers(0, len(m.days) - 1))
        side = "long" if rng.random() < 0.5 else "short"
        sig = Signal(i_entry=i, side=side, exit_kind="resolution")
        tr = simulate_trade(m, sig, size=1.0)
        if tr is not None:
            trades.append(tr)
    return trades


def family_ev_under_placebo(
    grid: Sequence[Strategy], markets: Sequence[Market],
    n_shuffles: int, rng: np.random.Generator,
) -> dict:
    """For each family, compute the distribution of mean net EV/bet across
    `n_shuffles` outcome-shuffles (flat sizing). Returns family -> {mean, lo, hi}.
    The real (unshuffled) link is destroyed, so EV must straddle 0.
    """
    # one representative flat strategy per family (use the whole family pooled).
    fams = ["F1", "F2", "F3", "F4", "F5"]
    fam_strats = {f: [s for s in grid if s.family == f and s.sizing == "flat"] for f in fams}
    dist: dict = {f: [] for f in fams}
    for _ in range(n_shuffles):
        sm = shuffle_outcomes_within_group(markets, rng)
        for f in fams:
            allnet = []
            for s in fam_strats[f]:
                trs = run_strategy(s, sm)
                allnet.extend(t.net_pnl for t in trs)
            dist[f].append(np.mean(allnet) if allnet else 0.0)
    out: dict = {}
    for f in fams:
        arr = np.array(dist[f])
        out[f] = {
            "mean_ev": float(arr.mean()),
            "ci_lo": float(np.percentile(arr, 2.5)),
            "ci_hi": float(np.percentile(arr, 97.5)),
            "contains_zero": bool(np.percentile(arr, 2.5) <= 0 <= np.percentile(arr, 97.5)),
        }
    return out


def verify_controls(markets: Optional[Sequence[Market]] = None,
                    n_shuffles: int = 200, seed: int = 12345) -> dict:
    """RUN the two required controls and print the numbers.

    (a) No-skill random/always-flat strategy -> mean net EV/bet ~ 0 (<=0 w/ fees).
    (b) Placebo: shuffle outcomes within race_group_id -> every family EV
        collapses to ~0 (95% CI contains 0).
    """
    if markets is None:
        print("[controls] loading markets ...", flush=True)
        markets = load_markets()
    rng = np.random.default_rng(seed)
    grid = build_grid()

    print(f"[controls] {len(markets)} markets, {len(grid)} strategies (N=512 frozen).")

    # (a) no-skill random-flat
    rc = random_flat_control(markets, rng)
    rc_net = np.array([t.net_pnl for t in rc])
    rc_ret = np.array([t.ret for t in rc])
    # bootstrap CI on mean net EV/bet
    boot = np.array([rc_net[rng.integers(0, len(rc_net), len(rc_net))].mean()
                     for _ in range(2000)]) if len(rc_net) else np.array([0.0])
    a = {
        "n_trades": int(len(rc)),
        "mean_net_ev_per_bet": float(rc_net.mean()) if len(rc_net) else 0.0,
        "mean_net_ret": float(rc_ret.mean()) if len(rc_ret) else 0.0,
        "boot_ci_lo": float(np.percentile(boot, 2.5)),
        "boot_ci_hi": float(np.percentile(boot, 97.5)),
        "ci_contains_zero": bool(np.percentile(boot, 2.5) <= 0 <= np.percentile(boot, 97.5)),
    }
    print("\n=== CONTROL (a): no-skill random/always-flat strategy ===")
    print(f"  n_trades            = {a['n_trades']}")
    print(f"  mean NET EV / bet   = {a['mean_net_ev_per_bet']:+.5f} USD")
    print(f"  mean NET return     = {a['mean_net_ret']:+.5f}")
    print(f"  boot 95% CI EV/bet  = [{a['boot_ci_lo']:+.5f}, {a['boot_ci_hi']:+.5f}]")
    print(f"  ~0 (CI contains 0)? : {a['ci_contains_zero']}  "
          f"(fees make a true no-skill EV <= 0)")

    # (b) placebo across families
    print(f"\n=== CONTROL (b): placebo (outcome shuffled within race_group_id, "
          f"{n_shuffles} shuffles) ===")
    pb = family_ev_under_placebo(grid, markets, n_shuffles, rng)
    for f, d in pb.items():
        print(f"  {f}: mean EV/bet={d['mean_ev']:+.5f}  "
              f"95% CI=[{d['ci_lo']:+.5f},{d['ci_hi']:+.5f}]  "
              f"collapses~0? {d['contains_zero']}")
    all_collapse = all(d["contains_zero"] for d in pb.values())
    print(f"\n  ALL families collapse to ~0 under placebo? {all_collapse}")
    if not all_collapse:
        print("  *** WARNING: a family does NOT collapse -> ENGINE MAY LEAK. ***")

    return {"no_skill": a, "placebo": pb, "all_collapse": all_collapse}


if __name__ == "__main__":
    verify_controls()
