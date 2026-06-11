"""
fees.py -- Explicit, documented, reusable per-venue TRANSACTION-COST model
for election prediction-market arbitrage backtesting.

Part 3 of the election-alpha-ev mission. Every arb detector MUST route its
per-leg cost through this module so that fees/gas are applied honestly on
EVERY leg of EVERY trade.

----------------------------------------------------------------------------
DESIGN PRINCIPLES
----------------------------------------------------------------------------
1. CONSERVATIVE: when a venue's schedule is ambiguous or has knobs (rebates,
   subsidies, intermediary fees), we model the WORST plausible cost to the
   taker, so backtested edge is a LOWER bound. We never model a rebate as
   negative cost (rebates are not guaranteed and require maker fills).
2. EXPLICIT: every constant has a cited source and a date in the docstrings
   / comments below. Schedules change; re-verify the SOURCES block.
3. PER-LEG: `per_trade_cost` returns the cost (in USD, or "units of the
   venue's settlement asset") of ONE leg -- buying `size` contracts/shares
   at `price`. `round_trip_cost` covers an open + a close.
4. DIRECTION-AGNOSTIC PRICE: the parabolic fee curves are symmetric in
   p <-> (1-p), so it does not matter whether `price` is the YES price or
   the NO price of the side being traded. Pass the price of the side you
   are actually buying.

----------------------------------------------------------------------------
SOURCES (verified 2026-06-05)
----------------------------------------------------------------------------
KALSHI
  - https://help.kalshi.com/trading/fees
  - https://kalshi.com/docs/kalshi-fee-schedule.pdf  (Feb 2026 schedule)
  - https://marketmath.io/platforms/kalshi
  Taker fee per contract = ceil( 0.07 * p * (1-p) * 100 ) / 100  USD
    i.e. fees = ceil( 0.07 * n * p * (1-p) ) cents, rounded UP to the next
    cent, where n = number of contracts, p = contract price in dollars.
    NOTE: Kalshi rounds the *aggregate* order fee, applying ceil once to the
    whole order: round_up_to_cent( 0.07 * n * p * (1-p) ). We implement that
    aggregate form (matches Kalshi's published worked examples). Peak fee at
    p=0.50 is 0.07*0.25 = 0.0175 -> ceil to 1.75c per contract. Some sources
    quote a $0.035/contract cap; our parabola already stays below that, so
    the cap is non-binding for the standard 7% schedule.
  Maker fee = 0.25 * taker (per-contract), then round UP to the cent on the
    aggregate. For small orders this frequently rounds to $0.00.
  No deposit/withdrawal trading fee modeled here (ACH free; debit-card
  deposit fee exists but is a funding cost, not a per-trade cost).

POLYMARKET  (schedule CHANGED in 2026 -- no longer zero-fee)
  - https://docs.polymarket.com/trading/fees
  - https://help.polymarket.com/en/articles/13364478-trading-fees
  Taker fee = C * feeRate * p * (1-p)   (same parabolic form as Kalshi)
    where C = shares traded, p = share price, feeRate is per-CATEGORY:
        Politics .......... 0.04
        Crypto ............ 0.07
        Sports ............ 0.03
        Finance/Tech/Mentions 0.04
        Economics/Culture/Weather/Other 0.05
        Geopolitics ....... 0.00 (fee-free)
    For election arb we default to the POLITICS rate (0.04).
  Maker fee = 0.00 (limit orders never charged; makers may even earn a
    rebate, which we do NOT credit -- conservative).
  Gas: Polygon L2, meta-transactions subsidize most txns; users typically
    pay < $0.01 per on-chain action when not subsidized. We model a small
    fixed POLYGON_GAS_USD per trade as a floor cost. Withdrawals are free
    on-chain aside from ~<$0.01 gas.

PREDICTIT
  - https://www.predictit.org/support/faq?query=fees
  - https://ats.io/prediction-markets/predictit/fees/
  10% fee on NET PROFIT of a position (charged when the profit is realized),
  plus 5% fee on WITHDRAWALS of funds off-platform.
  PredictIt charges NO fee on the trade entry itself and NO fee on losses.
  This makes a flat per-share entry fee a poor model. We expose a dedicated
  profit/withdrawal model (see predictit_profit_fee / predictit_withdrawal_fee
  and round_trip_cost's venue-specific branch).

MANIFOLD
  - https://docs.manifold.markets/faq
  Pure PLAY-MONEY (Mana). Mana cannot be cashed out (sweepstakes ended
  Feb 2025). Real-money transaction cost = $0.00 -> N/A for arb economics.
  We return 0.0 so calibration-only Manifold legs don't break the pipeline,
  but Manifold should NEVER be a real-money arb leg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ----------------------------------------------------------------------------
# Venue constants (verified 2026-06-05; see SOURCES block above)
# ----------------------------------------------------------------------------

KALSHI_TAKER_RATE = 0.07          # parabola coefficient, per-contract
KALSHI_MAKER_MULTIPLIER = 0.25    # maker fee = 25% of taker

# Polymarket per-category taker feeRate (2026 dynamic-fee schedule).
POLYMARKET_FEE_RATES = {
    "politics": 0.04,
    "crypto": 0.07,
    "sports": 0.03,
    "finance": 0.04,
    "tech": 0.04,
    "mentions": 0.04,
    "economics": 0.05,
    "culture": 0.05,
    "weather": 0.05,
    "other": 0.05,
    "geopolitics": 0.00,
}
POLYMARKET_DEFAULT_CATEGORY = "politics"   # election arb default
POLYMARKET_MAKER_RATE = 0.00               # limit orders free
# Conservative Polygon gas floor per on-chain trade action (meta-tx subsidized
# to typically < $0.01; we use 1 cent as a safe upper bound per trade).
POLYGON_GAS_USD = 0.01

PREDICTIT_PROFIT_FEE = 0.10        # 10% on net profit of a winning position
PREDICTIT_WITHDRAWAL_FEE = 0.05    # 5% on withdrawal of funds off-platform

SUPPORTED_VENUES = ("kalshi", "polymarket", "predictit", "manifold")


def _ceil_to_cent(usd: float) -> float:
    """Round a USD amount UP to the next whole cent (Kalshi's rounding)."""
    return math.ceil(round(usd * 100, 6)) / 100.0


def _validate_price(price: float) -> None:
    if not (0.0 <= price <= 1.0):
        raise ValueError(f"price must be in [0, 1], got {price!r}")


def _validate_size(size: float) -> None:
    if size < 0:
        raise ValueError(f"size must be >= 0, got {size!r}")


# ----------------------------------------------------------------------------
# Per-venue per-leg fee functions
# ----------------------------------------------------------------------------

def kalshi_fee(price: float, size: float, role: str = "taker") -> float:
    """Kalshi fee (USD) for an order of `size` contracts at `price`.

    fee = ceil_to_cent( rate * size * price * (1 - price) ), aggregate.
    role: "taker" (default) or "maker" (25% of taker, then ceil-to-cent).
    """
    _validate_price(price)
    _validate_size(size)
    rate = KALSHI_TAKER_RATE
    if role == "maker":
        rate *= KALSHI_MAKER_MULTIPLIER
    elif role != "taker":
        raise ValueError(f"role must be 'taker' or 'maker', got {role!r}")
    raw = rate * size * price * (1.0 - price)
    return _ceil_to_cent(raw)


def polymarket_fee(
    price: float,
    size: float,
    role: str = "taker",
    category: str = POLYMARKET_DEFAULT_CATEGORY,
    include_gas: bool = True,
) -> float:
    """Polymarket fee (USD) for `size` shares at `price`.

    Taker: fee = feeRate(category) * size * price * (1 - price)
    Maker: 0.0 (limit orders free; rebate intentionally NOT credited).
    Adds a conservative Polygon gas floor (POLYGON_GAS_USD) when include_gas.
    """
    _validate_price(price)
    _validate_size(size)
    cat = category.lower()
    if cat not in POLYMARKET_FEE_RATES:
        raise ValueError(
            f"unknown Polymarket category {category!r}; "
            f"known: {sorted(POLYMARKET_FEE_RATES)}"
        )
    if role == "maker":
        rate = POLYMARKET_MAKER_RATE
    elif role == "taker":
        rate = POLYMARKET_FEE_RATES[cat]
    else:
        raise ValueError(f"role must be 'taker' or 'maker', got {role!r}")
    fee = rate * size * price * (1.0 - price)
    if include_gas:
        fee += POLYGON_GAS_USD
    return fee


def predictit_entry_fee(price: float, size: float, role: str = "taker") -> float:
    """PredictIt charges NO fee on trade entry. Returns 0.0.

    PredictIt's real costs are realized later: 10% on profit and 5% on
    withdrawal. Use predictit_profit_fee / predictit_withdrawal_fee, or the
    venue branch in round_trip_cost, to capture those.
    """
    _validate_price(price)
    _validate_size(size)
    return 0.0


def predictit_profit_fee(gross_profit: float) -> float:
    """10% fee on a position's net (gross) profit; 0 if not profitable."""
    return PREDICTIT_PROFIT_FEE * gross_profit if gross_profit > 0 else 0.0


def predictit_withdrawal_fee(amount_withdrawn: float) -> float:
    """5% fee on funds withdrawn off-platform."""
    return PREDICTIT_WITHDRAWAL_FEE * max(amount_withdrawn, 0.0)


def manifold_fee(price: float, size: float, role: str = "taker") -> float:
    """Manifold is play-money (Mana, non-cashable). Real-money cost = $0."""
    _validate_price(price)
    _validate_size(size)
    return 0.0


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------

def per_trade_cost(
    venue: str,
    price: float,
    size: float,
    role: str = "taker",
    category: str = POLYMARKET_DEFAULT_CATEGORY,
    include_gas: bool = True,
) -> float:
    """Cost (USD) of ONE leg: trade `size` contracts/shares at `price` on `venue`.

    venue : one of SUPPORTED_VENUES (case-insensitive).
    price : price of the side being bought, in [0, 1].
    size  : number of contracts/shares (>= 0).
    role  : "taker" (default) or "maker".
    category : Polymarket fee category (default "politics"); ignored elsewhere.
    include_gas : add Polygon gas floor for Polymarket (default True).

    NOTE on PredictIt: entry cost is 0; PredictIt's economics are realized as
    profit/withdrawal fees. For a full PredictIt round trip use round_trip_cost.
    """
    v = venue.lower()
    if v == "kalshi":
        return kalshi_fee(price, size, role=role)
    if v == "polymarket":
        return polymarket_fee(price, size, role=role, category=category,
                              include_gas=include_gas)
    if v == "predictit":
        return predictit_entry_fee(price, size, role=role)
    if v == "manifold":
        return manifold_fee(price, size, role=role)
    raise ValueError(f"unknown venue {venue!r}; supported: {SUPPORTED_VENUES}")


@dataclass(frozen=True)
class RoundTrip:
    """Breakdown of a complete open->close round-trip cost (USD)."""
    venue: str
    entry_cost: float
    exit_cost: float
    profit_fee: float
    withdrawal_fee: float

    @property
    def total(self) -> float:
        return (self.entry_cost + self.exit_cost
                + self.profit_fee + self.withdrawal_fee)


def round_trip_cost(
    venue: str,
    entry_price: float,
    size: float,
    exit_price: float | None = None,
    role: str = "taker",
    category: str = POLYMARKET_DEFAULT_CATEGORY,
    include_gas: bool = True,
    gross_profit: float | None = None,
    amount_withdrawn: float | None = None,
) -> RoundTrip:
    """Total cost (USD) of opening AND closing a position.

    For order-book venues (Kalshi, Polymarket), the round trip is the entry
    fee at `entry_price` plus the exit fee at `exit_price`. If `exit_price`
    is None we assume the position is held to resolution and exits at the
    winning value (price 1.0 -> parabolic fee 0) or sold back, so the exit
    leg is conservatively re-priced at `entry_price` unless you specify it.

    For PredictIt, entry/exit trade fees are 0; instead we apply the 10%
    profit fee on `gross_profit` and the 5% withdrawal fee on
    `amount_withdrawn`. If those are None we estimate gross_profit from a
    buy-at-entry, win-at-$1 outcome (size * (1 - entry_price)) and withdraw
    the full proceeds (size * 1.0).

    For Manifold, everything is 0 (play-money).
    """
    v = venue.lower()
    px_exit = entry_price if exit_price is None else exit_price

    if v in ("kalshi", "polymarket", "manifold"):
        entry = per_trade_cost(v, entry_price, size, role=role,
                               category=category, include_gas=include_gas)
        exit_ = per_trade_cost(v, px_exit, size, role=role,
                               category=category, include_gas=include_gas)
        return RoundTrip(v, entry, exit_, 0.0, 0.0)

    if v == "predictit":
        if gross_profit is None:
            gross_profit = size * (1.0 - entry_price)   # win at $1
        if amount_withdrawn is None:
            amount_withdrawn = size * 1.0                # withdraw proceeds
        pf = predictit_profit_fee(gross_profit)
        wf = predictit_withdrawal_fee(amount_withdrawn)
        return RoundTrip(v, 0.0, 0.0, pf, wf)

    raise ValueError(f"unknown venue {venue!r}; supported: {SUPPORTED_VENUES}")


if __name__ == "__main__":
    # Quick smoke demo.
    for ven, px, sz in [("kalshi", 0.50, 100), ("polymarket", 0.50, 100),
                        ("predictit", 0.40, 100), ("manifold", 0.50, 100)]:
        print(f"{ven:11s} per_trade @ {px} x{sz} = "
              f"${per_trade_cost(ven, px, sz):.4f}")
    print(round_trip_cost("kalshi", 0.50, 100))
    print(round_trip_cost("predictit", 0.40, 100))
