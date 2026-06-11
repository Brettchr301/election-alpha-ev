"""
score.py -- Uniform scoring of a trades frame.

Computes, for every trade, NET profit after:
  1. a slippage adjustment on the entry price (you pay worse than the quote),
  2. an optional execution-LAG re-price (the quote you actually fill at is the
     market's price `lag` minutes later -- approximated from the on-chain tape
     when available, else assumed unchanged = no free lunch from lag),
  3. per-venue fees via historical/fees.py (round-trip: entry fee + settlement;
     PredictIt's profit/withdrawal fees applied on wins).

Settlement: positions are HELD TO RESOLUTION. A YES trade pays $1 if
resolved_outcome==1 else $0; a NO trade pays $1 if resolved_outcome==0 else $0.

Reported metrics (see ScoreResult):
  n_trades, n_clusters
  ev_per_trade_net / _gross  -- pooled mean net/gross PnL per UNIT staked
  win_rate
  brier_skill                -- 1 - Brier(model)/Brier(reference) where the
                                model prob is the entry YES price and reference
                                is the base rate (Brier skill score vs climatology)
  clv                        -- mean closing-line value: (settle - entry_eff)
                                in the direction of the trade, i.e. realized edge
                                vs the price paid
  ev_ci95                    -- CLUSTER-ROBUST 95% CI on ev_per_trade_net,
                                clustered by race_cluster (block bootstrap),
                                NOT by trade.
  cluster_se                 -- cluster-robust standard error of the mean.

IMPORTANT: CIs are clustered by race_cluster because trades within one race are
NOT independent (same outcome drives them all). Naive per-trade SEs would be
wildly anti-conservative -- exactly the kind of false significance this project
exists to prevent.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Import the project's fee model (historical/fees.py) directly. Must be
# registered in sys.modules BEFORE exec so its @dataclass introspection works.
_spec = importlib.util.spec_from_file_location("dartboard_fees", ROOT / "historical" / "fees.py")
fees = importlib.util.module_from_spec(_spec)
sys.modules["dartboard_fees"] = fees
_spec.loader.exec_module(fees)

DEFAULT_SLIPPAGE = 0.005     # 0.5 cent worse fill on the side you buy
DEFAULT_LAG_MIN = 1.0        # minutes of execution lag (re-price if tape avail)


# ---------------------------------------------------------------------------
# Per-trade economics
# ---------------------------------------------------------------------------

def _price_paid(side: str, yes_price: float, slippage: float) -> float:
    """Effective price PAID for the contract on `side`, after slippage.
    Buying YES costs `yes_price`; buying NO costs `1 - yes_price`. Slippage
    always moves the paid price UP (you pay more), clamped to [0,1)."""
    base = yes_price if side == "YES" else (1.0 - yes_price)
    return float(min(max(base + slippage, 0.0), 0.999999))


def _settle_value(side: str, resolved_outcome: int) -> float:
    """Payout per contract at resolution: $1 if the chosen side won else $0."""
    if side == "YES":
        return 1.0 if resolved_outcome == 1 else 0.0
    return 1.0 if resolved_outcome == 0 else 0.0


def _round_trip_fee(venue: str, price_paid: float, size: float, won: bool,
                    payout: float, category: str) -> float:
    """Total fees (USD) for one round trip: entry + settlement, via fees.py.

    Order-book venues (polymarket/kalshi): entry fee at price_paid; the
    settlement leg at resolution carries ~0 parabolic fee (price -> 0 or 1), so
    we model entry-only order-book fee (conservative: no rebate credited).
    PredictIt: 10% on gross profit (if won) + 5% on withdrawal of proceeds.
    Manifold: 0.
    """
    v = venue.lower()
    if v in ("polymarket", "kalshi"):
        return fees.per_trade_cost(v, price_paid, size, role="taker",
                                   category=category, include_gas=True)
    if v == "predictit":
        # gross profit on a win = size*(payout - price_paid); withdraw proceeds.
        gross_profit = size * (payout - price_paid) if won else 0.0
        pf = fees.predictit_profit_fee(gross_profit)
        wf = fees.predictit_withdrawal_fee(size * payout) if won else 0.0
        return pf + wf
    if v == "manifold":
        return 0.0
    # unknown venue: be conservative, treat like polymarket politics
    return fees.per_trade_cost("polymarket", price_paid, size, role="taker",
                               category=category, include_gas=True)


def _intraday_quote_book(data) -> "dict | None":
    """Build a per-market intraday QUOTE book (UTC-time -> yes price) for the
    execution-lag re-price, from REAL intraday tapes when present.

    Preference order, keyed by market_uid so a trade re-prices the SAME book:
      1. Kalshi 1-min candles (data.kalshi_candles): yes_close at the candle ts
         -- a real two-sided book.
      2. Kalshi per-fill tape (data.kalshi_fills): yes_close per fill.
      3. Polymarket on-chain fills (data.onchain_fills): price per fill.
    Returns {market_uid: DataFrame[['ts','px']] sorted by ts} or None.
    """
    if data is None:
        return None
    book: dict = {}

    def _add(df, ts_col, px_col, key="market_uid"):
        if df is None or len(df) == 0 or key not in df.columns:
            return
        d = df.dropna(subset=[ts_col, px_col]).copy()
        if d.empty:
            return
        d["_ts"] = pd.to_datetime(d[ts_col], utc=True, errors="coerce")
        d["_px"] = pd.to_numeric(d[px_col], errors="coerce")
        d = d.dropna(subset=["_ts", "_px"])
        for mu, g in d.groupby(key):
            # keep the tz-aware Series (no .values -> tz preserved as UTC)
            g2 = g[["_ts", "_px"]].rename(columns={"_ts": "ts", "_px": "px"})
            g2 = g2.sort_values("ts").reset_index(drop=True)
            if not g2.empty:
                book.setdefault(str(mu), g2)

    # 1) Kalshi candles (real bid/ask book), 2) Kalshi fills, 3) PM on-chain fills
    for attr, ts_col, px_col in (("kalshi_candles", "ts", "yes_close"),
                                 ("kalshi_fills", "ts", "yes_close")):
        try:
            _add(getattr(data, attr), ts_col, px_col)
        except Exception:
            pass
    try:
        oc = data.onchain_fills
        if oc is not None and not oc.empty and "block_ts" in oc.columns:
            oc = oc.copy()
            oc["_ts"] = pd.to_datetime(oc["block_ts"], unit="s", utc=True)
            _add(oc, "_ts", "price")
    except Exception:
        pass
    return book or None


def _lag_reprice(trades: pd.DataFrame, data, lag_min: float) -> pd.Series:
    """Execution-lag re-price of the YES price using REAL intraday quotes.

    For each trade we look up its market's intraday quote book and take the
    FIRST quote strictly AFTER entry_as_of and within `lag_min` minutes as the
    effective fill price -- the price you actually transact at `lag_min` minutes
    late. If no such quote exists (no intraday coverage in-window), the entry
    yes_price is kept (no free lunch from lag). Keyed by market_uid so the
    SAME book is re-priced. Returns effective YES prices aligned to trades.index.
    """
    eff = trades["entry_price"].astype(float).copy()
    if lag_min <= 0 or data is None:
        return eff
    book = _intraday_quote_book(data)
    if not book:
        return eff
    out = eff.copy()
    mu_col = "market_uid" if "market_uid" in trades.columns else None
    for i, r in trades.iterrows():
        g = None
        if mu_col is not None:
            g = book.get(str(r[mu_col]))
        if g is None:
            continue
        t0 = pd.to_datetime(r["entry_as_of"], utc=True)
        if pd.isna(t0):
            continue
        window = g[(g["ts"] > t0) &
                   (g["ts"] <= t0 + pd.Timedelta(minutes=lag_min))]
        if not window.empty:
            out.at[i] = float(window.iloc[0]["px"])
    return out


def score_trades(
    trades: pd.DataFrame,
    data=None,
    slippage: float = DEFAULT_SLIPPAGE,
    lag_min: float = DEFAULT_LAG_MIN,
    default_category: str = "politics",
) -> "ScoreResult":
    """Score a canonical trades frame; returns a ScoreResult."""
    if trades is None or len(trades) == 0:
        return ScoreResult.empty()

    t = trades.copy().reset_index(drop=True)
    cat = t["category"] if "category" in t.columns else pd.Series([default_category] * len(t))

    # 1) optional lag re-price of the YES price actually filled
    eff_yes = _lag_reprice(t, data, lag_min)

    rows = []
    for i in range(len(t)):
        side = t.at[i, "side"]
        venue = str(t.at[i, "venue"]).lower()
        size = float(t.at[i, "size"])
        outcome = int(t.at[i, "resolved_outcome"])
        yes_px = float(eff_yes.iloc[i])
        price_paid = _price_paid(side, yes_px, slippage)
        payout = _settle_value(side, outcome)
        won = payout > 0
        gross = size * (payout - price_paid)
        fee = _round_trip_fee(venue, price_paid, size, won, payout, str(cat.iloc[i]))
        net = gross - fee
        # per-UNIT-staked normalization (EV per dollar at risk == per contract,
        # since size=1 default and stake == price_paid per contract). We report
        # EV per CONTRACT staked (PnL per contract). For flat-unit size=1 this is
        # exactly per-trade PnL.
        rows.append((gross / size, net / size, fee / size, price_paid, payout, won))

    econ = pd.DataFrame(rows, columns=["gross", "net", "fee", "price_paid", "payout", "won"])
    t = pd.concat([t, econ], axis=1)

    return _summarize(t)


# ---------------------------------------------------------------------------
# Aggregation + cluster-robust inference
# ---------------------------------------------------------------------------

def _cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray,
                          n_boot: int = 2000, seed: int = 20260605):
    """Block bootstrap CI/SE for the mean, resampling whole CLUSTERS.

    Returns (lo95, hi95, se). Each bootstrap replicate resamples clusters with
    replacement and recomputes the pooled per-trade mean over the resampled
    trades, so within-cluster correlation is preserved."""
    uniq = pd.unique(clusters)
    if len(uniq) < 2:
        m = float(np.mean(values))
        return (m, m, float("nan"))
    idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in chosen])
        means[b] = values[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi), float(np.std(means, ddof=1)))


def _brier_skill(trades: pd.DataFrame) -> float:
    """Brier skill score of the market's entry YES price vs the climatological
    base rate, evaluated on YES resolution. >0 means the price is more skillful
    than always predicting the base rate (expected for an efficient market)."""
    y = trades["resolved_outcome"].astype(float).to_numpy()
    # model prob of YES = entry yes-price implied (reconstruct from side/paid)
    # We stored price_paid for the traded side; recover yes-prob from the trade.
    yes_prob = np.where(trades["side"].to_numpy() == "YES",
                        trades["price_paid"].to_numpy(),
                        1.0 - trades["price_paid"].to_numpy())
    if len(y) == 0:
        return float("nan")
    base = y.mean()
    brier_model = np.mean((yes_prob - y) ** 2)
    brier_ref = np.mean((base - y) ** 2)
    if brier_ref == 0:
        return float("nan")
    return float(1.0 - brier_model / brier_ref)


def _summarize(t: pd.DataFrame) -> "ScoreResult":
    vals = t["net"].to_numpy()
    clusters = t["race_cluster"].to_numpy()
    lo, hi, se = _cluster_bootstrap_ci(vals, clusters)
    # CLV: realized edge vs price paid, in the trade's direction = net of fees?
    # We report gross CLV = payout - price_paid (positive = paid below settle).
    clv = float((t["payout"] - t["price_paid"]).mean())
    return ScoreResult(
        n_trades=int(len(t)),
        n_clusters=int(pd.unique(clusters).shape[0]),
        ev_per_trade_net=float(vals.mean()),
        ev_per_trade_gross=float(t["gross"].mean()),
        win_rate=float(t["won"].mean()),
        brier_skill=_brier_skill(t),
        clv=clv,
        mean_fee=float(t["fee"].mean()),
        ev_ci95_lo=lo,
        ev_ci95_hi=hi,
        cluster_se=se,
        trades=t,
    )


@dataclass
class ScoreResult:
    n_trades: int
    n_clusters: int
    ev_per_trade_net: float
    ev_per_trade_gross: float
    win_rate: float
    brier_skill: float
    clv: float
    mean_fee: float
    ev_ci95_lo: float
    ev_ci95_hi: float
    cluster_se: float
    trades: pd.DataFrame = None

    @staticmethod
    def empty() -> "ScoreResult":
        return ScoreResult(0, 0, float("nan"), float("nan"), float("nan"),
                           float("nan"), float("nan"), float("nan"),
                           float("nan"), float("nan"), float("nan"),
                           pd.DataFrame())

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("trades", None)
        return d

    def summary_line(self) -> str:
        return (f"n={self.n_trades} clusters={self.n_clusters} "
                f"ev_net={self.ev_per_trade_net:+.4f} "
                f"CI95=[{self.ev_ci95_lo:+.4f},{self.ev_ci95_hi:+.4f}] "
                f"win={self.win_rate:.3f} brier_skill={self.brier_skill:+.3f} "
                f"clv={self.clv:+.4f}")
