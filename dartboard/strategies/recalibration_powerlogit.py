"""
recalibration_powerlogit -- behavioral recalibration dart (power-logit).

HYPOTHESIS (from Le 2026, arXiv 2602.19520): prediction-market politics prices are
UNDERconfident at multi-day horizons (compressed toward 0.5). The power-logit
recalibration map

    p* = p^theta / (p^theta + (1-p)^theta) = sigmoid(theta * logit(p))

with theta>1 pushes prices AWAY from 0.5 toward the true (more extreme) probability.
If the market is genuinely underconfident, trading toward p* earns positive EV.

RULE (at horizon >= 7d, real-money politics, hold to resolution):
  * compute p* from the entry yes_price and a theta chosen WALK-FORWARD,
  * if p* - p > 0.04  -> BUY YES  (market too timid on the favorite),
  * if p  - p* > 0.04 -> BUY NO   (market too timid on the underdog),
  * else no trade.

THETA (no lookahead):
  We do NOT plug the external paper theta in blindly (the project's whole history is
  fake edges from leakage + external priors that don't replicate). Instead theta is
  estimated WALK-FORWARD from this repo's OWN resolved markets using only PRIOR
  cycles relative to each trade's cycle: fit the no-intercept logistic slope b in
  logit(P(y=1)) = b * logit(p) by maximum likelihood (that slope IS the power-logit
  theta). For the earliest cycle (no prior data) we fall back to the EXTERNAL prior
  from data/calibration_theta.json (polymarket politics aggregate = 1.31, or the
  kalshi politics value for kalshi venues). The external value is a HYPOTHESIS prior
  only; the walk-forward fit is what's actually used wherever prior data exists.

This is a behavioral dart: it bets that an out-of-sample calibration regularity
holds on THIS corpus. The harness's placebo + cluster-robust CI decide whether it
is real edge or another artifact. Report whatever it actually measures.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

ROOT = Path(__file__).resolve().parents[2]

HORIZON_DAYS = 7          # spec: horizon >= 7d; T-7 entry snapshot
EDGE_THRESHOLD = 0.04     # spec: |p* - p| > 0.04 to trade
_EPS = 1e-6               # logit clamp


# ---------------------------------------------------------------------------
# external prior (used ONLY where no prior-cycle data exists; never lookahead)
# ---------------------------------------------------------------------------
def _load_external_theta() -> dict:
    """Return {'polymarket': float, 'kalshi': float, 'default': float} priors."""
    out = {"polymarket": 1.31, "kalshi": 1.73, "default": 1.31}
    fp = ROOT / "data" / "calibration_theta.json"
    try:
        j = json.loads(fp.read_text())
        pm = j["theta_by_venue_horizon_domain"]["polymarket"]["politics"]["aggregate_mean"]
        out["polymarket"] = float(pm)
        out["default"] = float(pm)
        k = j["theta_by_venue_horizon_domain"]["kalshi"]["politics"]
        # election horizons are 2d-1w / 1w-1mo -> use the 1w-1mo bucket
        out["kalshi"] = float(k.get("1w-1mo", k.get("2d-1w", 1.73)))
    except Exception:
        pass
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _powerlogit(p: float, theta: float) -> float:
    """p* = p^theta / (p^theta + (1-p)^theta) computed stably via sigmoid."""
    z = theta * float(_logit(np.array([p]))[0])
    return float(1.0 / (1.0 + np.exp(-z)))


def _fit_theta_no_intercept(prices: np.ndarray, labels: np.ndarray) -> float | None:
    """MLE of the no-intercept logistic slope b in P(y=1)=sigmoid(b*logit(p)).

    That slope is exactly the power-logit exponent theta. Newton-Raphson on the
    scalar parameter. Returns None if data is degenerate (too few / one class)."""
    x = _logit(prices)
    y = labels.astype(float)
    if len(y) < 12 or y.min() == y.max():
        return None
    if np.allclose(x, 0.0):
        return None
    b = 1.0
    for _ in range(50):
        z = np.clip(b * x, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-z))
        grad = np.sum((y - mu) * x)
        w = mu * (1.0 - mu)
        hess = -np.sum(w * x * x)
        if abs(hess) < 1e-9:
            break
        step = grad / hess
        b_new = b - step
        if not np.isfinite(b_new):
            break
        if abs(b_new - b) < 1e-7:
            b = b_new
            break
        b = b_new
    # guard: clamp to a sane recalibration range; reject nonsense fits
    if not np.isfinite(b) or b <= 0.2 or b > 5.0:
        return None
    return float(b)


class RecalibrationPowerLogit(Strategy):
    name = "recalibration_powerlogit"
    description = ("Power-logit recalibration: trade toward p*=sigmoid(theta*logit(p)) "
                   "when |p*-p|>0.04 at T-7; theta fit walk-forward from PRIOR cycles "
                   "(external 1.31 prior only where no prior data).")
    requires_real_money = True

    def __init__(self):
        self._ext = _load_external_theta()

    def _theta_for_cycle(self, snap: pd.DataFrame, cycle, venue: str) -> float:
        """Walk-forward theta for a given trade cycle: fit on PRIOR cycles only.

        snap is the full real-money T-7 snapshot for the split; we restrict to
        rows with cycle < `cycle` and a known label to fit. No lookahead."""
        prior = snap[(snap["cycle"].notna()) & (snap["cycle"] < cycle)]
        prices = prior["yes_price"].to_numpy(dtype=float)
        labels = prior["yes_label"].to_numpy(dtype=float)
        theta = _fit_theta_no_intercept(prices, labels)
        if theta is not None:
            return theta
        v = str(venue).lower()
        return self._ext.get(v, self._ext["default"])

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        snap = data.at_horizon(split, HORIZON_DAYS)
        if snap.empty:
            return empty_trades()
        snap = snap[~snap["is_play_money"].astype(bool)].copy()
        if snap.empty:
            return empty_trades()
        # only markets where we can define a cycle (needed for walk-forward theta)
        snap = snap[snap["cycle"].notna()].copy()
        if snap.empty:
            return empty_trades()

        # walk-forward theta per cycle (fit only on strictly-prior cycles)
        theta_by_cycle = {}
        sides, sizes, keep_idx = [], [], []
        for idx, r in snap.iterrows():
            cyc = r["cycle"]
            key = (cyc, str(r["venue"]).lower())
            if key not in theta_by_cycle:
                theta_by_cycle[key] = self._theta_for_cycle(snap, cyc, r["venue"])
            theta = theta_by_cycle[key]
            p = float(r["yes_price"])
            pstar = _powerlogit(p, theta)
            if pstar - p > EDGE_THRESHOLD:
                sides.append("YES"); sizes.append(1.0); keep_idx.append(idx)
            elif p - pstar > EDGE_THRESHOLD:
                sides.append("NO"); sizes.append(1.0); keep_idx.append(idx)

        if not keep_idx:
            return empty_trades()
        pick = snap.loc[keep_idx].copy()
        side_ser = pd.Series(sides, index=pick.index)
        size_ser = pd.Series(sizes, index=pick.index)
        return trades_from_panel(pick, side=side_ser, size=size_ser,
                                 strat_name=self.name)
