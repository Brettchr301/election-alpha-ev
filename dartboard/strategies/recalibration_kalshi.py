"""
recalibration_kalshi -- power-logit recalibration on the REAL Kalshi intraday
tape, using the EXTERNAL theta from data/calibration_theta.json (fee-APPLIED).

p* = sigmoid(theta * logit(p)). Le (2026) Kalshi politics theta at pre-election
horizons (2d-1w / 1w-1mo) = 1.83. If p*-p > 0.04 -> BUY YES; if p-p* > 0.04 ->
BUY NO. Priced on Kalshi per-fill tape (152 settled markets), last
pre-resolution quote, fee-applied, held to resolution. Own-clusters by market.

This is the OUT-OF-SAMPLE application the calibration_theta.json caveat warns
about -- we apply it and let the hardened gate (cluster-robust t + placebo veto +
power + CI) decide. theta is a fixed EXTERNAL prior here (no walk-forward fit),
so this directly tests whether the external underconfidence prior holds on this
Kalshi corpus.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..base import Strategy, empty_trades
from ..data import DartData
from ._intraday_util import kalshi_entry_snapshot, build_trades

ROOT = Path(__file__).resolve().parents[2]
EDGE_THRESHOLD = 0.04
_EPS = 1e-6


def _kalshi_politics_theta() -> float:
    """Le-2026 Kalshi politics theta at typical pre-election horizons (1w-1mo)."""
    try:
        j = json.loads((ROOT / "data" / "calibration_theta.json").read_text())
        k = j["theta_by_venue_horizon_domain"]["kalshi"]["politics"]
        return float(k.get("1w-1mo", k.get("2d-1w", 1.83)))
    except Exception:
        return 1.83


def _logit(p: float) -> float:
    p = min(max(p, _EPS), 1.0 - _EPS)
    return float(np.log(p / (1.0 - p)))


def _powerlogit(p: float, theta: float) -> float:
    return float(1.0 / (1.0 + np.exp(-theta * _logit(p))))


class RecalibrationKalshi(Strategy):
    name = "recalibration_kalshi"
    description = ("Power-logit recalibration on REAL Kalshi fills with external "
                   "theta=1.83 (Le-2026 Kalshi politics 1w-1mo): trade toward p* "
                   "when |p*-p|>0.04; fee-applied; hold to settle.")
    requires_real_money = True

    def __init__(self):
        self.theta = _kalshi_politics_theta()

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        if split == "holdout":
            return empty_trades()
        snap = kalshi_entry_snapshot(data, source="fills")
        if snap.empty:
            return empty_trades()
        sides = []
        keep = []
        for idx, p in snap["yes_price"].items():
            pstar = _powerlogit(float(p), self.theta)
            if pstar - p > EDGE_THRESHOLD:
                sides.append("YES"); keep.append(idx)
            elif p - pstar > EDGE_THRESHOLD:
                sides.append("NO"); keep.append(idx)
        if not keep:
            return empty_trades()
        pick = snap.loc[keep]
        return build_trades(pick, np.array(sides), self.name)
