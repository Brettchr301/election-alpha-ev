"""
recalibration_pm -- power-logit recalibration on the REAL Polymarket fill tape
(FEE-FREE venue), external theta from data/calibration_theta.json.

Le (2026) Polymarket politics aggregate theta = 1.31. p* = sigmoid(theta*logit(p)).
If p*-p > 0.04 -> BUY YES; if p-p* > 0.04 -> BUY NO. Priced on pm_trades_sample
(resolved-only subset), last fill per market, FEE-FREE (routed to manifold fee
model), held to resolution. Own-clusters by market.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..base import Strategy, empty_trades
from ..data import DartData
from ._intraday_util import pm_entry_snapshot, build_trades

ROOT = Path(__file__).resolve().parents[2]
EDGE_THRESHOLD = 0.04
_EPS = 1e-6


def _pm_politics_theta() -> float:
    try:
        j = json.loads((ROOT / "data" / "calibration_theta.json").read_text())
        return float(j["theta_by_venue_horizon_domain"]["polymarket"]["politics"]["aggregate_mean"])
    except Exception:
        return 1.31


def _logit(p: float) -> float:
    p = min(max(p, _EPS), 1.0 - _EPS)
    return float(np.log(p / (1.0 - p)))


def _powerlogit(p: float, theta: float) -> float:
    return float(1.0 / (1.0 + np.exp(-theta * _logit(p))))


class RecalibrationPM(Strategy):
    name = "recalibration_pm"
    description = ("Power-logit recalibration on REAL Polymarket fills (fee-FREE) "
                   "with external theta=1.31 (Le-2026 PM politics): trade toward "
                   "p* when |p*-p|>0.04; hold to settle.")
    requires_real_money = True

    def __init__(self):
        self.theta = _pm_politics_theta()

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        if split == "holdout":
            return empty_trades()
        snap = pm_entry_snapshot(data, resolved_only=True)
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
        return build_trades(pick, np.array(sides), self.name, venue="manifold")
