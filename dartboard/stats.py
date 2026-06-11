"""
stats.py -- Significance (cluster-robust t) + placebo LEAK DETECTOR + BH-FDR.

THE CREDIBILITY GATE (post-pilot redefinition, 2026-06-05)
---------------------------------------------------------
The pilot exposed that the OLD placebo test (p = P(null EV >= true EV)) rewards
CALIBRATION, not EDGE: a known-NULL dart that buys favorites passed it, because a
calibrated market makes "favorites win" reproducible only on the TRUE labels, so
the relabel null sits below the true EV and the one-sided p looks "significant".
A calibrated-but-zero-edge dart with a lucky lopsided all-wins sample could pass
both that test AND a naive CI gate. So we no longer use the placebo as POSITIVE
evidence. The gate is now:

  PRIMARY significance = a CLUSTER-ROBUST t-test on net EV/trade:
      t = EV / cluster_se,  df = n_clusters - 1,  two-sided p.
    Benjamini-Hochberg (FDR=0.10) is applied across ALL darts in the run on
    these two-sided p-values. 'BH-significant' = the dart is rejected by BH
    (equivalently: its BH-adjusted CI excludes 0).

  PLACEBO is used ONLY as a LEAK DETECTOR (a veto), never as positive evidence.
    Relabel the outcomes, re-run the dart, and if it RETAINS its EV under random
    labels -> the dart/harness is reading the outcome -> placebo_leak=True ->
    REJECT. Leak is flagged when EITHER:
      (a) placebo_null_mean is within ~1 cluster_se of true_ev (null failed to
          move away from the true EV), OR
      (b) |placebo_null_mean| >= 0.5*|true_ev| with the SAME sign as true_ev
          (half-or-more of the EV survives random labels).

  MIN-POWER GUARD: n_clusters >= MIN_CLUSTERS (default 20) else the dart is
    'insufficient-power' and can never be credible (kills tiny-n false passes).

  credible == BH-significant AND (NOT placebo_leak) AND n_clusters>=MIN_CLUSTERS
             AND ci_excludes_zero.

The one-sided P(null>=true) statistic is still COMPUTED and reported for
transparency, but it is NEVER an input to `credible`.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .score import score_trades

MIN_CLUSTERS_DEFAULT = 20


# ---------------------------------------------------------------------------
# Outcome-relabel placebo
# ---------------------------------------------------------------------------

def _permute_panel_labels(panel: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Return a copy of the panel with yes_label permuted WITHIN cycle, at the
    MARKET level (all daily quotes of a market share its label, so we shuffle one
    label per market and broadcast back)."""
    p = panel.copy()
    # one label per market
    mkt = (p[["canonical_market_uid", "cycle", "yes_label"]]
           .drop_duplicates("canonical_market_uid"))
    new_label = mkt["yes_label"].to_numpy().copy()
    for cyc, sub in mkt.groupby("cycle", dropna=False):
        ii = mkt.index.get_indexer(sub.index)
        new_label[ii] = rng.permutation(new_label[ii])
    mkt = mkt.assign(_perm_label=new_label)
    remap = dict(zip(mkt["canonical_market_uid"], mkt["_perm_label"]))
    p["yes_label"] = p["canonical_market_uid"].map(remap).astype(int)
    return p


@dataclass
class PlaceboResult:
    true_ev_net: float
    null_mean: float
    null_std: float
    null_ci95: tuple
    p_one_sided_ge: float     # P(null EV >= true EV)
    collapsed: bool           # |null mean| < tol  (sanity: null is centered)
    leak_suspected: bool      # true EV reproduced under shuffle (see below)
    n_perm: int

    def to_dict(self) -> dict:
        return {
            "true_ev_net": self.true_ev_net,
            "placebo_null_mean": self.null_mean,
            "placebo_null_std": self.null_std,
            "placebo_null_ci95": list(self.null_ci95),
            "placebo_p_one_sided": self.p_one_sided_ge,
            "placebo_collapsed": bool(self.collapsed),
            "placebo_leak_suspected": bool(self.leak_suspected),
            "placebo_n_perm": self.n_perm,
        }


def placebo_test(
    strategy,
    data,
    split: str = "discovery",
    n_perm: int = 200,
    seed: int = 20260605,
    slippage: float = 0.005,
    lag_min: float = 0.0,
    collapse_tol: float = 0.01,
    cluster_se: float | None = None,
) -> PlaceboResult:
    """Run the outcome-relabel placebo for one dart.

    lag_min defaults to 0 here (the tape re-price is irrelevant to the leak test
    and is the slow part). The TRUE statistic is recomputed under the same
    settings so it is comparable to the null.
    """
    from .data import DartData

    rng = np.random.default_rng(seed)

    # TRUE statistic under identical scoring settings
    t_true = strategy.trades(data, split=split)
    true_ev = score_trades(t_true, data=None, slippage=slippage,
                           lag_min=lag_min).ev_per_trade_net

    base_panel = data.panel
    base_feats = data.features
    null = []
    for _ in range(n_perm):
        pp = _permute_panel_labels(base_panel, rng)
        # re-derive features' label too if a dart uses features (features carry
        # their own 'label'); permute consistently by market mapping.
        pf = base_feats.copy()
        if "label" in pf.columns:
            remap = (pp[["canonical_market_uid", "yes_label"]]
                     .drop_duplicates("canonical_market_uid"))
            rmap = dict(zip(remap["canonical_market_uid"], remap["yes_label"]))
            pf["label"] = pf["canonical_market_uid"].map(rmap).fillna(pf["label"]).astype(int)
        perm_data = DartData(panel=pp, features=pf)
        tt = strategy.trades(perm_data, split=split)
        ev = score_trades(tt, data=None, slippage=slippage, lag_min=lag_min).ev_per_trade_net
        null.append(ev)

    arr = np.array(null, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0 or np.isnan(true_ev):
        return PlaceboResult(true_ev, float("nan"), float("nan"),
                             (float("nan"), float("nan")), float("nan"),
                             False, False, n_perm)
    null_mean = float(valid.mean())
    null_std = float(valid.std(ddof=1)) if len(valid) > 1 else float("nan")
    ci = (float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5)))
    p_ge = float(np.mean(valid >= true_ev))
    collapsed = abs(null_mean) < collapse_tol
    # LEAK DETECTOR (a VETO, not positive evidence). The placebo relabels the
    # outcome; an HONEST dart's EV must COLLAPSE toward 0. We flag a leak when the
    # dart RETAINS its EV under random labels, by EITHER of two robust rules:
    #   (a) the null mean is within ~`cluster_se` of the true EV (the null failed
    #       to move away from true_ev), OR
    #   (b) |null mean| >= 0.5*|true_ev| AND same sign (>=half the EV survives).
    # `cluster_se` is the true statistic's cluster-robust SE (passed by the
    # runner); without it we fall back to the permutation std as a scale.
    scale = cluster_se if (cluster_se is not None and cluster_se == cluster_se
                           and cluster_se > 0) else (null_std if null_std == null_std else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    leak_suspected = bool(rule_a or rule_b)
    return PlaceboResult(float(true_ev), null_mean, null_std, ci, p_ge,
                         collapsed, leak_suspected, n_perm)


# ---------------------------------------------------------------------------
# Cluster-robust t-test (PRIMARY significance)
# ---------------------------------------------------------------------------

def _t_sf(t: float, df: float) -> float:
    """Upper-tail survival P(T > t) for Student-t with `df` dof, no SciPy.

    Uses the regularized incomplete beta via the continued fraction (Lentz).
    Returns NaN if df<=0. Accurate enough for p-value thresholds here.
    """
    if df is None or not (df == df) or df <= 0:
        return float("nan")
    x = df / (df + t * t)
    # I_x(df/2, 1/2); two-sided tail = I_x; one upper tail = 0.5*I_x for t>0.
    ib = _betai(df / 2.0, 0.5, x)
    half = 0.5 * ib
    return half if t > 0 else (1.0 - half)


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _betacf(a: float, b: float, x: float, itmax: int = 200, eps: float = 1e-12) -> float:
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for mloop in range(1, itmax + 1):
        m2 = 2 * mloop
        aa = mloop * (b - mloop) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + mloop) * (qab + mloop) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def cluster_robust_t_p(ev: float, cluster_se: float, n_clusters: int) -> dict:
    """Two-sided cluster-robust t-test on net EV/trade.

    t = ev / cluster_se,  df = n_clusters - 1. Returns {'t','df','p_two_sided'}.
    p is NaN when the SE is unusable or df<1 (then the dart cannot be 'significant').
    """
    df = (n_clusters - 1) if n_clusters else 0
    if (cluster_se is None or not (cluster_se == cluster_se) or cluster_se <= 0
            or df < 1 or ev != ev):
        return {"t": float("nan"), "df": float(df), "p_two_sided": float("nan")}
    t = ev / cluster_se
    p = 2.0 * _t_sf(abs(t), df)
    p = float(min(max(p, 0.0), 1.0))
    return {"t": float(t), "df": float(df), "p_two_sided": p}


# ---------------------------------------------------------------------------
# Benjamini-Hochberg FDR control
# ---------------------------------------------------------------------------

def bh_adjust(pvalues, alpha: float = 0.10):
    """Benjamini-Hochberg step-up FDR.

    Parameters
    ----------
    pvalues : list/array of per-dart p-values (e.g. placebo one-sided p, or a
              cluster-robust test p). NaNs are treated as p=1 (non-significant).
    alpha   : target false discovery rate.

    Returns dict with:
      qvalues   : BH-adjusted p-values (same order as input)
      reject    : boolean mask, True where the dart is significant at FDR<=alpha
      threshold : the largest raw p that is rejected (or None)
    """
    p = np.array([1.0 if (x is None or np.isnan(x)) else float(x) for x in pvalues],
                 dtype=float)
    m = len(p)
    if m == 0:
        return {"qvalues": [], "reject": [], "threshold": None}
    order = np.argsort(p)
    ranked = p[order]
    # BH critical values
    crit = (np.arange(1, m + 1) / m) * alpha
    below = ranked <= crit
    if below.any():
        kmax = np.max(np.where(below)[0])
        thresh = ranked[kmax]
        reject_sorted = np.arange(m) <= kmax
    else:
        thresh = None
        reject_sorted = np.zeros(m, dtype=bool)
    # q-values (monotone from the largest rank down)
    q_sorted = ranked * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0, 1)

    qvalues = np.empty(m)
    reject = np.empty(m, dtype=bool)
    qvalues[order] = q_sorted
    reject[order] = reject_sorted
    return {
        "qvalues": qvalues.tolist(),
        "reject": reject.tolist(),
        "threshold": (None if thresh is None else float(thresh)),
    }
