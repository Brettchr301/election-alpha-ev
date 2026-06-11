"""
engine_ext.py -- Extension of engine.py to support the FROZEN ~200-config
universe (config/universe_200.json). Adds the new pre-registered families on
top of F1..F5 already in engine.py:

  F7  extreme-favorite carry / sell-insurance   (per-market)
  F8  cross-market relative-value / pairs         (per race_group, cointegration)
  F9  lead-lag                                    (per race_group, liquid leg leads)
  F10 term-structure / calendar spreads           (per-market, near vs far horizon)
  F11 volatility regimes                          (per-market)
  F13 round-number / threshold behavior           (per-market)
  F14 resolution-bracket relative-value           (per race_group, smoothing)
  F15 ML return-prediction / stat-arb             (per-market, train-fit, walk-forward)

DEFERRED (no data): F12 polls-vs-market, F16 smart-money/flow.
DROPPED: F6 calendar/event-windows (no extra event dates).

INTEGRITY (same rules as engine.py):
  * `outcome` only ever settles a trade; never a signal/param/feature.
  * No look-ahead: a signal at as_of t uses only rows with as_of<=t. ML models
    are FIT on TRAIN cycles only and only PREDICT on the held-out cycle, using
    features built from the path up to (and including) the entry bar.
  * Cross-market families use the partner leg's price only up to the entry bar.

This module reuses engine.py's Market/Signal/Trade/simulate_trade/metrics and
the walk-forward + control machinery, extending the grid builder and adding a
group-aware + train-aware run path.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

import engine as E
from engine import (Market, Signal, Trade, simulate_trade, compute_metrics,
                    Metrics, CYCLES, TRAIN_TEST_SPLITS, _side_price,
                    _idx_at_or_after_day, _idx_nearest_day, KELLY_CAP)

UNIVERSE_PATH = Path(
    r"./strategy/config/universe_200.json")


# ===========================================================================
# Helpers: per-market path features (no look-ahead -- all use price[:t+1])
# ===========================================================================
def _trailing_vol(m: Market, t: int, win: float) -> float:
    """Std of daily price changes over the trailing `win` days ending at t."""
    start_day = m.days[t] - win
    b = np.searchsorted(m.days, start_day, side="left")
    if t - b < 2:
        return 0.0
    seg = m.price[b:t + 1]
    d = np.diff(seg)
    return float(d.std(ddof=1)) if len(d) > 1 else 0.0


def _vol_terciles(markets: Sequence[Market], win: float) -> tuple[float, float]:
    """Cross-sectional 33/66 percentile cuts of per-market entry-time vol, used
    to label low/high regimes. Computed ONCE on the provided markets (train)."""
    vols = []
    for m in markets:
        t = len(m.price) // 2
        vols.append(_trailing_vol(m, t, win))
    vols = np.array([v for v in vols if v > 0])
    if len(vols) < 3:
        return 0.0, 0.02
    return float(np.percentile(vols, 33)), float(np.percentile(vols, 66))


# ===========================================================================
# F7 extreme-favorite carry / sell-insurance
# ===========================================================================
def sig_F7(m: Market, threshold: float, exit_kind: str) -> list[Signal]:
    """First as_of where YES price >= threshold (p>=0.90): go LONG the favorite
    and carry (sell-insurance = collect the small drift to 1). Exit hold-to-res
    or at an inner T-k checkpoint (3 days before resolution) if available."""
    p = m.price
    hits = np.nonzero(p >= threshold)[0]
    if len(hits) == 0:
        return []
    i = int(hits[0])
    if exit_kind == "hold_to_resolution":
        return [Signal(i_entry=i, side="long", exit_kind="resolution")]
    # exit_Tk: 3 days before resolution (still pre-settlement); else settle.
    if not np.isnan(m.res_day):
        target = m.res_day - 3.0
        if target > m.days[i]:
            return [Signal(i_entry=i, side="long", exit_kind="inner_Tk",
                           exit_param=target)]
    return [Signal(i_entry=i, side="long", exit_kind="resolution")]


# ===========================================================================
# F10 term-structure / calendar spreads (per-market, near vs far horizon)
# ===========================================================================
def sig_F10(m: Market, near_T: int, far_T: int, side_kind: str) -> list[Signal]:
    """Same race, two horizons to election. Compare the price observed ~far_T
    days out to the price ~near_T days out (near is later/closer to event). If
    the price RISES from far->near (drift toward favorite), the term structure
    is upward-sloping. side 'long_near': buy at the near horizon following the
    slope (long if rose, else skip); 'short_near': fade it (buy complement).
    Entry at the near horizon bar; hold to resolution. Needs election_date."""
    if np.isnan(m.elec_day):
        return []
    i_far = _idx_nearest_day(m, m.elec_day - far_T)
    i_near = _idx_nearest_day(m, m.elec_day - near_T)
    if i_far is None or i_near is None or i_near <= i_far:
        return []
    # tolerance so we don't grab wildly-off points
    if abs(m.days[i_far] - (m.elec_day - far_T)) > max(10.0, 0.4 * far_T):
        return []
    if abs(m.days[i_near] - (m.elec_day - near_T)) > max(7.0, 0.4 * near_T):
        return []
    slope = m.price[i_near] - m.price[i_far]
    if abs(slope) < 0.03:
        return []
    rose = slope > 0
    if side_kind == "long_near":
        side = "long" if rose else "short"
    else:  # short_near (fade the slope)
        side = "short" if rose else "long"
    return [Signal(i_entry=i_near, side=side, exit_kind="resolution")]


# ===========================================================================
# F11 volatility regimes
# ===========================================================================
def sig_F11(m: Market, vol_win: int, regime: str, action: str,
            cut_lo: float, cut_hi: float) -> list[Signal]:
    """Classify the market at its mid-path entry bar by trailing vol vs the
    train-derived terciles. In the matching regime, either CARRY (follow the
    current favorite, hold-to-res) or BREAKOUT (follow the last vol_win move).
    cut_lo/cut_hi are train-estimated regime cuts passed in."""
    n = len(m.price)
    if n < 4:
        return []
    t = n // 2  # mid-path entry bar (deterministic, no outcome use)
    v = _trailing_vol(m, t, vol_win)
    is_low = v <= cut_lo
    is_high = v >= cut_hi
    if regime == "low" and not is_low:
        return []
    if regime == "high" and not is_high:
        return []
    p = m.price
    if action == "carry":
        side = "long" if p[t] >= 0.5 else "short"
        return [Signal(i_entry=t, side=side, exit_kind="resolution")]
    # breakout: follow the move over the trailing vol_win days
    back_day = m.days[t] - vol_win
    b = np.searchsorted(m.days, back_day, side="right") - 1
    if b < 0:
        return []
    mv = p[t] - p[b]
    if abs(mv) < 0.03:
        return []
    side = "long" if mv > 0 else "short"
    return [Signal(i_entry=t, side=side, exit_kind="fixed_H", exit_param=14)]


# ===========================================================================
# F13 round-number / threshold behavior
# ===========================================================================
def sig_F13(m: Market, level: float, mode: str, H: int) -> list[Signal]:
    """First crossing of a round level (0.50 or 0.90). mode 'stick': price tends
    to hover at the level -> fade the approach (bet it stalls); 'break': price
    that crosses keeps going -> follow. Entry at the crossing bar; fixed-H exit."""
    p = m.price
    n = len(p)
    for t in range(1, n):
        prev, cur = p[t - 1], p[t]
        crossed_up = prev < level <= cur
        crossed_dn = prev > level >= cur
        if not (crossed_up or crossed_dn):
            continue
        if mode == "break":
            side = "long" if crossed_up else "short"
        else:  # stick: fade the cross (expect mean-revert to/through level)
            side = "short" if crossed_up else "long"
        return [Signal(i_entry=t, side=side, exit_kind="fixed_H", exit_param=H)]
    return []


# ===========================================================================
# Cross-market families: group abstraction
# ===========================================================================
@dataclass
class GroupTrade:
    """A cross-market signal binds to ONE leg's market (the one we trade) plus a
    concrete Signal. We trade a single leg per signal so simulate_trade applies."""
    market: Market
    signal: Signal


def _build_groups(markets: Sequence[Market]) -> dict[str, list[Market]]:
    groups: dict[str, list[Market]] = {}
    for m in markets:
        groups.setdefault(m.race_group_id, []).append(m)
    return groups


def _liquidity_rank(m: Market) -> int:
    """Proxy liquidity by number of observations (more daily quotes = more liquid
    leg). Used to pick the leading leg for lead-lag and the 'rich' leg for pairs."""
    return len(m.price)


def _common_grid(a: Market, b: Market):
    """Return (days, pa, pb) interpolated onto a's day grid where both have data
    (only up to the min of both last days). Look-ahead safe per-bar (we only ever
    USE values at-or-before an entry bar)."""
    lo = max(a.days[0], b.days[0])
    hi = min(a.days[-1], b.days[-1])
    if hi - lo < 3:
        return None
    grid = a.days[(a.days >= lo) & (a.days <= hi)]
    if len(grid) < 4:
        return None
    pb = np.interp(grid, b.days, b.price)
    pa = np.interp(grid, a.days, a.price)
    return grid, pa, pb


def sig_group_F8(group: list[Market], z_entry: float, horizon: int,
                 exit_kind: str) -> list[GroupTrade]:
    """Pairs / relative-value within a race_group. Take the two most-observed
    legs; build the spread s = pa - pb on the common day grid; z-score it on a
    trailing window. When |z| >= z_entry, bet on convergence: if spread too HIGH
    (z>0) short the rich leg a / long b... but we trade ONE leg: short a (buy NO)
    if z>0, long a if z<0. Exit: 'converge' at fixed horizon, or hold leg-a to res.
    """
    if len(group) < 2:
        return []
    legs = sorted(group, key=_liquidity_rank, reverse=True)
    a, b = legs[0], legs[1]
    cg = _common_grid(a, b)
    if cg is None:
        return []
    grid, pa, pb = cg
    spread = pa - pb
    win = 14
    out: list[GroupTrade] = []
    for t in range(win, len(grid)):
        seg = spread[t - win:t]  # strictly trailing -> no look-ahead
        mu, sd = seg.mean(), seg.std(ddof=1)
        if sd < 1e-6:
            continue
        z = (spread[t] - mu) / sd
        if abs(z) < z_entry:
            continue
        # map grid index t back to a's nearest bar
        ia = _idx_nearest_day(a, grid[t])
        if ia is None or ia >= len(a.price):
            continue
        side = "short" if z > 0 else "long"  # converge: fade the rich leg a
        if exit_kind == "hold_res":
            out.append(GroupTrade(a, Signal(i_entry=ia, side=side,
                                            exit_kind="resolution")))
        else:  # converge: fixed horizon exit
            out.append(GroupTrade(a, Signal(i_entry=ia, side=side,
                                            exit_kind="fixed_H",
                                            exit_param=float(horizon))))
        break  # one pair-trade per group (first qualifying)
    return out


def sig_group_F9(group: list[Market], lag: int, move: float,
                 exit_kind: str) -> list[GroupTrade]:
    """Lead-lag: the MOST-liquid leg (leader) makes a move of >= `move` over `lag`
    days; we trade the LAGGING leg in the same direction `lag` days later. Uses
    only leader prices up to the trigger bar; enters the laggard at the next bar."""
    if len(group) < 2:
        return []
    legs = sorted(group, key=_liquidity_rank, reverse=True)
    leader = legs[0]
    laggard = legs[1]
    out: list[GroupTrade] = []
    for t in range(len(leader.days)):
        back_day = leader.days[t] - lag
        b = np.searchsorted(leader.days, back_day, side="right") - 1
        if b < 0 or leader.days[t] - leader.days[b] < lag * 0.5:
            continue
        mv = leader.price[t] - leader.price[b]
        if abs(mv) < move:
            continue
        # enter laggard at first bar at/after leader.days[t]
        il = _idx_at_or_after_day(laggard, leader.days[t])
        if il is None:
            continue
        side = "long" if mv > 0 else "short"
        if exit_kind == "hold_res":
            out.append(GroupTrade(laggard, Signal(i_entry=il, side=side,
                                                  exit_kind="resolution")))
        else:
            out.append(GroupTrade(laggard, Signal(i_entry=il, side=side,
                                                  exit_kind="fixed_H",
                                                  exit_param=14.0)))
        break
    return out


def sig_group_F14(group: list[Market], z_entry: float,
                  exit_kind: str) -> list[GroupTrade]:
    """Resolution-bracket relative-value. Within a mutually-exclusive race_group,
    the YES prices of the brackets SHOULD sum to ~1. When a single bracket's price
    deviates from its 'fair' share (= its price / sum_of_group_prices) by a
    z-scored amount, fade the richest bracket (short it) / or the cheapest (long).
    We trade the single most-deviating leg at the entry bar."""
    if len(group) < 3:
        return []
    # common entry day: the median first-common day across legs
    # pick a snapshot day = the latest day where ALL legs have data
    lo = max(m.days[0] for m in group)
    hi = min(m.days[-1] for m in group)
    if hi - lo < 3:
        return []
    snap = lo + 0.6 * (hi - lo)  # interior snapshot (deterministic)
    prices, idxs = [], []
    for m in group:
        j = _idx_nearest_day(m, snap)
        if j is None:
            return []
        prices.append(m.price[j])
        idxs.append(j)
    prices = np.array(prices)
    tot = prices.sum()
    if tot <= 0:
        return []
    fair = prices / tot  # implied normalized distribution
    resid = prices - fair  # deviation from the sum-to-one normalized share
    sd = resid.std(ddof=1) if len(resid) > 1 else 0.0
    if sd < 1e-6:
        return []
    z = resid / sd
    k = int(np.argmax(np.abs(z)))
    if abs(z[k]) < z_entry:
        return []
    m_k = group[k]
    side = "short" if z[k] > 0 else "long"  # rich bracket -> short
    if exit_kind == "hold_res":
        return [GroupTrade(m_k, Signal(i_entry=idxs[k], side=side,
                                       exit_kind="resolution"))]
    return [GroupTrade(m_k, Signal(i_entry=idxs[k], side=side,
                                   exit_kind="fixed_H", exit_param=14.0))]


# ===========================================================================
# F15 ML return-prediction / stat-arb (train-fit, strict walk-forward)
# ===========================================================================
def _path_features(m: Market, t: int) -> Optional[np.ndarray]:
    """Features at bar t from ONLY price[:t+1] (no look-ahead, no outcome).
    [price, 1d chg, 3d chg, 7d chg, trailing 7d vol, dist-from-0.5, days-elapsed]"""
    p = m.price
    if t < 1:
        return None
    def chg(days):
        b = np.searchsorted(m.days, m.days[t] - days, side="right") - 1
        if b < 0:
            return 0.0
        return p[t] - p[b]
    feats = np.array([
        p[t],
        chg(1), chg(3), chg(7),
        _trailing_vol(m, t, 7.0),
        abs(p[t] - 0.5),
        m.days[t],
    ], dtype=float)
    if not np.all(np.isfinite(feats)):
        return None
    return feats


def _build_ml_dataset(markets: Sequence[Market], horizon: int):
    """Build (X, y) where y = forward price CHANGE over `horizon` days. Uses
    price only (outcome NEVER touched). One sample per interior bar that has a
    forward bar `horizon` days later."""
    X, y = [], []
    for m in markets:
        for t in range(1, len(m.price) - 1):
            jt = _idx_at_or_after_day(m, m.days[t] + horizon, start=t + 1)
            if jt is None:
                continue
            f = _path_features(m, t)
            if f is None:
                continue
            X.append(f)
            y.append(m.price[jt] - m.price[t])
    if not X:
        return None, None
    return np.array(X), np.array(y)


def _fit_ml(model_name: str, X, y):
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    if model_name == "ridge":
        mdl = Pipeline([("sc", StandardScaler()),
                        ("m", Ridge(alpha=1.0, random_state=0))])
    elif model_name == "gbm":
        mdl = GradientBoostingRegressor(n_estimators=120, max_depth=3,
                                        learning_rate=0.05, random_state=0)
    else:  # rf
        mdl = RandomForestRegressor(n_estimators=120, max_depth=6,
                                    n_jobs=-1, random_state=0)
    mdl.fit(X, y)
    return mdl


def sig_F15_predict(m: Market, model, horizon: int, pred_thr: float) -> list[Signal]:
    """Using a TRAIN-fit `model`, at the first interior bar whose predicted
    forward move exceeds +/-pred_thr, trade the predicted direction; exit at
    +horizon days (fixed_H)."""
    if model is None:
        return []
    for t in range(1, len(m.price) - 1):
        f = _path_features(m, t)
        if f is None:
            continue
        pred = float(model.predict(f.reshape(1, -1))[0])
        if abs(pred) < pred_thr:
            continue
        side = "long" if pred > 0 else "short"
        return [Signal(i_entry=t, side=side, exit_kind="fixed_H",
                       exit_param=float(horizon))]
    return []


# ===========================================================================
# Unified config -> runnable strategy
# ===========================================================================
@dataclass
class UConfig:
    config_id: int
    family: str
    name: str
    sizing: str
    params: dict

    def key(self) -> str:
        ps = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.family}|{ps}|{self.sizing}|id{self.config_id}"


def load_universe(path: Path = UNIVERSE_PATH) -> tuple[list[UConfig], dict]:
    u = json.loads(Path(path).read_text(encoding="utf-8"))
    cfgs = [UConfig(c["config_id"], c["family"], c["name"], c["sizing"], c["params"])
            for c in u["configs"]]
    return cfgs, u


PER_MARKET = {"F1", "F2", "F3", "F4", "F5", "F7", "F10", "F11", "F13", "F15"}
GROUP_FAMS = {"F8", "F9", "F14"}


def _per_market_sig_fn(cfg: UConfig, ctx: dict) -> Callable[[Market], list[Signal]]:
    """Bind a per-market family config to a market->signals function. `ctx`
    carries train-derived params (vol cuts, fitted ML model)."""
    p = cfg.params
    f = cfg.family
    if f == "F1":
        return lambda m: E.sig_F1(m, p["threshold"], p["side"])
    if f == "F2":
        return lambda m: E.sig_F2(m, p["entry_T"], p["side"], p["band"], p["exit"])
    if f == "F3":
        ex = "fixed_H" if p["exit"] == "fixed_H" else "reversal_stop"
        return lambda m: E.sig_F3(m, p["L"], p["m"], p["H"], ex)
    if f == "F4":
        ex = "fixed_H" if p["exit"] == "fixed_H" else "partial_revert"
        return lambda m: E.sig_F4(m, p["L"], p["m"], p["H"], ex)
    if f == "F5":
        return lambda m: E.sig_F5(m, p["W"], p["eps"], p["D"])
    if f == "F7":
        return lambda m: sig_F7(m, p["threshold"], p["exit"])
    if f == "F10":
        return lambda m: sig_F10(m, p["near_T"], p["far_T"], p["side"])
    if f == "F11":
        lo, hi = ctx.get("vol_cuts", {}).get(p["vol_win"], (0.0, 0.02))
        return lambda m: sig_F11(m, p["vol_win"], p["regime"], p["action"], lo, hi)
    if f == "F13":
        return lambda m: sig_F13(m, p["level"], p["mode"], p["H"])
    if f == "F15":
        model = ctx.get("ml_models", {}).get((p["model"], p["horizon"]))
        return lambda m: sig_F15_predict(m, model, p["horizon"], p["pred_thr"])
    raise ValueError(f"not a per-market family: {f}")


def _run_config(cfg: UConfig, markets: Sequence[Market], ctx: dict,
                kelly_edge: Optional[float]) -> list[Trade]:
    trades: list[Trade] = []
    if cfg.family in PER_MARKET:
        sig_fn = _per_market_sig_fn(cfg, ctx)
        for m in markets:
            for sig in sig_fn(m):
                size = _size_for(cfg, m, sig, kelly_edge)
                if size <= 0:
                    continue
                tr = simulate_trade(m, sig, size=size)
                if tr is not None:
                    trades.append(tr)
    else:  # group families
        groups = _build_groups(markets)
        p = cfg.params
        for gid, grp in groups.items():
            if cfg.family == "F8":
                gts = sig_group_F8(grp, p["z_entry"], p["horizon"], p["exit"])
            elif cfg.family == "F9":
                gts = sig_group_F9(grp, p["lag"], p["move"], p["exit"])
            else:  # F14
                gts = sig_group_F14(grp, p["z_entry"], p["exit"])
            for gt in gts:
                size = _size_for(cfg, gt.market, gt.signal, kelly_edge)
                if size <= 0:
                    continue
                tr = simulate_trade(gt.market, gt.signal, size=size)
                if tr is not None:
                    trades.append(tr)
    return trades


def _size_for(cfg: UConfig, m: Market, sig: Signal,
              kelly_edge: Optional[float]) -> float:
    if cfg.sizing == "flat":
        return 1.0
    if kelly_edge is None or kelly_edge <= 0:
        return 0.0
    q = _side_price(m.price[sig.i_entry], sig.side)
    if q <= 0 or q >= 1:
        return 0.0
    p_win = min(max(q + kelly_edge, 0.0), 0.999)
    f_full = (p_win - q) / (1.0 - q)
    f = max(0.0, min(f_full, 1.0)) * KELLY_CAP
    return f / q


# ===========================================================================
# Train context (vol cuts + ML models) -- built on TRAIN cycles ONLY
# ===========================================================================
def build_train_context(cfgs: Sequence[UConfig],
                        train_markets: Sequence[Market]) -> dict:
    ctx: dict = {"vol_cuts": {}, "ml_models": {}}
    # vol cuts for F11 (one per vol_win used)
    vol_wins = {c.params["vol_win"] for c in cfgs if c.family == "F11"}
    for vw in vol_wins:
        ctx["vol_cuts"][vw] = _vol_terciles(train_markets, float(vw))
    # ML models for F15 (one per (model, horizon))
    ml_keys = {(c.params["model"], c.params["horizon"]) for c in cfgs
               if c.family == "F15"}
    for (mname, hz) in ml_keys:
        X, y = _build_ml_dataset(train_markets, hz)
        if X is not None and len(X) >= 50:
            try:
                ctx["ml_models"][(mname, hz)] = _fit_ml(mname, X, y)
            except Exception:
                ctx["ml_models"][(mname, hz)] = None
        else:
            ctx["ml_models"][(mname, hz)] = None
    return ctx


def estimate_train_edge_cfg(cfg: UConfig, train_markets: Sequence[Market],
                            ctx: dict) -> float:
    flat = UConfig(cfg.config_id, cfg.family, cfg.name, "flat", cfg.params)
    trs = _run_config(flat, train_markets, ctx, kelly_edge=None)
    if not trs:
        return 0.0
    return max(0.0, min(float(np.mean([t.ret for t in trs])), 0.5))


# ===========================================================================
# Walk-forward over the universe
# ===========================================================================
def walk_forward_universe(cfgs: Sequence[UConfig], markets: Sequence[Market],
                          verbose: bool = False) -> dict:
    by_cycle = {c: [m for m in markets if m.cycle == c] for c in CYCLES}
    results: dict = {c.key(): {} for c in cfgs}
    oos_trades: dict = {c.key(): [] for c in cfgs}

    for split in TRAIN_TEST_SPLITS:
        train_ms = [m for cc in split["train"] for m in by_cycle[cc]]
        test_c = split["test"]
        test_ms = by_cycle[test_c]
        if verbose:
            print(f"  [WF] train={split['train']} test={test_c}: "
                  f"{len(train_ms)} train / {len(test_ms)} test markets", flush=True)
        ctx = build_train_context(cfgs, train_ms)
        for cfg in cfgs:
            edge = None
            if cfg.sizing == "frac_kelly":
                edge = estimate_train_edge_cfg(cfg, train_ms, ctx)
            trs = _run_config(cfg, test_ms, ctx, kelly_edge=edge)
            results[cfg.key()][test_c] = compute_metrics(trs)
            oos_trades[cfg.key()].extend(trs)
    return {"per_cycle_metrics": results, "oos_trades": oos_trades}


# ===========================================================================
# CONTROLS over the FULL universe (no-skill + placebo)
# ===========================================================================
def verify_controls_universe(markets: Optional[Sequence[Market]] = None,
                             n_shuffles: int = 60, seed: int = 12345) -> dict:
    """(a) no-skill random/flat -> EV ~ 0 (<=0 after fees).
       (b) placebo: shuffle outcome within race_group_id -> every ENABLED family's
           pooled EV collapses to ~0 (95% CI contains 0)."""
    if markets is None:
        print("[controls] loading markets ...", flush=True)
        markets = E.load_markets()
    rng = np.random.default_rng(seed)
    cfgs, _u = load_universe()
    fams = sorted({c.family for c in cfgs})
    print(f"[controls] {len(markets)} markets, N={len(cfgs)} enabled configs, "
          f"families={fams}", flush=True)

    # (a) no-skill random-flat
    rc = E.random_flat_control(markets, rng)
    rc_net = np.array([t.net_pnl for t in rc])
    rc_ret = np.array([t.ret for t in rc])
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
    print(f"  n_trades           = {a['n_trades']}")
    print(f"  mean NET EV / bet  = {a['mean_net_ev_per_bet']:+.5f} USD")
    print(f"  mean NET return    = {a['mean_net_ret']:+.5f}")
    print(f"  boot 95% CI EV/bet = [{a['boot_ci_lo']:+.5f}, {a['boot_ci_hi']:+.5f}]")
    print(f"  ~0 (CI contains 0)?: {a['ci_contains_zero']}  (fees -> true EV <= 0)")

    # (b) placebo: pool ALL configs per family (flat variant), shuffle outcomes.
    flat_by_fam: dict[str, list[UConfig]] = {}
    for c in cfgs:
        # use the flat representation so the placebo isn't muted by kelly=0 edges
        fc = UConfig(c.config_id, c.family, c.name, "flat", c.params)
        flat_by_fam.setdefault(c.family, []).append(fc)

    # pre-build a NEUTRAL ctx on the REAL markets (vol cuts / ML fit are price-only,
    # so they're identical under outcome shuffling -> fine to fit once on real px).
    base_ctx = build_train_context(cfgs, markets)

    dist: dict[str, list[float]] = {f: [] for f in fams}
    print(f"\n=== CONTROL (b): placebo (outcome shuffled within race_group_id, "
          f"{n_shuffles} shuffles) ===", flush=True)
    for s in range(n_shuffles):
        sm = E.shuffle_outcomes_within_group(markets, rng)
        for f in fams:
            allnet = []
            for cfg in flat_by_fam[f]:
                trs = _run_config(cfg, sm, base_ctx, kelly_edge=None)
                allnet.extend(t.net_pnl for t in trs)
            dist[f].append(float(np.mean(allnet)) if allnet else 0.0)
        if verbose and (s + 1) % 10 == 0:
            print(f"    placebo shuffle {s + 1}/{n_shuffles}", flush=True)

    pb: dict = {}
    for f in fams:
        arr = np.array(dist[f])
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        pb[f] = {"mean_ev": float(arr.mean()), "ci_lo": lo, "ci_hi": hi,
                 "contains_zero": bool(lo <= 0 <= hi)}
        print(f"  {f}: mean EV/bet={pb[f]['mean_ev']:+.6f}  "
              f"95% CI=[{lo:+.6f},{hi:+.6f}]  collapses~0? {pb[f]['contains_zero']}")
    all_collapse = all(v["contains_zero"] for v in pb.values())
    print(f"\n  ALL enabled families collapse to ~0 under placebo? {all_collapse}")
    if not all_collapse:
        print("  *** WARNING: a family does NOT collapse -> ENGINE MAY LEAK. ***")

    return {"no_skill": a, "placebo": pb, "all_collapse": all_collapse,
            "n_configs": len(cfgs), "families": fams}


if __name__ == "__main__":
    verify_controls_universe(verbose=True)
