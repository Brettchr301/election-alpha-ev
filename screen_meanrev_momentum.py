"""
screen_meanrev_momentum.py -- Parameterized executor for the
"mean-reversion-momentum" family (registry classes: mean-reversion + momentum).

ONE vectorized engine maps each variant's params -> a canonical trades frame,
then reuses dartboard.score.score_trades + dartboard.stats.cluster_robust_t_p
so EV / CI / cluster-robust-t / placebo are computed IDENTICALLY to the harness,
on the DISCOVERY partition of split_full.parquet, clustered by the canonical
cluster_id (rmv2::<race_key>).

Data substrate: daily price panel (resolved_markets_v2 + market_outcomes_v2),
real-money only, resampled to one obs per (market, day) = last quote of the day.
Each market's resolved YES label is held to settlement (score_trades settles).

Signal primitives (all per-market time series, in chronological order):
  p_t  : daily YES price (clipped to [0.02,0.98])
  x_t  : logit(p_t) = log(p/(1-p))
  r_t  : logit return = x_t - x_{t-1}
We build ONE long frame of (market, day, p, x, r, rolling stats, ...) then each
variant is a vectorized boolean ENTRY mask + a side rule. We take ONE bet per
market per signal-trigger (first trigger per market by default for the "one bet
per race" registry convention; cross-sectional variants take per-rebal bets).

Placebo: relabel yes_label within cycle at the MARKET level, re-run the SAME
executor, recompute EV under the harness scorer; leak rules copied verbatim from
dartboard.stats (rule_a within cluster_se; rule_b >=0.5*|true_ev| same sign).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dartboard.score import score_trades, _cluster_bootstrap_ci  # noqa: E402
from dartboard.stats import cluster_robust_t_p  # noqa: E402

SEED = 20260605
PLO, PHI = 0.02, 0.98


# ---------------------------------------------------------------------------
# Data: discovery daily panel
# ---------------------------------------------------------------------------

def load_daily_discovery() -> pd.DataFrame:
    rm = pd.read_parquet(ROOT / "data" / "resolved_markets_v2.parquet")
    mo = pd.read_parquet(ROOT / "data" / "market_outcomes_v2.parquet")[
        ["canonical_market_uid", "yes_label"]
    ]
    df = rm.merge(mo, on="canonical_market_uid", how="inner")
    df = df[~df["is_play_money"].astype(bool)].copy()      # real-money only

    sf = pd.read_parquet(ROOT / "dartboard" / "split_full.parquet")
    asg = dict(zip(sf["cluster_id"], sf["split"]))
    df["cluster_id"] = "rmv2::" + df["race_key"].astype(str)
    df["split"] = df["cluster_id"].map(asg)
    df = df[df["split"] == "discovery"].copy()

    df["as_of"] = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df = df.dropna(subset=["as_of", "yes_price"])
    df["day"] = df["as_of"].dt.floor("D")
    # daily obs = LAST quote of each (market, day)
    df = df.sort_values("as_of")
    daily = df.groupby(["canonical_market_uid", "day"], as_index=False).tail(1)

    daily = daily.rename(columns={"race_key": "race_cluster"})
    daily["venue"] = daily["platform"].map(
        {"polymarket": "polymarket", "polymarket_gh": "polymarket",
         "predictit": "predictit", "kalshi": "kalshi", "manifold": "manifold"}
    ).fillna(daily["platform"].astype(str).str.lower())
    daily["p"] = daily["yes_price"].astype(float).clip(PLO, PHI)
    daily["x"] = np.log(daily["p"] / (1.0 - daily["p"]))
    daily = daily.sort_values(["canonical_market_uid", "day"]).reset_index(drop=True)
    return daily


# ---------------------------------------------------------------------------
# Per-market rolling feature engine (vectorized via groupby transforms)
# ---------------------------------------------------------------------------

def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    g = d.groupby("canonical_market_uid", sort=False)
    d["x_lag1"] = g["x"].shift(1)
    d["r"] = d["x"] - d["x_lag1"]
    d["t_idx"] = g.cumcount()
    d["n_obs"] = g["x"].transform("size")
    # cross-sectional mean logit per day (for idio variants)
    d["x_xmean_day"] = d.groupby("day")["x"].transform("mean")
    return d


def _roll(g, col, win, fn):
    return g[col].transform(lambda s: getattr(s.rolling(win, min_periods=max(3, win // 2)), fn)())


# ---------------------------------------------------------------------------
# Trades frame builder
# ---------------------------------------------------------------------------

def _mk_trades(rows: pd.DataFrame, side, strat: str) -> pd.DataFrame:
    if rows is None or len(rows) == 0:
        return pd.DataFrame(columns=[
            "trade_id", "market_uid", "race_cluster", "entry_as_of",
            "entry_price", "side", "size", "venue", "resolved_outcome"])
    n = len(rows)
    side_arr = side if not isinstance(side, str) else np.array([side] * n)
    out = pd.DataFrame({
        "trade_id": [f"{strat}|{mu}|{d}" for mu, d in
                     zip(rows["canonical_market_uid"], rows["day"])],
        "market_uid": rows["canonical_market_uid"].values,
        "race_cluster": rows["race_cluster"].values,
        "entry_as_of": rows["as_of"].values,
        "entry_price": rows["yes_price"].astype(float).clip(0, 1).values,
        "side": side_arr,
        "size": 1.0,
        "venue": rows["venue"].values,
        "resolved_outcome": rows["resolved_outcome_settle"].astype(int).values,
    })
    return out


def _first_per_market(rows: pd.DataFrame) -> pd.DataFrame:
    """One bet per race: keep earliest triggered day per market."""
    return rows.sort_values(["canonical_market_uid", "day"]).groupby(
        "canonical_market_uid", as_index=False).first() if len(rows) else rows


# ---------------------------------------------------------------------------
# VARIANT EXECUTORS  -> each returns a canonical trades frame
# Each takes the feature frame `d` (already carries resolved_outcome_settle).
# Side convention: 'YES'/'NO' = side being bought.
# ---------------------------------------------------------------------------

def ex_logit_reversion(d, L=20, K=2.0, frac=0.5, one_per=True, **kw):
    """daily_logit_reversion_z family (299/300): fade |z|>=K logit jump."""
    g = d.groupby("canonical_market_uid", sort=False)
    std = _roll(g, "r", L, "std")
    z = d["r"] / std.replace(0, np.nan)
    trig = (z.abs() >= K) & d["r"].notna() & z.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "lrev")
    # fade: r>0 (price jumped up) -> buy NO ; r<0 -> buy YES
    side = np.where(rows["r"] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "lrev")


def ex_ts_momentum(d, Lb=30, thr=0.4, one_per=True, **kw):
    """ts_momentum_winprob_trend (301/302): follow |mom|>=thr over Lb days."""
    g = d.groupby("canonical_market_uid", sort=False)
    mom = d["x"] - g["x"].shift(Lb)
    trig = (mom.abs() >= thr) & mom.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "tsmom")
    side = np.where(mom[trig] > 0, "YES", "NO")  # follow trend
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "tsmom")


def ex_xsection_rank(d, Lb=30, quantile=0.2, rebal=7, **kw):
    """ts_momentum_cross_sectional_rank (303): long top / short bottom mom quantile
    per rebal snapshot. Dollar-neutral -> both legs are YES/NO bets."""
    g = d.groupby("canonical_market_uid", sort=False)
    d = d.assign(mom=d["x"] - g["x"].shift(Lb))
    # rebal grid: keep days where t_idx % rebal == 0 (per-market cadence proxy)
    snap = d[(d["t_idx"] % rebal == 0) & d["mom"].notna()].copy()
    if snap.empty:
        return _mk_trades(snap, "YES", "xmom")
    # within each day, rank mom across markets
    snap["rk"] = snap.groupby("day")["mom"].rank(pct=True)
    longs = snap[snap["rk"] >= 1 - quantile].copy()
    shorts = snap[snap["rk"] <= quantile].copy()
    tL = _mk_trades(longs, "YES", "xmomL")
    tS = _mk_trades(shorts, "NO", "xmomS")
    return pd.concat([tL, tS], ignore_index=True)


def ex_bollinger(d, W=20, m=2.0, one_per=True, **kw):
    """bollinger_logit_band_reversion (304/305): fade band breaches of logit."""
    g = d.groupby("canonical_market_uid", sort=False)
    ma = _roll(g, "x", W, "mean")
    sd = _roll(g, "x", W, "std")
    upper = ma + m * sd
    lower = ma - m * sd
    above = d["x"] > upper
    below = d["x"] < lower
    trig = (above | below) & sd.notna() & (sd > 0)
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "boll")
    side = np.where(above[trig], "NO", "YES")  # above band -> fade down -> NO
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "boll")


def _rsi(series, P):
    delta = series.diff()
    up = delta.clip(lower=0)
    dn = -delta.clip(upper=0)
    rs = up.rolling(P, min_periods=max(2, P // 2)).mean() / \
        dn.rolling(P, min_periods=max(2, P // 2)).mean().replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def ex_rsi(d, P=14, ob=70, os=30, one_per=True, **kw):
    """rsi_logit_overbought_fade (306): fade RSI extremes on logit price."""
    rsi = d.groupby("canonical_market_uid", sort=False)["x"].transform(
        lambda s: _rsi(s, P))
    over = rsi >= ob
    under = rsi <= os
    trig = (over | under) & rsi.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "rsi")
    side = np.where(over[trig], "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "rsi")


def ex_donchian(d, W=20, min_gap=0.01, one_per=True, **kw):
    """breakout_momentum_donchian (308/309): buy on N-day high breakout (logit)."""
    g = d.groupby("canonical_market_uid", sort=False)
    hi = g["x"].transform(lambda s: s.rolling(W, min_periods=max(3, W // 2)).max().shift(1))
    lo = g["x"].transform(lambda s: s.rolling(W, min_periods=max(3, W // 2)).min().shift(1))
    up = (d["x"] > hi + min_gap)
    dn = (d["x"] < lo - min_gap)
    trig = (up | dn) & hi.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "donch")
    side = np.where(up[trig], "YES", "NO")  # breakout up -> follow -> YES
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "donch")


def ex_post_jump_reversion(d, J=0.06, one_per=True, **kw):
    """post_jump_reversion_decay (310): after a raw-price jump >=J, fade it."""
    g = d.groupby("canonical_market_uid", sort=False)
    dp = d["p"] - g["p"].shift(1)
    trig = (dp.abs() >= J) & dp.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "pjmp")
    side = np.where(dp[trig] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "pjmp")


def ex_macd(d, fast=12, slow=26, sig=9, one_per=True, **kw):
    """macd_logit_trend_follow (314): follow MACD>signal cross on logit."""
    def macd_sig(s):
        ef = s.ewm(span=fast, adjust=False).mean()
        es = s.ewm(span=slow, adjust=False).mean()
        macd = ef - es
        signal = macd.ewm(span=sig, adjust=False).mean()
        return macd - signal
    hist = d.groupby("canonical_market_uid", sort=False)["x"].transform(macd_sig)
    g = d.groupby("canonical_market_uid", sort=False)
    prev = g.cumcount()  # placeholder
    hist_prev = d.groupby("canonical_market_uid", sort=False)["x"].transform(
        lambda s: macd_sig(s).shift(1))
    cross_up = (hist > 0) & (hist_prev <= 0)
    cross_dn = (hist < 0) & (hist_prev >= 0)
    trig = (cross_up | cross_dn) & hist.notna() & hist_prev.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "macd")
    side = np.where(cross_up[trig], "YES", "NO")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "macd")


def ex_ewma_reversion(d, win=20, K=2.0, one_per=True, **kw):
    """ewma_mean_reversion_halflife (315): fade deviation from EWMA of logit."""
    g = d.groupby("canonical_market_uid", sort=False)
    ewm = g["x"].transform(lambda s: s.ewm(span=win, adjust=False).mean())
    sd = _roll(g, "x", win, "std")
    dev = (d["x"] - ewm) / sd.replace(0, np.nan)
    trig = (dev.abs() >= K) & dev.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "ewma")
    side = np.where(dev[trig] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "ewma")


def ex_kalman_trend(d, thr=1.0, one_per=True, **kw):
    """kalman_trend_state_momentum (316): proxy trend via short-vs-long EWMA slope;
    follow when standardized slope >= thr."""
    g = d.groupby("canonical_market_uid", sort=False)
    slope = g["x"].transform(lambda s: s.ewm(span=5, adjust=False).mean()
                             - s.ewm(span=20, adjust=False).mean())
    sd = _roll(g, "r", 20, "std")
    z = slope / sd.replace(0, np.nan)
    trig = (z.abs() >= thr) & z.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "kal")
    side = np.where(z[trig] > 0, "YES", "NO")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "kal")


def ex_idio_reversion(d, K=2.0, one_per=True, **kw):
    """vol_standardized_idio_reversion (317): fade idiosyncratic (cross-section
    demeaned) logit move standardized by own vol."""
    g = d.groupby("canonical_market_uid", sort=False)
    idio_r = d["r"] - (d["x_xmean_day"] - g["x_xmean_day"].shift(1))
    sd = _roll(g, "r", 20, "std")
    z = idio_r / sd.replace(0, np.nan)
    trig = (z.abs() >= K) & z.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "idio")
    side = np.where(z[trig] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "idio")


def ex_early_life_drift(d, m=0.3, **kw):
    """early_life_drift_continuation (318): in a market's first third of life,
    follow the sign of cumulative drift when |drift|>=m. One bet per market."""
    g = d.groupby("canonical_market_uid", sort=False)
    first_x = g["x"].transform("first")
    drift = d["x"] - first_x
    early = d["t_idx"] <= (d["n_obs"] // 3)
    trig = early & (drift.abs() >= m) & drift.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "early")
    side = np.where(drift[trig] > 0, "YES", "NO")
    rows = rows.assign(_side=side)
    rows = _first_per_market(rows)
    return _mk_trades(rows, rows["_side"].values, "early")


def ex_late_life_drift(d, entry_lo=0.4, entry_hi=0.6, **kw):
    """late_life_convergence_drift (319): in last third of life, follow drift
    toward 0/1 for markets currently mid-range (uncertainty resolving)."""
    g = d.groupby("canonical_market_uid", sort=False)
    late = d["t_idx"] >= (2 * d["n_obs"] // 3)
    midrange = (d["p"] >= entry_lo) & (d["p"] <= entry_hi)
    recent = d["x"] - g["x"].shift(3)
    trig = late & midrange & recent.notna() & (recent.abs() >= 0.2)
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "late")
    side = np.where(recent[trig] > 0, "YES", "NO")
    rows = rows.assign(_side=side)
    rows = _first_per_market(rows)
    return _mk_trades(rows, rows["_side"].values, "late")


def ex_fav_longshot_meanrev(d, lo=0.10, hi=0.90, **kw):
    """favorite_longshot_meanrev_extreme (320): on a quote at an extreme price,
    bet TOWARD the extreme (longshots revert toward 0, favorites toward 1).
    One bet per market at first extreme touch."""
    extreme_lo = d["p"] <= lo
    extreme_hi = d["p"] >= hi
    trig = extreme_lo | extreme_hi
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "favls")
    # longshot (p<=lo) -> revert down -> buy NO ; favorite (p>=hi) -> buy YES
    side = np.where(extreme_hi[trig], "YES", "NO")
    rows = rows.assign(_side=side)
    rows = _first_per_market(rows)
    return _mk_trades(rows, rows["_side"].values, "favls")


def ex_drift_exhaustion(d, S=5, Mmin=0.05, one_per=True, **kw):
    """drift_exhaustion_reversal (326): after S consecutive same-sign moves with
    cumulative magnitude >= Mmin, fade."""
    g = d.groupby("canonical_market_uid", sort=False)
    sign = np.sign(d["r"]).fillna(0)
    # run length of same sign via cumulative trick per market
    def runlen(s):
        out = np.zeros(len(s))
        cnt = 0
        prev = 0
        for i, v in enumerate(s.values):
            if v != 0 and v == prev:
                cnt += 1
            elif v != 0:
                cnt = 1
            else:
                cnt = 0
            out[i] = cnt
            prev = v
        return pd.Series(out, index=s.index)
    # vectorized run-length of same-sign moves per market
    s = np.sign(d["r"]).fillna(0)
    mid = d["canonical_market_uid"].values
    sv = s.values
    rl_arr = np.zeros(len(sv))
    cnt = 0
    prev_v = 0
    prev_m = None
    for i in range(len(sv)):
        m = mid[i]
        v = sv[i]
        if m != prev_m:
            cnt = 1 if v != 0 else 0
        elif v != 0 and v == prev_v:
            cnt += 1
        elif v != 0:
            cnt = 1
        else:
            cnt = 0
        rl_arr[i] = cnt
        prev_v = v
        prev_m = m
    rl = pd.Series(rl_arr, index=d.index)
    cummag = d["p"] - g["p"].shift(S)
    trig = (rl >= S) & (cummag.abs() >= Mmin) & cummag.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "exh")
    side = np.where(cummag[trig] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "exh")


def ex_stochastic(d, W=14, one_per=True, **kw):
    """stochastic_oscillator_reversion (331): fade %K extremes on logit price."""
    g = d.groupby("canonical_market_uid", sort=False)
    hi = g["x"].transform(lambda s: s.rolling(W, min_periods=max(3, W // 2)).max())
    lo = g["x"].transform(lambda s: s.rolling(W, min_periods=max(3, W // 2)).min())
    pctk = (d["x"] - lo) / (hi - lo).replace(0, np.nan)
    over = pctk >= 0.8
    under = pctk <= 0.2
    trig = (over | under) & pctk.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "stoch")
    side = np.where(over[trig], "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "stoch")


def ex_atr_channel(d, W=20, atr_mult=2.0, one_per=True, **kw):
    """atr_channel_trailing_trend (324): breakout of an ATR-width channel (proxy
    ATR by rolling std of raw price)."""
    g = d.groupby("canonical_market_uid", sort=False)
    ma = _roll(g, "p", W, "mean")
    atr = _roll(g, "p", W, "std")
    up = d["p"] > (ma + atr_mult * atr)
    dn = d["p"] < (ma - atr_mult * atr)
    trig = (up | dn) & atr.notna() & (atr > 0)
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "atr")
    side = np.where(up[trig], "YES", "NO")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "atr")


def ex_rsi_divergence(d, P=14, Lb=10, one_per=True, **kw):
    """rsi_logit_divergence_reversion (307): price new high but RSI lower high
    (bearish divergence) -> fade; symmetric bullish."""
    g = d.groupby("canonical_market_uid", sort=False)
    rsi = g["x"].transform(lambda s: _rsi(s, P))
    px_hi = g["x"].transform(lambda s: s.rolling(Lb, min_periods=3).max())
    rsi_hi = rsi.groupby(d["canonical_market_uid"]).transform(
        lambda s: s.rolling(Lb, min_periods=3).max())
    bear = (d["x"] >= px_hi) & (rsi < rsi_hi - 5) & rsi.notna()
    rows = d[bear].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "rsidiv")
    if one_per:
        rows = _first_per_market(rows.assign(_side="NO"))
    return _mk_trades(rows, "NO", "rsidiv")


def ex_garch_jump_reversion(d, K=2.5, one_per=True, **kw):
    """GARCH/EWMA idiosyncratic-jump reversion (511): EWMA-vol-standardized
    logit jump fade (EWMA variance proxy for GARCH)."""
    g = d.groupby("canonical_market_uid", sort=False)
    ewvar = g["r"].transform(lambda s: (s ** 2).ewm(span=20, adjust=False).mean())
    z = d["r"] / np.sqrt(ewvar.replace(0, np.nan))
    trig = (z.abs() >= K) & z.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "garch")
    side = np.where(z[trig] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "garch")


def ex_liquidity_staleness(d, gap_days=3, K=0.04, one_per=True, **kw):
    """Liquidity-staleness reversion (528): after a gap in quoting (stale book),
    the first move on re-quote overshoots -> fade it."""
    g = d.groupby("canonical_market_uid", sort=False)
    day_gap = (d["day"] - g["day"].shift(1)).dt.days
    move = d["p"] - g["p"].shift(1)
    trig = (day_gap >= gap_days) & (move.abs() >= K) & move.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "stale")
    side = np.where(move[trig] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "stale")


def ex_sweep_snapback(d, K=0.08, one_per=True, **kw):
    """Liquidity-shock sweep snapback reversion (555): a large single-day price
    sweep (>=K) snaps back -> fade the sweep, larger threshold than post_jump."""
    g = d.groupby("canonical_market_uid", sort=False)
    move = d["p"] - g["p"].shift(1)
    trig = (move.abs() >= K) & move.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "sweep")
    side = np.where(move[trig] > 0, "NO", "YES")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "sweep")


def ex_lifestage_oc_drift(d, m=0.3, **kw):
    """Life-stage-normalized opening-vs-closing drift (561): follow the sign of
    drift from the market's open, normalized by life-stage (use first-half obs)."""
    g = d.groupby("canonical_market_uid", sort=False)
    first_x = g["x"].transform("first")
    drift = d["x"] - first_x
    half = d["t_idx"] <= (d["n_obs"] // 2)
    trig = half & (drift.abs() >= m) & drift.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "lifedrift")
    side = np.where(drift[trig] > 0, "YES", "NO")
    rows = rows.assign(_side=side)
    rows = _first_per_market(rows)
    return _mk_trades(rows, rows["_side"].values, "lifedrift")


def ex_attention_decay_fade(d, K=0.06, one_per=True, **kw):
    """Attention-decay post-viral fade (572): after a large up-move (viral
    attention spike), fade as attention decays. Asymmetric: only fade up-spikes."""
    g = d.groupby("canonical_market_uid", sort=False)
    move = d["p"] - g["p"].shift(1)
    trig = (move >= K) & move.notna()  # up-spikes only
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "attn")
    if one_per:
        rows = _first_per_market(rows.assign(_side="NO"))
    return _mk_trades(rows, "NO", "attn")


def ex_ofi_momentum(d, Lb=2, thr=0.03, one_per=True, **kw):
    """Order-flow imbalance short-horizon momentum (526): on the daily panel we
    proxy OFI by the very-short-horizon signed price change (2-day) and FOLLOW
    it for short-horizon momentum. (Honest proxy; no real OFI on the panel.)"""
    g = d.groupby("canonical_market_uid", sort=False)
    chg = d["x"] - g["x"].shift(Lb)
    trig = (chg.abs() >= thr) & chg.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "ofi")
    side = np.where(chg[trig] > 0, "YES", "NO")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "ofi")


def ex_overnight_drift(d, thr=0.02, one_per=True, **kw):
    """overnight_drift_session proxy (312, panel): the prior day's late move tends
    to persist into the next session -> follow yesterday's move sign."""
    g = d.groupby("canonical_market_uid", sort=False)
    prev_move = g["r"].shift(0)  # r is already today's move; use prior r to predict
    prev_r = g["r"].shift(1)
    trig = (prev_r.abs() >= thr) & prev_r.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "overnight")
    side = np.where(prev_r[trig] > 0, "YES", "NO")
    if one_per:
        rows = rows.assign(_side=side)
        rows = _first_per_market(rows)
        side = rows["_side"].values
    return _mk_trades(rows, side, "overnight")


def ex_weekend_drift_reversion(d, W_thr=0.02, **kw):
    """weekend_drift_calendar_reversion proxy (313): fade the Friday->Monday
    move. On the daily panel, identify Monday obs whose move since prior obs
    spans a weekend and fade it."""
    g = d.groupby("canonical_market_uid", sort=False)
    dow = d["day"].dt.dayofweek
    prev_dow = g["day"].shift(1).dt.dayofweek
    move = d["p"] - g["p"].shift(1)
    spans_weekend = (dow <= 1) & (prev_dow >= 4)  # Mon/Tue after Fri/Sat/Sun
    trig = spans_weekend & (move.abs() >= W_thr) & move.notna()
    rows = d[trig].copy()
    if len(rows) == 0:
        return _mk_trades(rows, "YES", "weekend")
    side = np.where(move[trig] > 0, "NO", "YES")
    rows = rows.assign(_side=side)
    rows = _first_per_market(rows)
    return _mk_trades(rows, rows["_side"].values, "weekend")


# ---------------------------------------------------------------------------
# VARIANT TABLE: (registry_id, name, executor, params, used_intraday)
# Param grids expanded into concrete variants.
# ---------------------------------------------------------------------------

def variant_grid():
    V = []
    # 299 daily_logit_reversion_z  (L x K x frac)  -> represent core grid
    for L in (10, 20, 40):
        for K in (1.5, 2.0, 2.5):
            for frac in (0.5, 0.75):
                V.append((299, f"daily_logit_reversion_z_L{L}_K{K}_f{frac}",
                          ex_logit_reversion, dict(L=L, K=K, frac=frac)))
    # 300 tightK
    V.append((300, "daily_logit_reversion_z_tightK_L20_K3.0",
              ex_logit_reversion, dict(L=20, K=3.0, frac=0.6)))
    # 301 ts_momentum (Lb x thr x Hd) -> Hd folded into hold-to-resolution
    for Lb in (14, 30, 60):
        for thr in (0.2, 0.4, 0.6):
            V.append((301, f"ts_momentum_winprob_trend_Lb{Lb}_thr{thr}",
                      ex_ts_momentum, dict(Lb=Lb, thr=thr)))
    # 302 long lookback
    V.append((302, "ts_momentum_long_lb_Lb90_thr0.5",
              ex_ts_momentum, dict(Lb=90, thr=0.5)))
    # 303 cross-sectional rank
    for q in (0.2, 0.33):
        V.append((303, f"ts_momentum_xsection_rank_Lb30_q{q}",
                  ex_xsection_rank, dict(Lb=30, quantile=q, rebal=7)))
    # 304 bollinger (W x m)
    for W in (10, 20, 30):
        for m in (1.5, 2.0, 2.5):
            V.append((304, f"bollinger_logit_band_W{W}_m{m}",
                      ex_bollinger, dict(W=W, m=m)))
    # 305 bollinger squeeze (single)
    V.append((305, "bollinger_squeeze_W20_m2.0", ex_bollinger, dict(W=20, m=2.0)))
    # 306 rsi overbought fade (P x ob/os)
    for P in (7, 14):
        for ob, os in ((70, 30), (75, 25), (80, 20)):
            V.append((306, f"rsi_overbought_fade_P{P}_ob{ob}_os{os}",
                      ex_rsi, dict(P=P, ob=ob, os=os)))
    # 307 rsi divergence
    V.append((307, "rsi_divergence_reversion_P14_Lb10",
              ex_rsi_divergence, dict(P=14, Lb=10)))
    # 308 donchian (W x min_gap)
    for W in (10, 20, 40):
        for mg in (0.01, 0.02):
            V.append((308, f"breakout_donchian_W{W}_gap{mg}",
                      ex_donchian, dict(W=W, min_gap=mg)))
    # 309 donchian volconfirm (proxy = donchian, vol unavailable on panel)
    V.append((309, "breakout_donchian_volconfirm_W20",
              ex_donchian, dict(W=20, min_gap=0.01)))
    # 310 post jump reversion (J)
    for J in (0.04, 0.06, 0.08):
        V.append((310, f"post_jump_reversion_J{J}",
                  ex_post_jump_reversion, dict(J=J)))
    # 314 macd (fast x slow)
    for fast in (8, 12):
        for slow in (21, 26):
            V.append((314, f"macd_logit_trend_f{fast}_s{slow}",
                      ex_macd, dict(fast=fast, slow=slow, sig=9)))
    # 315 ewma reversion (win x K)
    for win in (20, 40):
        for K in (1.5, 2.0):
            V.append((315, f"ewma_mean_reversion_win{win}_K{K}",
                      ex_ewma_reversion, dict(win=win, K=K)))
    # 316 kalman trend (thr)
    for thr in (1.0, 1.5):
        V.append((316, f"kalman_trend_momentum_thr{thr}",
                  ex_kalman_trend, dict(thr=thr)))
    # 317 idio reversion (K)
    for K in (2.0, 2.5):
        V.append((317, f"vol_std_idio_reversion_K{K}",
                  ex_idio_reversion, dict(K=K)))
    # 318 early life drift (m)
    for m in (0.3, 0.5):
        V.append((318, f"early_life_drift_m{m}",
                  ex_early_life_drift, dict(m=m)))
    # 319 late life convergence
    V.append((319, "late_life_convergence_drift",
              ex_late_life_drift, dict(entry_lo=0.4, entry_hi=0.6)))
    # 320 favorite-longshot mean reversion (lo/hi)
    for lo, hi in ((0.05, 0.95), (0.10, 0.90)):
        V.append((320, f"favorite_longshot_meanrev_lo{lo}_hi{hi}",
                  ex_fav_longshot_meanrev, dict(lo=lo, hi=hi)))
    # 324 atr channel (W x atr_mult)
    for W in (20, 40):
        for am in (2.0, 3.0):
            V.append((324, f"atr_channel_trend_W{W}_m{am}",
                      ex_atr_channel, dict(W=W, atr_mult=am)))
    # 326 drift exhaustion (S x Mmin)
    for S in (4, 6):
        for Mmin in (0.05, 0.08):
            V.append((326, f"drift_exhaustion_reversal_S{S}_M{Mmin}",
                      ex_drift_exhaustion, dict(S=S, Mmin=Mmin)))
    # 331 stochastic oscillator
    V.append((331, "stochastic_oscillator_reversion_W14",
              ex_stochastic, dict(W=14)))
    # 511 garch jump reversion
    for K in (2.0, 2.5):
        V.append((511, f"garch_ewma_idio_jump_reversion_K{K}",
                  ex_garch_jump_reversion, dict(K=K)))
    # 526 OFI momentum proxy
    for thr in (0.03, 0.05):
        V.append((526, f"ofi_short_horizon_momentum_thr{thr}",
                  ex_ofi_momentum, dict(Lb=2, thr=thr)))
    # 528 liquidity-staleness reversion
    for gd in (2, 3):
        V.append((528, f"liquidity_staleness_reversion_gap{gd}",
                  ex_liquidity_staleness, dict(gap_days=gd, K=0.04)))
    # 555 sweep snapback
    for K in (0.06, 0.08):
        V.append((555, f"liquidity_shock_sweep_snapback_K{K}",
                  ex_sweep_snapback, dict(K=K)))
    # 561 life-stage opening-vs-closing drift
    for m in (0.3, 0.5):
        V.append((561, f"lifestage_open_close_drift_m{m}",
                  ex_lifestage_oc_drift, dict(m=m)))
    # 572 attention-decay post-viral fade
    for K in (0.05, 0.07):
        V.append((572, f"attention_decay_postviral_fade_K{K}",
                  ex_attention_decay_fade, dict(K=K)))
    # 312 overnight drift (panel proxy)
    for thr in (0.02, 0.03):
        V.append((312, f"overnight_drift_session_thr{thr}",
                  ex_overnight_drift, dict(thr=thr)))
    # 313 weekend drift reversion (panel proxy)
    for wt in (0.02, 0.03):
        V.append((313, f"weekend_drift_calendar_reversion_thr{wt}",
                  ex_weekend_drift_reversion, dict(W_thr=wt)))
    return V


# Variants that REQUIRE off-hand or insufficient-coverage data (reported, not run)
DEFERRED = [
    (187, "election_night_intraday_overshoot_reversion",
     "needs vote_count_feed (off-hand) + intraday fills; onchain covers only 2 race_keys"),
    (311, "intraday_jump_reversion_onchain",
     "polymarket_onchain_fills covers only 2 race_keys (<20 clusters): underpowered"),
    (322, "intraday_neg_autocorr_reversion",
     "onchain fills only 2 race_keys (<20 clusters): underpowered"),
    (328, "gap_open_reversion_intraday",
     "onchain fills only 2 race_keys (<20 clusters): underpowered"),
    (321, "post_debate_jump_reversion",
     "needs event_calendar (off-hand) to time debates"),
    (325, "consensus_spread_reversion",
     "needs features_v2 consensus_spread + xvenue_panel join (factor-model overlap; deferred to features/xvenue family)"),
    (430, "trends_vs_price_divergence_reversion",
     "needs google_trends (off-hand)"),
]


# ---------------------------------------------------------------------------
# Placebo (self-contained, identical leak rules to dartboard.stats)
# ---------------------------------------------------------------------------

def run_placebo(executor, params, feats_base, true_ev, cluster_se,
                n_perm=60, seed=SEED):
    """Outcome-relabel placebo. CRITICAL EFFICIENCY: the SIGNAL features
    (x, r, rolling stats) are LABEL-INDEPENDENT -- only the settlement label
    `resolved_outcome_settle` changes under the relabel. So we compute features
    ONCE (feats_base) and only re-map the settlement column per permutation,
    re-running the (cheap) executor + scorer. Permutation is WITHIN cycle at the
    MARKET level, identical to dartboard.stats._permute_panel_labels."""
    rng = np.random.default_rng(seed)
    mkt = (feats_base[["canonical_market_uid", "cycle", "yes_label"]]
           .drop_duplicates("canonical_market_uid").reset_index(drop=True))
    cyc_groups = [sub.index.to_numpy() for _, sub in mkt.groupby("cycle")]
    # The executor's trade SELECTION (rows + side) is LABEL-INDEPENDENT; only the
    # settled outcome changes. Run the executor ONCE, then per-perm just remap the
    # trades' resolved_outcome and re-score. This is exact and fast.
    base_trades = executor(feats_base, **params)
    if base_trades is None or len(base_trades) == 0:
        return dict(placebo_null_mean=float("nan"), placebo_null_std=float("nan"),
                    placebo_p_one_sided=float("nan"), placebo_leak=False, placebo_n_perm=0)
    tr_uid = base_trades["market_uid"].values
    # --- FAST vectorized placebo ---------------------------------------------
    # In score_trades, price_paid and fee are LABEL-INDEPENDENT (depend only on
    # side/price/venue). Only the payout (settlement to $0/$1) flips with the
    # relabel. So precompute price_paid+fee ONCE via score_trades on the TRUE
    # labels, recover the per-trade (price_paid, fee, size, side), then per-perm
    # the net = size*(payout(side,perm_label) - price_paid) - fee, vectorized.
    base_scored = score_trades(base_trades, data=None, slippage=0.005, lag_min=0.0)
    bt = base_scored.trades  # carries price_paid, fee, size, side
    pp = bt["price_paid"].to_numpy(float)
    fee = bt["fee"].to_numpy(float)          # per-UNIT fee (score divides by size)
    size = bt["size"].to_numpy(float)
    is_yes = (bt["side"].to_numpy() == "YES")
    uid_idx = pd.Index(mkt["canonical_market_uid"])
    pos_of_trade = uid_idx.get_indexer(tr_uid)  # map each trade -> market row
    null = np.empty(n_perm)
    for b in range(n_perm):
        lbl = mkt["yes_label"].to_numpy().copy()
        for ii in cyc_groups:
            lbl[ii] = rng.permutation(lbl[ii])
        tlbl = lbl[pos_of_trade]                  # perm label per trade
        # payout per UNIT: YES pays 1 if label==1; NO pays 1 if label==0
        payout = np.where(is_yes, (tlbl == 1).astype(float), (tlbl == 0).astype(float))
        net = (payout - pp) - fee                 # per-UNIT net (size cancels)
        null[b] = float(net.mean())
    arr = np.array(null, dtype=float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0 or np.isnan(true_ev):
        return dict(placebo_null_mean=float("nan"), placebo_null_std=float("nan"),
                    placebo_p_one_sided=float("nan"), placebo_leak=False, placebo_n_perm=0)
    null_mean = float(valid.mean())
    null_std = float(valid.std(ddof=1)) if len(valid) > 1 else float("nan")
    p_ge = float(np.mean(valid >= true_ev))
    scale = cluster_se if (cluster_se == cluster_se and cluster_se > 0) else \
        (null_std if null_std == null_std else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return dict(placebo_null_mean=null_mean, placebo_null_std=null_std,
                placebo_p_one_sided=p_ge, placebo_leak=bool(rule_a or rule_b),
                placebo_n_perm=int(len(valid)))


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------

def _dump(outpath, results, variants, daily, deferred_rows=None):
    if deferred_rows is None:
        deferred_rows = [dict(registry_id=rid, name=nm, status="deferred", reason=rsn)
                         for rid, nm, rsn in DEFERRED]
    out = dict(
        family="mean-reversion-momentum",
        class_covered="mean-reversion+momentum",
        n_registry_entries_in_class=37,
        n_variants_run=sum(1 for r in results if r.get("status") == "ran"),
        n_concrete_variants_attempted=len(variants),
        discovery_clusters=int(daily["race_cluster"].nunique()),
        discovery_markets=int(daily["canonical_market_uid"].nunique()),
        scorer="dartboard.score.score_trades (slippage=0.005, lag_min=0, per-venue fees)",
        stats="dartboard.stats.cluster_robust_t_p; BH applied GLOBALLY downstream",
        results=results,
        deferred=deferred_rows,
    )
    with open(outpath, "w") as f:
        json.dump(out, f, indent=2, default=float)
    return out


def main():
    daily = load_daily_discovery()
    daily["resolved_outcome_settle"] = daily["yes_label"].astype(int)
    feats = build_features(daily)
    print(f"[data] discovery daily obs={len(daily)} markets="
          f"{daily['canonical_market_uid'].nunique()} clusters={daily['race_cluster'].nunique()}")

    variants = variant_grid()
    print(f"[grid] {len(variants)} concrete variants to run")

    outdir = ROOT / "data" / "screen_results"
    outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / "mean-reversion-momentum.json"

    results = []
    for vi, (rid, name, ex, params) in enumerate(variants):
        try:
            trades = ex(feats, **params)
            n_tr = len(trades)
            if n_tr == 0:
                results.append(dict(registry_id=rid, name=name, status="no_trades",
                                    n_trades=0, n_clusters=0, params=params))
                print(f"  -- {name}: 0 trades")
                continue
            res = score_trades(trades, data=None, slippage=0.005, lag_min=0.0)
            tp = cluster_robust_t_p(res.ev_per_trade_net, res.cluster_se, res.n_clusters)
            ci_excl = (res.ev_ci95_lo > 0) or (res.ev_ci95_hi < 0)
            row = dict(
                registry_id=rid, name=name, status="ran", params=params,
                n_trades=int(res.n_trades), n_clusters=int(res.n_clusters),
                net_ev=float(res.ev_per_trade_net),
                gross_ev=float(res.ev_per_trade_gross),
                ci_lo=float(res.ev_ci95_lo), ci_hi=float(res.ev_ci95_hi),
                cluster_se=float(res.cluster_se),
                t=float(tp["t"]), df=float(tp["df"]), p_two_sided=float(tp["p_two_sided"]),
                win_rate=float(res.win_rate), mean_fee=float(res.mean_fee),
                ci_excludes_zero=bool(ci_excl), used_intraday=False,
            )
            if res.n_clusters >= 5:
                try:
                    pb = run_placebo(ex, params, feats, res.ev_per_trade_net,
                                     res.cluster_se, n_perm=200)
                except Exception as e:
                    pb = dict(placebo_null_mean=float("nan"), placebo_null_std=float("nan"),
                              placebo_p_one_sided=float("nan"), placebo_leak=False,
                              placebo_n_perm=0, placebo_error=str(e)[:200])
                row.update(pb)
            else:
                row.update(dict(placebo_null_mean=float("nan"), placebo_null_std=float("nan"),
                                placebo_p_one_sided=float("nan"), placebo_leak=False,
                                placebo_n_perm=0))
            results.append(row)
            print(f"  OK {name}: n={res.n_trades} cl={res.n_clusters} "
                  f"ev={res.ev_per_trade_net:+.4f} CI=[{res.ev_ci95_lo:+.4f},"
                  f"{res.ev_ci95_hi:+.4f}] p={tp['p_two_sided']:.3f} "
                  f"leak={row.get('placebo_leak')}", flush=True)
        except Exception as e:
            import traceback
            results.append(dict(registry_id=rid, name=name, status="error",
                                error=str(e)[:300], params=params))
            print(f"  ERR {name}: {e}")
            traceback.print_exc()
        # incremental checkpoint every 8 variants (crash-safe)
        if (vi + 1) % 8 == 0:
            _dump(outpath, results, variants, daily)

    # deferred / coverage-limited
    deferred_rows = [dict(registry_id=rid, name=nm, status="deferred", reason=rsn)
                     for rid, nm, rsn in DEFERRED]

    out = _dump(outpath, results, variants, daily, deferred_rows)
    print(f"\n[written] {outpath}")
    print(f"[summary] ran={out['n_variants_run']} of "
          f"{out['n_concrete_variants_attempted']} attempted; "
          f"{len(deferred_rows)} deferred")
    return out


if __name__ == "__main__":
    main()
