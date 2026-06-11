"""
ml_calibration.py -- PARAMETERIZED executor for the ML-calibration strategy family.

Covers registry class 'ML' (calibration-map / GBM-residual / conformal / change-
point / HMM-regime / drift-classifier / GP-anomaly / analog-transfer / survival /
QRF). ONE vectorized engine maps each variant's params -> a canonical trades frame
that is scored IDENTICALLY to the dartboard harness:

  * net EV/trade via dartboard.score.score_trades (per-venue fees + slippage +
    lag re-price), pooled per-UNIT-staked,
  * cluster-robust 95% CI + cluster_se via score_trades' block bootstrap,
  * two-sided cluster-robust t-p via dartboard.stats.cluster_robust_t_p,
  * an outcome-relabel PLACEBO (panel relabel, label permuted WITHIN cycle at the
    MARKET level) re-running the SAME variant -> leak veto by the SAME two rules
    as dartboard.stats.placebo_test (rule a: |null-true|<=cluster_se; rule b:
    |null|>=0.5|true| same sign).

LEAKAGE SAFETY
--------------
  * Clusters are the canonical split_full.parquet cluster_ids; we trade ONLY the
    DISCOVERY partition.
  * Every model (calibration map, GBM, conformal residual model, drift classifier,
    HMM, analog index, QRF, survival) is fit WALK-FORWARD by cycle: for decision
    cycle c we fit on STRICTLY EARLIER cycles (<c) only. The earliest cycle thus
    emits no trades. Within-market price-path detectors (change-point, GP-anomaly,
    HMM state) use only data up to the decision time (causal, past-only).
  * Cluster-robust CI clusters by cluster_id (trades in one race are correlated).

DATA
----
Unified daily price-path panel = expanded panel (exp::<race_group_id>) + canonical
daily panel (rmv2::<race_key>), one row per (market, as_of) with yes_price, label,
venue, cycle, days_to_resolution. features_v2 supplies drift features + the partial
real fundamentals subset (has_fundamentals) for the fundamentals-requiring variants
(reported with honest, smaller n; coverage noted, never fabricated).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .score import score_trades, _price_paid, _settle_value, _round_trip_fee
from .stats import cluster_robust_t_p
from .base import TRADE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FULL = ROOT / "dartboard" / "split_full.parquet"
OUT_DIR = ROOT / "data" / "screen_results"

SLIPPAGE = 0.005
LAG_MIN = 0.0           # panel path has no intraday book -> lag is a no-op here
                        # (kept explicit; matches placebo's lag_min=0 convention)
N_PERM = 200
SEED = 20260605
_EPS = 1e-6

VENUE_FEEMAP = {
    "polymarket": "polymarket", "polymarket_gh": "polymarket",
    "predictit": "predictit", "manifold": "manifold", "kalshi": "kalshi",
}


# ---------------------------------------------------------------------------
# Panel assembly (DISCOVERY only, canonical split_full clusters)
# ---------------------------------------------------------------------------

def _load_split() -> dict:
    sf = pd.read_parquet(SPLIT_FULL)
    return dict(zip(sf["cluster_id"], sf["split"]))


def load_panel() -> pd.DataFrame:
    """One row per (market, as_of) on the DISCOVERY partition, with a usable
    cycle for walk-forward. Columns:
      cluster_id, market_uid, cycle, as_of, yes_price, label, venue,
      days_to_resolution.
    """
    split = _load_split()

    # --- expanded panel (exp::<race_group_id>) ---
    e = pd.read_parquet(
        ROOT / "historical" / "resolved_markets_expanded.parquet",
        columns=["race_group_id", "market_uid", "platform", "election_date",
                 "resolution_date", "as_of", "price", "outcome", "is_play_money"],
    )
    e = e[~e["is_play_money"].astype(bool)].copy()
    e["cluster_id"] = "exp::" + e["race_group_id"].astype(str)
    ed = pd.to_datetime(e["election_date"], utc=True, errors="coerce")
    rd = pd.to_datetime(e["resolution_date"], utc=True, errors="coerce")
    e["as_of"] = pd.to_datetime(e["as_of"], utc=True, errors="coerce")
    e["cycle"] = ed.dt.year.fillna(rd.dt.year)
    e["election_ref"] = ed.fillna(rd)
    e["days_to_resolution"] = (e["election_ref"] - e["as_of"]).dt.total_seconds() / 86400.0
    e = e.rename(columns={"price": "yes_price", "outcome": "label"})
    e["venue"] = e["platform"].map(VENUE_FEEMAP).fillna(e["platform"])
    exp = e[["cluster_id", "market_uid", "cycle", "as_of", "yes_price", "label",
             "venue", "days_to_resolution"]]

    # --- canonical daily panel (rmv2::<race_key>) ---
    r = pd.read_parquet(
        ROOT / "data" / "resolved_markets_v2.parquet",
        columns=["canonical_market_uid", "race_key", "platform", "is_play_money",
                 "cycle", "election_date", "as_of", "yes_price"],
    )
    mo = pd.read_parquet(ROOT / "data" / "market_outcomes_v2.parquet",
                         columns=["canonical_market_uid", "yes_label"])
    r = r.merge(mo, on="canonical_market_uid", how="inner")
    r = r[~r["is_play_money"].astype(bool)].copy()
    r["cluster_id"] = "rmv2::" + r["race_key"].astype(str)
    r["as_of"] = pd.to_datetime(r["as_of"], utc=True, errors="coerce")
    ed2 = pd.to_datetime(r["election_date"], utc=True, errors="coerce")
    r["days_to_resolution"] = (ed2 - r["as_of"]).dt.total_seconds() / 86400.0
    r["venue"] = r["platform"].map(VENUE_FEEMAP).fillna(r["platform"])
    r = r.rename(columns={"canonical_market_uid": "market_uid",
                          "yes_label": "label"})
    rmv = r[["cluster_id", "market_uid", "cycle", "as_of", "yes_price", "label",
             "venue", "days_to_resolution"]]

    panel = pd.concat([exp, rmv], ignore_index=True)
    panel["split"] = panel["cluster_id"].map(split)
    panel = panel[panel["split"] == "discovery"].copy()
    # need cycle for walk-forward, finite price/label
    panel = panel.dropna(subset=["cycle", "yes_price", "label", "as_of"])
    panel["cycle"] = panel["cycle"].astype(int)
    panel["label"] = panel["label"].astype(int)
    panel["yes_price"] = panel["yes_price"].astype(float).clip(_EPS, 1 - _EPS)
    # one canonical id per (market) -- markets can repeat across sources by uid;
    # keep market_uid unique by prefixing nothing (uids already source-distinct in
    # practice; dedup identical rows defensively).
    panel = panel.drop_duplicates(["market_uid", "as_of"]).reset_index(drop=True)
    return panel


def load_features() -> pd.DataFrame:
    """features_v2 on DISCOVERY (rmv2 clusters) with drift features + the partial
    real-fundamentals subset. Adds cluster_id, venue, label."""
    split = _load_split()
    f = pd.read_parquet(ROOT / "data" / "features_v2.parquet")
    f = f[~f["is_play_money"].astype(bool)].copy()
    f["market_uid"] = f["canonical_market_uid"].astype(str)
    f["cluster_id"] = "rmv2::" + f["race_key"].astype(str)
    f["split"] = f["cluster_id"].map(split)
    f = f[f["split"] == "discovery"].copy()
    f["venue"] = f["platform"].map(VENUE_FEEMAP).fillna(f["platform"])
    f = f.dropna(subset=["decision_price", "label", "cycle", "horizon_days"])
    f["cycle"] = f["cycle"].astype(int)
    f["label"] = f["label"].astype(int)
    f["decision_price"] = f["decision_price"].astype(float).clip(_EPS, 1 - _EPS)
    return f.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Horizon snapshot: one decision row per market at ~horizon_days to resolution
# ---------------------------------------------------------------------------

def horizon_snapshot(panel: pd.DataFrame, horizon: int, tol: float = 3.0) -> pd.DataFrame:
    """One row per market: the quote whose days_to_resolution is closest to
    `horizon` within +/- tol. Past-only by construction (a pre-resolution quote)."""
    df = panel.dropna(subset=["days_to_resolution"]).copy()
    df = df[(df["days_to_resolution"] - horizon).abs() <= tol]
    df = df[df["days_to_resolution"] >= 0]
    if df.empty:
        return df
    df["_d"] = (df["days_to_resolution"] - horizon).abs()
    df = df.sort_values(["market_uid", "_d", "as_of"])
    return df.groupby("market_uid", as_index=False).first().drop(columns="_d")


# ---------------------------------------------------------------------------
# Helpers: monotone (isotonic) fit/predict; logistic (Platt) fit/predict
# ---------------------------------------------------------------------------

def _isotonic_fit(x: np.ndarray, y: np.ndarray):
    """Pool-adjacent-violators isotonic regression (non-decreasing). Returns
    (xs, ys) step points; predict via right-continuous interpolation."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order].astype(float)
    ys = y[order].astype(float)
    w = np.ones_like(ys)
    # PAVA
    vals = ys.copy(); wts = w.copy(); idx = list(range(len(ys)))
    # iterative pooling
    i = 0
    blocks_v = []
    blocks_w = []
    blocks_x = []
    for k in range(len(xs)):
        v = vals[k]; ww = wts[k]; xv = xs[k]
        blocks_v.append(v); blocks_w.append(ww); blocks_x.append(xv)
        while len(blocks_v) > 1 and blocks_v[-2] > blocks_v[-1]:
            v2 = blocks_v.pop(); w2 = blocks_w.pop(); x2 = blocks_x.pop()
            v1 = blocks_v.pop(); w1 = blocks_w.pop(); x1 = blocks_x.pop()
            nw = w1 + w2
            blocks_v.append((v1 * w1 + v2 * w2) / nw)
            blocks_w.append(nw)
            blocks_x.append(max(x1, x2))
    # expand block means back to step function at block right-edges
    step_x = np.array(blocks_x)
    step_y = np.array(blocks_v)
    return step_x, step_y


def _isotonic_predict(step_x: np.ndarray, step_y: np.ndarray, q: np.ndarray) -> np.ndarray:
    if len(step_x) == 0:
        return np.full_like(q, np.nan, dtype=float)
    idx = np.searchsorted(step_x, q, side="left")
    idx = np.clip(idx, 0, len(step_y) - 1)
    return step_y[idx]


def _platt_fit(p: np.ndarray, y: np.ndarray, iters: int = 200, lr: float = 0.3):
    """Fit y ~ sigmoid(a*logit(p)+b) by Newton-ish gradient descent. Returns (a,b)."""
    z = np.log(p / (1 - p))
    a, b = 1.0, 0.0
    n = len(z)
    for _ in range(iters):
        s = 1.0 / (1.0 + np.exp(-(a * z + b)))
        ga = np.mean((s - y) * z)
        gb = np.mean(s - y)
        a -= lr * ga
        b -= lr * gb
    return a, b


def _platt_predict(a, b, p: np.ndarray) -> np.ndarray:
    z = np.log(np.clip(p, _EPS, 1 - _EPS) / (1 - np.clip(p, _EPS, 1 - _EPS)))
    return 1.0 / (1.0 + np.exp(-(a * z + b)))


# ---------------------------------------------------------------------------
# Trades frame builder (canonical schema)
# ---------------------------------------------------------------------------

def _build_trades(rows: pd.DataFrame, side: np.ndarray, name: str) -> pd.DataFrame:
    if len(rows) == 0:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    out = pd.DataFrame({
        "market_uid": rows["market_uid"].values,
        "race_cluster": rows["cluster_id"].values,
        "entry_as_of": rows["as_of"].values,
        "entry_price": rows["yes_price"].astype(float).values,
        "side": side,
        "size": 1.0,
        "venue": rows["venue"].values,
        "resolved_outcome": rows["label"].astype(int).values,
    })
    out["category"] = "politics"
    out["trade_id"] = [f"{name}|{m}|{i}" for i, m in enumerate(out["market_uid"])]
    return out[TRADE_COLUMNS + ["category"]]


# ===========================================================================
# VARIANT EXECUTORS -- each returns a canonical trades frame on a given panel.
# All are WALK-FORWARD by cycle: fit on cycles < c, decide on cycle c.
# A trades-builder takes (panel_or_feat, params) and returns the trades frame so
# the SAME function is re-run under permuted labels for the placebo.
# ===========================================================================

def _walk_forward_groups(decision_rows: pd.DataFrame, fit_pool: pd.DataFrame):
    """Yield (cycle_c, fit_subset(<c), decide_subset(==c))."""
    cycles = sorted(decision_rows["cycle"].unique())
    for c in cycles:
        fit = fit_pool[fit_pool["cycle"] < c]
        dec = decision_rows[decision_rows["cycle"] == c]
        if len(fit) < 30 or dec.empty:
            continue
        yield c, fit, dec


# ---- Calibration-map family (isotonic / platt) ----------------------------

def make_calibration_map(method: str, horizon: int, edge: float,
                         stratify: str | None = None):
    """Return a trades-fn: fit price->P(win) map on prior cycles, trade toward
    the recalibrated prob when |pstar - price| > edge."""
    def fn(panel: pd.DataFrame) -> pd.DataFrame:
        snap = horizon_snapshot(panel, horizon)
        if snap.empty:
            return _build_trades(snap, np.array([]), "cal")
        parts = []
        strata = [None] if not stratify else snap[stratify].fillna("UNK").unique()
        for sv in strata:
            dec = snap if sv is None else snap[snap[stratify].fillna("UNK") == sv]
            fitpool = snap if sv is None else snap[snap[stratify].fillna("UNK") == sv]
            for c, fit, decc in _walk_forward_groups(dec, fitpool):
                p_fit = fit["yes_price"].to_numpy()
                y_fit = fit["label"].to_numpy().astype(float)
                p_dec = decc["yes_price"].to_numpy()
                if method == "isotonic":
                    sx, sy = _isotonic_fit(p_fit, y_fit)
                    pstar = _isotonic_predict(sx, sy, p_dec)
                else:  # platt
                    a, b = _platt_fit(p_fit, y_fit)
                    pstar = _platt_predict(a, b, p_dec)
                resid = pstar - p_dec
                trade = np.abs(resid) > edge
                if not trade.any():
                    continue
                sel = decc[trade]
                side = np.where(resid[trade] > 0, "YES", "NO")
                parts.append(_build_trades(sel, side, f"cal_{method}"))
        if not parts:
            return _build_trades(snap.iloc[0:0], np.array([]), "cal")
        return pd.concat(parts, ignore_index=True)
    return fn


# ---- GBM price-vs-fundamentals residual fade (uses features_v2 subset) -----

def make_gbm_residual(tau: float, use_fundamentals: bool, horizon: int,
                      add_price_feats: bool = False):
    """Fit a gradient-boosted-ish model of P(win) on race features (drift + the
    real-fundamentals subset where available) walk-forward; fade price toward the
    model when |price - model| > tau. We use a depth-limited additive tree model
    via sklearn if present, else a logistic fallback -- both honored as 'GBM-ish';
    coverage reports which ran."""
    fund_cols = ["state_pres_margin_prior", "state_pres_margin_prior2",
                 "state_pres_trend_2cyc", "nat_pres_margin_prior",
                 "partisan_lean_vs_nat", "turnout_change",
                 "pres_incumbent_party_D", "is_pres_on_ballot"]
    drift_cols = ["consensus_spread", "drift_7d", "drift_30d", "vol_30d",
                  "n_quotes_30d", "days_to_resolution"]

    def fn(feat: pd.DataFrame) -> pd.DataFrame:
        f = feat[feat["horizon_days"] == horizon].copy()
        if use_fundamentals:
            f = f[f["has_fundamentals"].astype(bool)]
            cols = [c for c in fund_cols if c in f.columns]
        else:
            cols = [c for c in drift_cols if c in f.columns]
        if add_price_feats:
            f["_logit_price"] = np.log(f["decision_price"] / (1 - f["decision_price"]))
            cols = cols + ["_logit_price"]
        f = f.dropna(subset=cols)
        if f.empty:
            return pd.DataFrame(columns=TRADE_COLUMNS + ["category"])
        # rename to panel-trade columns
        f = f.rename(columns={"decision_price": "yes_price", "decision_time": "as_of"})
        parts = []
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            mk_model = lambda: GradientBoostingClassifier(
                n_estimators=150, max_depth=2, learning_rate=0.05)
            have_skl = True
        except Exception:
            have_skl = False
        for c, fit, dec in _walk_forward_groups(f, f):
            Xf = fit[cols].to_numpy(float)
            yf = fit["label"].to_numpy().astype(int)
            Xd = dec[cols].to_numpy(float)
            if len(np.unique(yf)) < 2:
                continue
            if have_skl:
                m = mk_model(); m.fit(Xf, yf)
                pmodel = m.predict_proba(Xd)[:, 1]
            else:
                # logistic fallback (ridge-ish via gradient descent)
                mu = Xf.mean(0); sd = Xf.std(0) + 1e-9
                Xs = (Xf - mu) / sd; Xds = (Xd - mu) / sd
                w = np.zeros(Xs.shape[1]); b = 0.0
                for _ in range(300):
                    s = 1 / (1 + np.exp(-(Xs @ w + b)))
                    g = Xs.T @ (s - yf) / len(yf) + 1e-3 * w
                    gb = np.mean(s - yf)
                    w -= 0.3 * g; b -= 0.3 * gb
                pmodel = 1 / (1 + np.exp(-(Xds @ w + b)))
            price = dec["yes_price"].to_numpy()
            resid = price - pmodel          # price too HIGH vs model -> short
            trade = np.abs(resid) > tau
            if not trade.any():
                continue
            sel = dec[trade].copy()
            sel["cluster_id"] = sel["cluster_id"]
            side = np.where(resid[trade] < 0, "YES", "NO")  # price too low -> YES
            parts.append(_build_trades(sel, side, "gbm"))
        if not parts:
            return _build_trades(f.iloc[0:0], np.array([]), "gbm")
        return pd.concat(parts, ignore_index=True)
    return fn


# ---- Conformal-interval mispricing trade ----------------------------------

def make_conformal(alpha: float, horizon: int):
    """Walk-forward: fit isotonic calibration on prior cycles, take nonconformity
    residuals |y - pstar|, set a (1-alpha) quantile band q. Trade when the price's
    own |price - pstar| exceeds the conformal band -> price outside the prediction
    interval -> fade toward pstar."""
    def fn(panel: pd.DataFrame) -> pd.DataFrame:
        snap = horizon_snapshot(panel, horizon)
        if snap.empty:
            return _build_trades(snap, np.array([]), "conf")
        parts = []
        for c, fit, dec in _walk_forward_groups(snap, snap):
            sx, sy = _isotonic_fit(fit["yes_price"].to_numpy(),
                                   fit["label"].to_numpy().astype(float))
            pstar_fit = _isotonic_predict(sx, sy, fit["yes_price"].to_numpy())
            nonconf = np.abs(fit["label"].to_numpy() - pstar_fit)
            q = np.quantile(nonconf, 1 - alpha)
            p_dec = dec["yes_price"].to_numpy()
            pstar_dec = _isotonic_predict(sx, sy, p_dec)
            resid = pstar_dec - p_dec
            trade = np.abs(resid) > q
            if not trade.any():
                continue
            sel = dec[trade]
            side = np.where(resid[trade] > 0, "YES", "NO")
            parts.append(_build_trades(sel, side, "conf"))
        if not parts:
            return _build_trades(snap.iloc[0:0], np.array([]), "conf")
        return pd.concat(parts, ignore_index=True)
    return fn


# ---- Change-point reaction on the price path ------------------------------

def make_changepoint(jump: float, mode: str, horizon_floor: float = 1.0):
    """Detect a large within-market price jump between consecutive quotes (causal),
    then either FADE it (mean-reversion: over-reaction) or FOLLOW it (momentum:
    regime shift). Decide at the FIRST post-jump quote that is still >= horizon_floor
    days from resolution; hold to settle. No cross-cycle fit needed (causal path)."""
    def fn(panel: pd.DataFrame) -> pd.DataFrame:
        df = panel.dropna(subset=["days_to_resolution"]).copy()
        df = df[df["days_to_resolution"] >= horizon_floor]
        df = df.sort_values(["market_uid", "as_of"])
        df["_prev"] = df.groupby("market_uid")["yes_price"].shift(1)
        df["_jump"] = df["yes_price"] - df["_prev"]
        hit = df[df["_jump"].abs() >= jump].copy()
        if hit.empty:
            return _build_trades(hit, np.array([]), "cp")
        # first qualifying jump per market
        hit = hit.groupby("market_uid", as_index=False).first()
        if mode == "fade":
            # price jumped UP -> fade -> buy NO; jumped DOWN -> buy YES
            side = np.where(hit["_jump"] > 0, "NO", "YES")
        else:  # follow
            side = np.where(hit["_jump"] > 0, "YES", "NO")
        return _build_trades(hit, side, "cp")
    return fn


# ---- HMM-ish regime trade (2-state vol regime on path) --------------------

def make_regime(window: int, horizon: int, hi_vol_fade: bool = True):
    """Classify each market's recent realized vol (rolling std of price changes up
    to the decision quote) into HI/LO regime by the prior-cycle median vol
    (walk-forward), then in HI-vol regime FADE the deviation of price from its own
    short MA (over-reaction), in LO regime FOLLOW. Decide at ~horizon."""
    def fn(panel: pd.DataFrame) -> pd.DataFrame:
        df = panel.dropna(subset=["days_to_resolution"]).sort_values(
            ["market_uid", "as_of"]).copy()
        df["_chg"] = df.groupby("market_uid")["yes_price"].diff()
        df["_vol"] = df.groupby("market_uid")["_chg"].transform(
            lambda s: s.rolling(window, min_periods=2).std())
        df["_ma"] = df.groupby("market_uid")["yes_price"].transform(
            lambda s: s.rolling(window, min_periods=2).mean())
        # decision quote ~ horizon
        snap = df[(df["days_to_resolution"] - horizon).abs() <= 3.0]
        snap = snap[snap["days_to_resolution"] >= 0]
        snap = snap.dropna(subset=["_vol", "_ma"])
        if snap.empty:
            return _build_trades(snap, np.array([]), "hmm")
        parts = []
        for c, fit, dec in _walk_forward_groups(snap, snap):
            thr = np.nanmedian(fit["_vol"].to_numpy())
            dev = dec["yes_price"].to_numpy() - dec["_ma"].to_numpy()
            hi = dec["_vol"].to_numpy() >= thr
            # HI-vol: fade dev; LO-vol: follow dev
            fade = hi if hi_vol_fade else ~hi
            side = np.where((dev > 0) == fade, "NO", "YES")
            # only trade where dev is non-trivial
            keep = np.abs(dev) > 0.02
            if not keep.any():
                continue
            parts.append(_build_trades(dec[keep], side[keep], "hmm"))
        if not parts:
            return _build_trades(snap.iloc[0:0], np.array([]), "hmm")
        return pd.concat(parts, ignore_index=True)
    return fn


# ---- GP / price-path anomaly (z-score of price vs own path mean) ----------

def make_anomaly(z_thr: float, window: int, horizon: int):
    """Flag the decision quote as anomalous if it is z_thr std away from the
    market's own trailing mean (causal); fade the anomaly toward the trailing mean.
    No cross-cycle fit -> purely within-path; placebo still relabels outcomes."""
    def fn(panel: pd.DataFrame) -> pd.DataFrame:
        df = panel.dropna(subset=["days_to_resolution"]).sort_values(
            ["market_uid", "as_of"]).copy()
        df["_ma"] = df.groupby("market_uid")["yes_price"].transform(
            lambda s: s.rolling(window, min_periods=3).mean())
        df["_sd"] = df.groupby("market_uid")["yes_price"].transform(
            lambda s: s.rolling(window, min_periods=3).std())
        snap = df[(df["days_to_resolution"] - horizon).abs() <= 3.0]
        snap = snap[snap["days_to_resolution"] >= 0].dropna(subset=["_ma", "_sd"])
        snap = snap[snap["_sd"] > 1e-4]
        if snap.empty:
            return _build_trades(snap, np.array([]), "gp")
        z = (snap["yes_price"] - snap["_ma"]) / snap["_sd"]
        hit = snap[z.abs() >= z_thr].copy()
        zz = z[z.abs() >= z_thr]
        if hit.empty:
            return _build_trades(hit, np.array([]), "gp")
        side = np.where(zz > 0, "NO", "YES")    # above trailing mean -> fade -> NO
        return _build_trades(hit, side, "gp")
    return fn


# ---- Drift-feature gradient-boosted classifier (features_v2) --------------

def make_drift_classifier(tau: float, horizon: int, spread_gate: float | None = None):
    """Walk-forward classifier on DRIFT features only (drift_7d/30d, vol_30d,
    consensus_spread, n_quotes) -> P(win); fade price toward it when |price-model|
    > tau. Optionally only trade where consensus_spread <= spread_gate."""
    cols = ["consensus_spread", "drift_7d", "drift_30d", "vol_30d",
            "n_quotes_30d", "days_to_resolution"]

    def fn(feat: pd.DataFrame) -> pd.DataFrame:
        f = feat[feat["horizon_days"] == horizon].copy()
        f = f.dropna(subset=[c for c in cols if c in f.columns])
        if spread_gate is not None and "consensus_spread" in f.columns:
            f = f[f["consensus_spread"] <= spread_gate]
        if f.empty:
            return pd.DataFrame(columns=TRADE_COLUMNS + ["category"])
        f = f.rename(columns={"decision_price": "yes_price", "decision_time": "as_of"})
        use = [c for c in cols if c in f.columns]
        parts = []
        try:
            from sklearn.ensemble import GradientBoostingClassifier
            have = True
        except Exception:
            have = False
        for c, fit, dec in _walk_forward_groups(f, f):
            Xf = fit[use].to_numpy(float); yf = fit["label"].to_numpy().astype(int)
            Xd = dec[use].to_numpy(float)
            if len(np.unique(yf)) < 2:
                continue
            if have:
                m = GradientBoostingClassifier(n_estimators=150, max_depth=2,
                                               learning_rate=0.05)
                m.fit(Xf, yf); pmodel = m.predict_proba(Xd)[:, 1]
            else:
                mu = Xf.mean(0); sd = Xf.std(0) + 1e-9
                Xs = (Xf - mu) / sd; Xds = (Xd - mu) / sd
                w = np.zeros(Xs.shape[1]); b = 0.0
                for _ in range(300):
                    s = 1 / (1 + np.exp(-(Xs @ w + b)))
                    w -= 0.3 * (Xs.T @ (s - yf) / len(yf) + 1e-3 * w)
                    b -= 0.3 * np.mean(s - yf)
                pmodel = 1 / (1 + np.exp(-(Xds @ w + b)))
            price = dec["yes_price"].to_numpy()
            resid = price - pmodel
            trade = np.abs(resid) > tau
            if not trade.any():
                continue
            side = np.where(resid[trade] < 0, "YES", "NO")
            parts.append(_build_trades(dec[trade], side, "drift"))
        if not parts:
            return _build_trades(f.iloc[0:0], np.array([]), "drift")
        return pd.concat(parts, ignore_index=True)
    return fn


# ---------------------------------------------------------------------------
# Scoring + placebo (IDENTICAL gate to the harness)
# ---------------------------------------------------------------------------

def _fast_ev_net(trades: pd.DataFrame) -> float:
    """EV/trade net of fees+slippage, IDENTICAL per-trade economics to
    score.score_trades but WITHOUT the 2000-rep cluster bootstrap (used only for
    placebo perms where we need the point EV, not its CI). Vectorized over rows
    except the fee call, which is a documented per-venue closed form."""
    if trades is None or len(trades) == 0:
        return float("nan")
    t = trades.reset_index(drop=True)
    side = t["side"].to_numpy()
    venue = t["venue"].astype(str).str.lower().to_numpy()
    size = t["size"].astype(float).to_numpy()
    outcome = t["resolved_outcome"].astype(int).to_numpy()
    yes = t["entry_price"].astype(float).to_numpy()
    cat = (t["category"] if "category" in t.columns
           else pd.Series(["politics"] * len(t))).astype(str).to_numpy()
    base = np.where(side == "YES", yes, 1.0 - yes)
    price_paid = np.clip(base + SLIPPAGE, 0.0, 0.999999)
    payout = np.where(side == "YES", (outcome == 1).astype(float),
                      (outcome == 0).astype(float))
    won = payout > 0
    gross = size * (payout - price_paid)
    fee = np.array([_round_trip_fee(venue[i], float(price_paid[i]), float(size[i]),
                                    bool(won[i]), float(payout[i]), cat[i])
                    for i in range(len(t))], dtype=float)
    net = (gross - fee) / size
    return float(net.mean())


def _permute_labels_within_cycle(panel: pd.DataFrame, rng) -> pd.DataFrame:
    """Permute label at the MARKET level WITHIN cycle (one label per market),
    broadcast back -- identical in spirit to dartboard.stats._permute_panel_labels."""
    p = panel.copy()
    mkt = p[["market_uid", "cycle", "label"]].drop_duplicates("market_uid")
    new = mkt["label"].to_numpy().copy()
    for cyc, sub in mkt.groupby("cycle"):
        ii = mkt.index.get_indexer(sub.index)
        new[ii] = rng.permutation(new[ii])
    remap = dict(zip(mkt["market_uid"], new))
    p["label"] = p["market_uid"].map(remap).astype(int)
    return p


def _relabel_trades_within_cycle(trades: pd.DataFrame, cycle_map: dict, rng) -> pd.DataFrame:
    """Permute resolved_outcome at the MARKET level WITHIN cycle on a FIXED trades
    frame (for variants whose trade selection/side is label-INDEPENDENT at decision
    time -- pure price-path detectors). Identical idea to run_full._tape_relabel_leak,
    but stratified by cycle to match the panel placebo's within-cycle shuffle."""
    t = trades.copy().reset_index(drop=True)
    mkt = t[["market_uid", "resolved_outcome"]].drop_duplicates("market_uid").reset_index(drop=True)
    mkt["cycle"] = mkt["market_uid"].map(cycle_map)
    new = mkt["resolved_outcome"].to_numpy().copy()
    for cyc, sub in mkt.groupby("cycle", dropna=False):
        ii = mkt.index.get_indexer(sub.index)
        new[ii] = rng.permutation(new[ii])
    remap = dict(zip(mkt["market_uid"], new))
    t["resolved_outcome"] = t["market_uid"].map(remap).astype(int)
    return t


def evaluate_variant(name, trades_fn, source_df, n_perm=N_PERM, seed=SEED,
                     label_dependent=True):
    """Score one variant identically to the harness + run the outcome-relabel
    placebo leak veto. Returns a result dict.

    label_dependent : True  -> the variant FITS a model on prior-cycle LABELS
                              (calibration map / GBM / conformal / drift); the
                              placebo must permute labels and RE-RUN the variant so
                              the fitted map is perturbed too.
                       False -> trade selection + side depend only on the price PATH
                              (change-point / regime / anomaly); the placebo can
                              relabel resolved_outcome on the FIXED trades frame
                              (faster, and EXACTLY the tape-relabel leak check)."""
    trades = trades_fn(source_df)
    res = {"name": name, "used_intraday": False}
    if trades is None or len(trades) == 0:
        res.update({"n_trades": 0, "n_clusters": 0, "net_ev": float("nan"),
                    "ci_lo": float("nan"), "ci_hi": float("nan"),
                    "cluster_se": float("nan"), "t_stat": float("nan"),
                    "p_cluster_robust": float("nan"),
                    "placebo_null_mean": None, "placebo_leak": None,
                    "placebo_n_perm": 0, "ci_excludes_zero": False,
                    "verdict_local": "no-trades"})
        return res
    sc = score_trades(trades, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)
    tt = cluster_robust_t_p(sc.ev_per_trade_net, sc.cluster_se, sc.n_clusters)
    true_ev = sc.ev_per_trade_net

    # placebo: permute outcomes within cycle; honest dart's EV must collapse.
    rng = np.random.default_rng(seed)
    nulls = []
    if label_dependent:
        for _ in range(n_perm):
            perm = _permute_labels_within_cycle(source_df, rng)
            tt_perm = trades_fn(perm)
            if tt_perm is None or len(tt_perm) == 0:
                nulls.append(0.0)
                continue
            nulls.append(_fast_ev_net(tt_perm))   # EV-only (no bootstrap) for speed
    else:
        cyc_map = dict(zip(source_df["market_uid"].astype(str),
                           source_df["cycle"])) if "cycle" in source_df.columns else {}
        # ensure trades market_uid keys are str-comparable to cyc_map
        trades_str = trades.copy()
        trades_str["market_uid"] = trades_str["market_uid"].astype(str)
        for _ in range(n_perm):
            tt_perm = _relabel_trades_within_cycle(trades_str, cyc_map, rng)
            nulls.append(_fast_ev_net(tt_perm))
    arr = np.array(nulls, float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0 or true_ev != true_ev:
        null_mean = float("nan"); leak = None; p_ge = float("nan")
    else:
        null_mean = float(arr.mean())
        p_ge = float(np.mean(arr >= true_ev))
        scale = sc.cluster_se if (sc.cluster_se == sc.cluster_se and sc.cluster_se > 0) \
            else (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)
        same_sign = (null_mean * true_ev) > 0
        rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
        rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
        leak = bool(rule_a or rule_b)

    lo, hi = sc.ev_ci95_lo, sc.ev_ci95_hi
    ci_ex = bool(lo == lo and hi == hi and (lo > 0 or hi < 0))
    res.update({
        "n_trades": int(sc.n_trades), "n_clusters": int(sc.n_clusters),
        "net_ev": float(true_ev), "ev_gross": float(sc.ev_per_trade_gross),
        "win_rate": float(sc.win_rate), "mean_fee": float(sc.mean_fee),
        "ci_lo": float(lo), "ci_hi": float(hi), "cluster_se": float(sc.cluster_se),
        "t_stat": tt["t"], "t_df": tt["df"], "p_cluster_robust": tt["p_two_sided"],
        "placebo_null_mean": null_mean, "placebo_p_one_sided": p_ge,
        "placebo_leak": leak, "placebo_n_perm": int(len(arr)),
        "ci_excludes_zero": ci_ex,
    })
    # local verdict (BH applied globally in next phase, NOT here)
    if not (sc.n_clusters >= 20):
        res["verdict_local"] = "insufficient-power"
    elif leak:
        res["verdict_local"] = "placebo-leak"
    elif ci_ex and tt["p_two_sided"] == tt["p_two_sided"] and tt["p_two_sided"] < 0.05:
        res["verdict_local"] = "promising-pre-BH"
    elif true_ev < 0:
        res["verdict_local"] = "no-edge"
    else:
        res["verdict_local"] = "not-credible"
    return res
