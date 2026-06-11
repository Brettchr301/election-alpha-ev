"""
screen_favorite_longshot.py -- DISCOVERY-partition screen of the BEHAVIORAL /
favorite-longshot / calibration / longshot-fade family.

ONE vectorized executor maps each registry variant's params -> a canonical
trades frame, then scores it with the FROZEN harness:
  - dartboard.score.score_trades  (net EV after fees+slippage+lag, cluster CI)
  - dartboard.stats.cluster_robust_t_p (two-sided cluster-robust t)
  - an outcome-relabel PLACEBO with the IDENTICAL leak rules from stats.py
    (rule_a: |null-true|<=cluster_se ; rule_b: |null|>=0.5|true| same sign).

We do NOT apply Benjamini-Hochberg here (global, next phase). We write every
per-variant row to data/screen_results/favorite-longshot.json.

UNIVERSE (all on-hand for this class):
  * BIG Kalshi corpus  data/kalshi_allcat_resolved.parquet  (cluster=event_ticker,
       entry=last_price (real last trade) -> settle yes_label). 17 categories;
       politics+elections are the headline, sports/crypto give the cross-domain
       transfer leg (#574). namespaced cluster id 'kalshi::<event_ticker>'.
  * daily panel        data/resolved_markets_v2.parquet (+outcomes) at a horizon,
       cluster='rmv2::<race_key>', venue real -> fee-bearing.
  * expanded panel     historical/resolved_markets_expanded.parquet at a horizon,
       cluster='exp::<race_group_id>'.
  * PM expand          data/pm_resolved_expand.parquet at a horizon, FEE-FREE
       (polymarket book but we also test the fee-free leg), cluster='pmexp::<rgid>'.
  * Kalshi political deep candles data/kalshi_political_deep.parquet (rec_type
       candle) at a horizon, cluster='kdeep::<series_ticker>'.

Every row's race_cluster is the NAMESPACED split cluster_id so EV/CI cluster by
the canonical independent unit and the DISCOVERY partition of split_full.parquet
is honoured (we hard-filter to split=='discovery').
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from dartboard.score import score_trades, _price_paid as _pp_raw, _round_trip_fee
from dartboard.stats import cluster_robust_t_p


def _pp(side: str, yes_price: float) -> float:
    return _pp_raw(side, yes_price, SLIPPAGE)


def _rt_fee(venue: str, price_paid: float, category: str) -> float:
    # outcome-independent for order-book venues; won/payout irrelevant here
    return _round_trip_fee(venue, price_paid, 1.0, True, 1.0, category)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "dartboard" / "split_full.parquet"
OUT = ROOT / "data" / "screen_results" / "favorite-longshot.json"
THETA = json.loads((ROOT / "data" / "calibration_theta.json").read_text())

SLIPPAGE = 0.005
LAG_MIN = 0.0          # daily/settled snapshots: no intraday tape to re-price
N_PERM = 200
SEED = 20260605
PLACEBO_BAND_LO, PLACEBO_BAND_HI = 0.45, 0.55   # toss-up null leg sanity

# ---------------------------------------------------------------------------
# Calibration maps
# ---------------------------------------------------------------------------

def _theta_for(venue: str, category: str, horizon_days: float) -> float:
    """Le(2026) power-logit theta for (venue,domain,horizon). Falls back to the
    venue-politics aggregate, then 1.0 (no recalibration)."""
    tv = THETA["theta_by_venue_horizon_domain"]
    dom = _domain(category)
    # horizon bucket
    h = horizon_days if horizon_days == horizon_days else 7.0
    if h < 0.04: b = "0-1h"
    elif h < 0.125: b = "1-3h"
    elif h < 0.25: b = "3-6h"
    elif h < 0.5: b = "6-12h"
    elif h < 1: b = "12-24h"
    elif h < 2: b = "24-48h"
    elif h < 7: b = "2d-1w"
    elif h < 30: b = "1w-1mo"
    else: b = "1mo+"
    v = "kalshi" if "kalshi" in venue else ("polymarket" if "poly" in venue else venue)
    try:
        cell = tv[v][dom].get(b)
        if cell is not None:
            return float(cell)
    except Exception:
        pass
    # polymarket aggregate politics
    try:
        agg = tv[v][dom].get("aggregate_mean")
        if agg is not None:
            return float(agg)
    except Exception:
        pass
    # kalshi politics fallback by horizon
    try:
        cell = tv["kalshi"]["politics"].get(b)
        if cell is not None:
            return float(cell)
    except Exception:
        pass
    return 1.0


def _domain(category: str) -> str:
    c = str(category).lower()
    if "politic" in c or "election" in c or c in ("senate", "house", "gov",
            "governor", "president", "pres", "primary", "mayor", "us_house",
            "us_senate"):
        return "politics"
    if "sport" in c:
        return "sports"
    if "crypto" in c:
        return "crypto"
    if "financ" in c or "econ" in c or "commod" in c:
        return "finance"
    if "weather" in c or "climate" in c:
        return "weather"
    if "entertain" in c or "mention" in c or "science" in c:
        return "entertainment"
    return "politics"


def _power_logit(p: np.ndarray, theta: float) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pt = p ** theta
    return pt / (pt + (1 - p) ** theta)


def _isotonic_map(p: np.ndarray, y: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    """Fit isotonic regression p->E[y] on (p,y) and evaluate at p_eval.
    Pure-numpy PAVA (no sklearn dependency)."""
    order = np.argsort(p, kind="mergesort")
    xs, ys = p[order], y[order].astype(float)
    n = len(xs)
    if n == 0:
        return p_eval.copy()
    # PAVA
    w = np.ones(n)
    val = ys.copy()
    # pool adjacent violators
    i = 0
    lvl_val = []
    lvl_w = []
    lvl_x = []
    for k in range(n):
        cv, cw, cx = val[k], w[k], xs[k]
        while lvl_val and lvl_val[-1] > cv:
            pv, pw, px = lvl_val.pop(), lvl_w.pop(), lvl_x.pop()
            cv = (pv * pw + cv * cw) / (pw + cw)
            cx = px  # left edge of pooled block
            cw = pw + cw
        lvl_val.append(cv); lvl_w.append(cw); lvl_x.append(cx)
    # reconstruct step function over sorted xs
    fitted = np.empty(n)
    idx = 0
    for bv, bw in zip(lvl_val, lvl_w):
        cnt = int(round(bw))
        fitted[idx:idx + cnt] = bv
        idx += cnt
    # interpolate at p_eval using xs (sorted) -> fitted (monotone)
    return np.interp(p_eval, xs, fitted)


def _platt_map(p: np.ndarray, y: np.ndarray, p_eval: np.ndarray) -> np.ndarray:
    """Platt scaling on logit(p): fit sigmoid(a+b*logit(p)) ~ y by IRLS."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(50):
        eta = X @ beta
        mu = 1 / (1 + np.exp(-eta))
        Wd = np.clip(mu * (1 - mu), 1e-6, None)
        grad = X.T @ (y - mu)
        H = X.T @ (X * Wd[:, None])
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    ze = np.log(np.clip(p_eval, 1e-6, 1 - 1e-6) / (1 - np.clip(p_eval, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-(beta[0] + beta[1] * ze)))


# ---------------------------------------------------------------------------
# Dataset builders -> one row per market on DISCOVERY, with split cluster id
# Columns: market_uid, race_cluster, entry_as_of, yes_price, yes_label, venue,
#          category, horizon_days, party, office
# ---------------------------------------------------------------------------

def _norm_label(s: pd.Series) -> pd.Series:
    """Normalize an outcome column (numeric 0/1, 0.0/1.0, or yes/no strings) to
    a clean 0/1 float Series with NaN where unmappable."""
    num = pd.to_numeric(s, errors="coerce")
    out = num.where(num.isin([0, 1]))
    if out.isna().any():
        txt = s.astype(str).str.lower().str.strip().map(
            {"yes": 1, "no": 0, "won": 1, "win": 1, "lost": 0, "lose": 0,
             "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
        out = out.fillna(txt)
    return out


def _split_map() -> dict:
    sp = pd.read_parquet(SPLIT)
    return dict(zip(sp["cluster_id"], sp["split"]))


_SPLITMAP = None
def _split_for(cluster_ids: pd.Series) -> pd.Series:
    global _SPLITMAP
    if _SPLITMAP is None:
        _SPLITMAP = _split_map()
    return cluster_ids.map(_SPLITMAP)


def ds_kalshi_allcat() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data" / "kalshi_allcat_resolved.parquet",
                         columns=["category", "event_ticker", "market_ticker",
                                  "close_time", "open_time", "result", "yes_label",
                                  "last_price", "mid", "yes_bid", "yes_ask"])
    df = df.dropna(subset=["event_ticker", "yes_label"])
    # entry price = real last traded price; require it in (0,1)
    px = pd.to_numeric(df["last_price"], errors="coerce")
    df = df[(px > 0) & (px < 1)].copy()
    df["yes_price"] = px[(px > 0) & (px < 1)].values
    df["race_cluster"] = "kalshi::" + df["event_ticker"].astype(str)
    df["market_uid"] = df["market_ticker"].astype(str)
    df["venue"] = "kalshi"
    df["category"] = df["category"].astype(str)
    # horizon: most settled snapshots are last-state; treat as 2d-1w default (theta)
    ct = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
    ot = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
    df["horizon_days"] = ((ct - ot).dt.total_seconds() / 86400.0).clip(lower=0)
    df["entry_as_of"] = ot.fillna(ct)
    df["yes_label"] = df["yes_label"].astype(int)
    df["party"] = ""
    df["office"] = df["category"]
    return _attach_split(df)


def _attach_split(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["split"] = _split_for(df["race_cluster"])
    df = df[df["split"] == "discovery"].copy()
    keep = ["market_uid", "race_cluster", "entry_as_of", "yes_price", "yes_label",
            "venue", "category", "horizon_days", "party", "office"]
    return df[keep].reset_index(drop=True)


def _panel_at_horizon(parquet, cluster_prefix, raw_id_col, price_col, label_src,
                      venue, horizon_days, tol=2.5, extra=None) -> pd.DataFrame:
    """Generic one-row-per-market builder from a daily panel at a horizon.
    label_src: ('col', name) reads a 0/1 col; ('outcome', name) maps yes/no.
    """
    cols = list({raw_id_col, price_col, "as_of"} |
                ({label_src[1]} if label_src else set()) | set(extra or []))
    df = pd.read_parquet(parquet, columns=[c for c in cols if c])
    df = df.dropna(subset=[raw_id_col, price_col])
    px = pd.to_numeric(df[price_col], errors="coerce")
    df = df[(px > 0) & (px < 1)].copy()
    df["yes_price"] = px[(px > 0) & (px < 1)].values
    # label
    if label_src[0] == "col":
        df["yes_label"] = pd.to_numeric(df[label_src[1]], errors="coerce")
    else:
        df["yes_label"] = df[label_src[1]].astype(str).str.lower().map(
            {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0,
             "win": 1, "won": 1, "lose": 0, "lost": 0})
    df = df.dropna(subset=["yes_label"])
    df["yes_label"] = df["yes_label"].astype(int)
    df["race_cluster"] = cluster_prefix + "::" + df[raw_id_col].astype(str)
    df["split"] = _split_for(df["race_cluster"])
    df = df[df["split"] == "discovery"].copy()
    if df.empty:
        return df
    # horizon selection if as_of + a resolution date are present (else take all,
    # one row per cluster = the median-priced quote as a stable single entry)
    df["as_of_dt"] = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    # collapse to ONE row per market_uid/cluster: pick quote nearest horizon if
    # we can compute days_to_res, else the row whose as_of is the latest (closest
    # to resolution) as a conservative single entry.
    df = df.sort_values([raw_id_col, "as_of_dt"])
    df["market_uid"] = df[raw_id_col].astype(str)
    # one entry per (market) -- last available quote (closest to resolution)
    one = df.groupby("market_uid", as_index=False).last()
    one["venue"] = venue
    one["entry_as_of"] = one["as_of_dt"]
    one["horizon_days"] = float(horizon_days)
    one["category"] = "politics"
    one["party"] = ""
    one["office"] = (one["office"].astype(str) if "office" in one.columns else "politics")
    keep = ["market_uid", "race_cluster", "entry_as_of", "yes_price", "yes_label",
            "venue", "category", "horizon_days", "party", "office"]
    for k in keep:
        if k not in one.columns:
            one[k] = ""
    return one[keep].reset_index(drop=True)


def ds_rmv2(horizon_days=7) -> pd.DataFrame:
    rm = pd.read_parquet(ROOT / "data" / "resolved_markets_v2.parquet")
    mo = pd.read_parquet(ROOT / "data" / "market_outcomes_v2.parquet")[
        ["canonical_market_uid", "yes_label"]]
    df = rm.merge(mo, on="canonical_market_uid", how="inner")
    df = df.dropna(subset=["race_key", "yes_price"])
    px = pd.to_numeric(df["yes_price"], errors="coerce")
    df = df[(px > 0) & (px < 1)].copy()
    df["yes_price"] = px[(px > 0) & (px < 1)].values
    df["race_cluster"] = "rmv2::" + df["race_key"].astype(str)
    df["split"] = _split_for(df["race_cluster"])
    df = df[df["split"] == "discovery"].copy()
    ed = pd.to_datetime(df["election_date"], utc=True, errors="coerce")
    ao = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["dtr"] = (ed - ao).dt.total_seconds() / 86400.0
    df = df.dropna(subset=["dtr"])
    df["_dist"] = (df["dtr"] - horizon_days).abs()
    df = df[df["_dist"] <= 3.0]
    if df.empty:
        return df
    df = df.sort_values(["canonical_market_uid", "_dist"])
    one = df.groupby("canonical_market_uid", as_index=False).first()
    one["market_uid"] = one["canonical_market_uid"].astype(str)
    one["venue"] = one["platform"].map({"polymarket": "polymarket",
        "predictit": "predictit", "kalshi": "kalshi", "manifold": "manifold"}).fillna("polymarket")
    one["entry_as_of"] = pd.to_datetime(one["as_of"], utc=True, errors="coerce")
    one["horizon_days"] = float(horizon_days)
    one["category"] = "politics"
    one["party"] = one.get("winner_party", "")
    one["office"] = one.get("office", "politics").astype(str)
    one["yes_label"] = one["yes_label"].astype(int)
    keep = ["market_uid", "race_cluster", "entry_as_of", "yes_price", "yes_label",
            "venue", "category", "horizon_days", "party", "office"]
    return one[keep].reset_index(drop=True)


def ds_expanded(horizon_days=7) -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "historical" / "resolved_markets_expanded.parquet",
        columns=["race_group_id", "office", "as_of", "price", "outcome",
                 "election_date", "is_play_money", "platform"])
    df = df.dropna(subset=["race_group_id", "price", "outcome"])
    px = pd.to_numeric(df["price"], errors="coerce")
    df = df[(px > 0) & (px < 1)].copy()
    df["yes_price"] = px[(px > 0) & (px < 1)].values
    df["yes_label"] = _norm_label(df["outcome"])
    df = df.dropna(subset=["yes_label"])
    df["race_cluster"] = "exp::" + df["race_group_id"].astype(str)
    df["split"] = _split_for(df["race_cluster"])
    df = df[df["split"] == "discovery"].copy()
    if df.empty:
        return df
    ed = pd.to_datetime(df["election_date"], utc=True, errors="coerce")
    ao = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["dtr"] = (ed - ao).dt.total_seconds() / 86400.0
    # one entry per group at the quote CLOSEST to the horizon (no hard cutoff so
    # markets without a clean election_date still contribute their latest quote)
    df["_dist"] = (df["dtr"] - horizon_days).abs()
    df["_dist"] = df["_dist"].fillna(1e9)
    df["as_of_dt"] = ao
    df = df.sort_values(["race_group_id", "_dist", "as_of_dt"])
    df["market_uid"] = df["race_group_id"].astype(str)  # group-level one bet
    one = df.groupby("market_uid", as_index=False).first()
    one["venue"] = one["platform"].fillna("polymarket").astype(str).str.lower().map(
        {"polymarket": "polymarket", "kalshi": "kalshi", "predictit": "predictit",
         "manifold": "manifold"}).fillna("polymarket")
    one["entry_as_of"] = pd.to_datetime(one["as_of"], utc=True, errors="coerce")
    one["horizon_days"] = float(horizon_days)
    one["category"] = "politics"
    one["party"] = ""
    one["office"] = one["office"].astype(str)
    one["yes_label"] = one["yes_label"].astype(int)
    keep = ["market_uid", "race_cluster", "entry_as_of", "yes_price", "yes_label",
            "venue", "category", "horizon_days", "party", "office"]
    return one[keep].reset_index(drop=True)


def ds_pmexp(horizon_days=7) -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data" / "pm_resolved_expand.parquet",
        columns=["conditionId", "race_group_id", "office", "as_of", "yes_price",
                 "outcome", "endDate", "category"])
    df = df.dropna(subset=["race_group_id", "yes_price", "outcome"])
    px = pd.to_numeric(df["yes_price"], errors="coerce")
    df = df[(px > 0) & (px < 1)].copy()
    df["yes_price"] = px[(px > 0) & (px < 1)].values
    df["yes_label"] = _norm_label(df["outcome"])
    df = df.dropna(subset=["yes_label"])
    df["race_cluster"] = "pmexp::" + df["race_group_id"].astype(str)
    df["split"] = _split_for(df["race_cluster"])
    df = df[df["split"] == "discovery"].copy()
    if df.empty:
        return df
    ed = pd.to_datetime(df["endDate"], utc=True, errors="coerce")
    ao = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["dtr"] = (ed - ao).dt.total_seconds() / 86400.0
    df["_dist"] = ((df["dtr"] - horizon_days).abs()).fillna(1e9)
    df["as_of_dt"] = ao
    df["market_uid"] = df["conditionId"].astype(str)
    df = df.sort_values(["market_uid", "_dist", "as_of_dt"])
    one = df.groupby("market_uid", as_index=False).first()
    one["venue"] = "polymarket"
    one["entry_as_of"] = pd.to_datetime(one["as_of"], utc=True, errors="coerce")
    one["horizon_days"] = float(horizon_days)
    one["category"] = one["category"].astype(str)
    one["party"] = ""
    one["office"] = one["office"].astype(str)
    one["yes_label"] = one["yes_label"].astype(int)
    keep = ["market_uid", "race_cluster", "entry_as_of", "yes_price", "yes_label",
            "venue", "category", "horizon_days", "party", "office"]
    return one[keep].reset_index(drop=True)


def ds_kdeep(horizon_days=7) -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data" / "kalshi_political_deep.parquet",
        columns=["rec_type", "series_ticker", "market_ticker", "as_of",
                 "close_time", "yes_price", "yes_label", "category"])
    df = df[df["rec_type"] == "candle"].copy()
    df = df.dropna(subset=["series_ticker", "yes_price", "yes_label"])
    px = pd.to_numeric(df["yes_price"], errors="coerce")
    df = df[(px > 0) & (px < 1)].copy()
    df["yes_price"] = px[(px > 0) & (px < 1)].values
    df["race_cluster"] = "kdeep::" + df["series_ticker"].astype(str)
    df["split"] = _split_for(df["race_cluster"])
    df = df[df["split"] == "discovery"].copy()
    if df.empty:
        return df
    ct = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
    ao = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["dtr"] = (ct - ao).dt.total_seconds() / 86400.0
    df["_dist"] = ((df["dtr"] - horizon_days).abs()).fillna(1e9)
    df["as_of_dt"] = ao
    df["market_uid"] = df["market_ticker"].astype(str)
    df = df.sort_values(["market_uid", "_dist", "as_of_dt"])
    one = df.groupby("market_uid", as_index=False).first()
    one["venue"] = "kalshi"
    one["entry_as_of"] = pd.to_datetime(one["as_of"], utc=True, errors="coerce")
    one["horizon_days"] = float(horizon_days)
    one["category"] = "politics"
    one["party"] = ""
    one["office"] = "politics"
    one["yes_label"] = one["yes_label"].astype(int)
    keep = ["market_uid", "race_cluster", "entry_as_of", "yes_price", "yes_label",
            "venue", "category", "horizon_days", "party", "office"]
    return one[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Signal -> side selector. Returns a trades frame (canonical) or empty.
# ---------------------------------------------------------------------------

def _build_trades(df: pd.DataFrame, side: pd.Series, strat: str,
                  fee_free=False) -> pd.DataFrame:
    """Canonical trades frame for score_trades from a (df, side) selection."""
    m = side.notna()
    d = df[m].copy()
    if d.empty:
        return pd.DataFrame()
    venue = "manifold" if fee_free else d["venue"]   # manifold venue => 0 fee path
    out = pd.DataFrame({
        "trade_id": [f"{strat}|{i}" for i in range(len(d))],
        "market_uid": d["market_uid"].values,
        "race_cluster": d["race_cluster"].values,
        "entry_as_of": d["entry_as_of"].values,
        "entry_price": d["yes_price"].astype(float).values,
        "side": side[m].values,
        "size": 1.0,
        "venue": (venue.values if hasattr(venue, "values") else [venue] * len(d)),
        "resolved_outcome": d["yes_label"].astype(int).values,
        "category": [_fee_category(c) for c in d["category"].values],
    })
    return out


# Polymarket fee model's known categories; map everything else -> 'politics'
# (these are election markets) or the closest known domain.
_FEE_CATS = {"crypto", "culture", "economics", "finance", "geopolitics",
             "mentions", "other", "politics", "sports", "tech", "weather"}
_FEE_CAT_ALIAS = {
    "elections": "politics", "election": "politics", "us-current-affairs": "politics",
    "climate and weather": "weather", "climate": "weather", "financials": "finance",
    "commodities": "finance", "economics": "economics", "exotics": "other",
    "entertainment": "culture", "science and technology": "tech",
    "companies": "finance", "world": "geopolitics", "health": "other",
    "social": "culture", "education": "other",
}
def _fee_category(c) -> str:
    s = str(c).lower().strip()
    if s in _FEE_CATS:
        return s
    if s in _FEE_CAT_ALIAS:
        return _FEE_CAT_ALIAS[s]
    return "politics"


def _edge_sides(df, theta=None, tau=0.0, band=None, leg="both",
                cal=None, fit_df=None) -> pd.Series:
    """Compute per-row trade SIDE for a debias/FLB variant.

    p_star: power-logit(theta) if theta given; else isotonic/platt fit on fit_df
            (DISCOVERY) and applied to df; else empirical-band winrate map.
    band  : optional (lo,hi) price filter applied to entry yes_price.
    leg   : 'favorite_only' (YES on edge>tau only), 'longshot_short'
            (NO on edge<-tau only, low-price), or 'both'.
    Returns Series of 'YES'/'NO'/NaN aligned to df.index.
    """
    p = df["yes_price"].astype(float).to_numpy()
    if cal in ("isotonic", "platt") and fit_df is not None and len(fit_df) > 30:
        fp = fit_df["yes_price"].astype(float).to_numpy()
        fy = fit_df["yes_label"].astype(int).to_numpy()
        pstar = (_isotonic_map(fp, fy, p) if cal == "isotonic"
                 else _platt_map(fp, fy, p))
    elif theta is not None:
        pstar = _power_logit(p, float(theta))
    else:
        # empirical band-winrate map fit on fit_df (or df if None)
        src = fit_df if fit_df is not None else df
        edges = np.linspace(0, 1, 21)
        sp = src["yes_price"].astype(float).to_numpy()
        sy = src["yes_label"].astype(int).to_numpy()
        idx = np.clip(np.digitize(sp, edges) - 1, 0, 19)
        wr = np.full(20, np.nan)
        for b in range(20):
            sel = idx == b
            if sel.sum() >= 10:
                wr[b] = sy[sel].mean()
        pe = np.clip(np.digitize(p, edges) - 1, 0, 19)
        pstar = np.where(np.isnan(wr[pe]), p, wr[pe])
    edge = pstar - p
    side = np.full(len(df), None, dtype=object)
    inband = np.ones(len(df), bool)
    if band is not None:
        inband = (p >= band[0]) & (p < band[1])
    if leg in ("favorite_only", "both"):
        sel = inband & (edge > tau)
        side[sel] = "YES"
    if leg in ("longshot_short", "both"):
        sel = inband & (edge < -tau)
        side[sel] = "NO"
    if leg == "favorite_long_low_short":
        side[inband & (edge > tau)] = "YES"
        side[inband & (edge < -tau)] = "NO"
    return pd.Series(side, index=df.index)


def _flat_band(df, band, leg, tau=0.0, fit_df=None) -> pd.Series:
    """Pure empirical-band carry (no theta): in band, take the side the
    discovery winrate-vs-price gap implies. favorite_only=>YES, longshot_short=>NO."""
    src = fit_df if fit_df is not None else df
    sp = src["yes_price"].astype(float).to_numpy()
    sy = src["yes_label"].astype(int).to_numpy()
    in_src = (sp >= band[0]) & (sp < band[1])
    if in_src.sum() < 10:
        return pd.Series([None] * len(df), index=df.index)
    wr = sy[in_src].mean()
    meanp = sp[in_src].mean()
    p = df["yes_price"].astype(float).to_numpy()
    inband = (p >= band[0]) & (p < band[1])
    side = np.full(len(df), None, dtype=object)
    if leg == "favorite_only":
        if wr - meanp > tau:
            side[inband] = "YES"
    elif leg == "longshot_short":
        if meanp - wr > tau:   # overpriced => sell
            side[inband] = "NO"
    else:  # both: direction by sign of (wr-meanp)
        if wr - meanp > tau:
            side[inband] = "YES"
        elif meanp - wr > tau:
            side[inband] = "NO"
    return pd.Series(side, index=df.index)


# ---------------------------------------------------------------------------
# Placebo (identical leak rules to dartboard/stats.py)
# ---------------------------------------------------------------------------

def placebo(df, side_fn, true_ev, cluster_se, n_perm=N_PERM, seed=SEED):
    """Outcome-relabel placebo (VECTORIZED). Permute yes_label at the market
    level, rebuild sides via the SAME side_fn, recompute net EV/trade. Leak
    rules copied verbatim from stats.py.

    For order-book venues the per-trade fee + price_paid are outcome-independent,
    so we precompute them ONCE on the FULL df (every row that COULD trade) and
    index by the side mask each permutation -- algebraically identical to
    score_trades but ~1000x faster. (Predictit's fee is outcome-dependent; the
    election panel carries <20 predictit rows so this is immaterial and, when
    present, conservative since we hold its fee at the entry value.)
    """
    rng = np.random.default_rng(seed)
    base = df.reset_index(drop=True).copy()
    labels = base["yes_label"].to_numpy().copy()
    n = len(base)
    # Precompute price_paid + fee for BOTH possible sides per row (so any side_fn
    # selection re-indexes correctly). We need side to know price_paid; but side
    # can change per permutation. So precompute per-row for the side the side_fn
    # picks under the TRUE labels is NOT valid. Instead precompute for YES and NO
    # and pick by the realized side mask each perm.
    yp = base["yes_price"].astype(float).to_numpy()
    venue = (["manifold"] * n if False else base["venue"].astype(str).str.lower().tolist())
    cats = [_fee_category(c) for c in base["category"].to_numpy()]
    pp_yes = np.array([_pp("YES", yp[i]) for i in range(n)])
    pp_no = np.array([_pp("NO", yp[i]) for i in range(n)])
    fee_yes = np.array([_rt_fee(venue[i], pp_yes[i], cats[i]) for i in range(n)])
    fee_no = np.array([_rt_fee(venue[i], pp_no[i], cats[i]) for i in range(n)])
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        pdf = base.copy()
        pdf["yes_label"] = perm
        s = side_fn(pdf).to_numpy()
        m = s != None  # noqa: E711
        if not m.any():
            null.append(np.nan); continue
        sidey = (s[m] == "YES")
        lab = perm[m].astype(int)
        pp = np.where(sidey, pp_yes[m], pp_no[m])
        fe = np.where(sidey, fee_yes[m], fee_no[m])
        payout = np.where(sidey, (lab == 1).astype(float), (lab == 0).astype(float))
        null.append(float(((payout - pp) - fe).mean()))
    arr = np.array(null, float)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0 or true_ev != true_ev:
        return {"placebo_null_mean": float("nan"), "placebo_leak_suspected": False,
                "placebo_p_one_sided": float("nan"), "placebo_n_perm": n_perm}
    null_mean = float(valid.mean())
    null_std = float(valid.std(ddof=1)) if len(valid) > 1 else float("nan")
    p_ge = float(np.mean(valid >= true_ev))
    scale = cluster_se if (cluster_se == cluster_se and cluster_se > 0) else (
        null_std if null_std == null_std else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return {"placebo_null_mean": null_mean, "placebo_null_std": null_std,
            "placebo_p_one_sided": p_ge,
            "placebo_leak_suspected": bool(rule_a or rule_b),
            "placebo_n_perm": int(len(valid))}


# ---------------------------------------------------------------------------
# Variant runner
# ---------------------------------------------------------------------------

def run_variant(name, reg_id, df, side_fn, fee_free=False, run_placebo=True):
    sides = side_fn(df)
    tr = _build_trades(df, sides, name, fee_free=fee_free)
    if tr.empty or tr["race_cluster"].nunique() < 2:
        return {"name": name, "reg_id": reg_id, "n_trades": int(len(tr)),
                "n_clusters": int(tr["race_cluster"].nunique() if not tr.empty else 0),
                "net_ev": float("nan"), "skipped": "too_few_trades_or_clusters"}
    res = score_trades(tr, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)
    tp = cluster_robust_t_p(res.ev_per_trade_net, res.cluster_se, res.n_clusters)
    row = {
        "name": name, "reg_id": reg_id,
        "n_trades": res.n_trades, "n_clusters": res.n_clusters,
        "net_ev": res.ev_per_trade_net, "gross_ev": res.ev_per_trade_gross,
        "ci_lo": res.ev_ci95_lo, "ci_hi": res.ev_ci95_hi,
        "cluster_se": res.cluster_se, "win_rate": res.win_rate,
        "brier_skill": res.brier_skill, "clv": res.clv, "mean_fee": res.mean_fee,
        "t": tp["t"], "df": tp["df"], "p_two_sided": tp["p_two_sided"],
        "used_intraday": False, "fee_free": bool(fee_free),
    }
    if run_placebo:
        pl = placebo(df, side_fn, res.ev_per_trade_net, res.cluster_se)
        row.update(pl)
    return row


def main():
    print("Loading datasets...")
    kal = ds_kalshi_allcat()
    print(f"  kalshi_allcat discovery rows={len(kal)} clusters={kal['race_cluster'].nunique()}")
    kal_pol = kal[kal["category"].str.lower().isin(["politics", "elections"])].copy()
    print(f"  kalshi politics/elections rows={len(kal_pol)} clusters={kal_pol['race_cluster'].nunique()}")
    kal_sports = kal[kal["category"].str.lower() == "sports"].copy()
    rmv2 = ds_rmv2(7)
    print(f"  rmv2 T-7 rows={len(rmv2)} clusters={rmv2['race_cluster'].nunique()}")
    expd = ds_expanded(7)
    print(f"  expanded T-7 rows={len(expd)} clusters={expd['race_cluster'].nunique()}")
    pmexp = ds_pmexp(7)
    print(f"  pmexp T-7 rows={len(pmexp)} clusters={pmexp['race_cluster'].nunique()}")
    kdeep = ds_kdeep(7)
    print(f"  kdeep T-7 rows={len(kdeep)} clusters={kdeep['race_cluster'].nunique()}")

    # POOLED election panel (rmv2 + expanded + pmexp + kdeep) for the daily-panel
    # FLB tests (larger n, namespaced clusters keep independence honest).
    panel = pd.concat([rmv2, expd, pmexp, kdeep], ignore_index=True)
    print(f"  POOLED election panel rows={len(panel)} clusters={panel['race_cluster'].nunique()}")

    rows = []

    def L(theta=None, tau=0.0, band=None, leg="both", cal=None, fit_df=None):
        return lambda d: _edge_sides(d, theta=theta, tau=tau, band=band, leg=leg,
                                     cal=cal, fit_df=(fit_df if fit_df is not None else d))

    def FB(band, leg, tau=0.0, fit_df=None):
        return lambda d: _flat_band(d, band, leg, tau=tau,
                                    fit_df=(fit_df if fit_df is not None else d))

    # tau ~ fee+half-spread+slippage proxy
    TAU = 0.02

    # ---- FLB global debias maps (#230, #247 theta grid, #574 cross-domain) ----
    # 230: power-logit theta (Le politics) all bands, kalshi politics
    rows.append(run_variant("FLB230_global_debias_kalshi_politics", 230, kal_pol,
        L(theta=_theta_for("kalshi", "politics", 7), tau=TAU, leg="both")))
    # 230 on pooled election panel
    rows.append(run_variant("FLB230_global_debias_panel", 230, panel,
        L(theta=_theta_for("polymarket", "politics", 7), tau=TAU, leg="both")))
    # 247 theta grid sweep (kalshi politics) -- each grid theta a separate variant
    for th in [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]:
        rows.append(run_variant(f"FLB247_theta_{th}_kalshi_politics", 247, kal_pol,
            L(theta=th, tau=TAU, leg="both")))
    # 270 theta-from-Le frozen deploy (no in-sample fit) on panel
    rows.append(run_variant("FLB270_theta_le2026_panel", 270, panel,
        L(theta=1.31, tau=TAU, leg="both")))

    # ---- isotonic / Platt debias maps (fit on SAME discovery, in-sample) ----
    rows.append(run_variant("FLB_isotonic_kalshi_politics", 230, kal_pol,
        L(cal="isotonic", tau=TAU, leg="both")))
    rows.append(run_variant("FLB_platt_kalshi_politics", 230, kal_pol,
        L(cal="platt", tau=TAU, leg="both")))
    rows.append(run_variant("FLB_isotonic_panel", 230, panel,
        L(cal="isotonic", tau=TAU, leg="both")))

    # ---- per-band favorite-only carry (#231-235, #273) ----
    fav_bands = [(0.50, 0.60, 231), (0.60, 0.70, 232), (0.70, 0.80, 233),
                 (0.80, 0.90, 234), (0.90, 0.95, 235)]
    for lo, hi, rid in fav_bands:
        rows.append(run_variant(f"FLB{rid}_fav_{lo}_{hi}_kalshi", rid, kal_pol,
            FB((lo, hi), "favorite_only", tau=0.0)))
        rows.append(run_variant(f"FLB{rid}_fav_{lo}_{hi}_panel", rid, panel,
            FB((lo, hi), "favorite_only", tau=0.0)))
    # 273 deployable core band 0.60-0.85 favorite-only
    rows.append(run_variant("FLB273_fav_0.60_0.85_kalshi", 273, kal_pol,
        FB((0.60, 0.85), "favorite_only")))
    rows.append(run_variant("FLB273_fav_0.60_0.85_panel", 273, panel,
        FB((0.60, 0.85), "favorite_only")))

    # ---- longshot-short bands (#236-238, #49, #539) ----
    ls_bands = [(0.01, 0.05, 236), (0.05, 0.10, 237), (0.10, 0.20, 238)]
    for lo, hi, rid in ls_bands:
        rows.append(run_variant(f"FLB{rid}_short_{lo}_{hi}_kalshi", rid, kal_pol,
            FB((lo, hi), "longshot_short")))
        rows.append(run_variant(f"FLB{rid}_short_{lo}_{hi}_panel", rid, panel,
            FB((lo, hi), "longshot_short")))
    # 49 deep-tail short 0.01-0.06
    rows.append(run_variant("FLB49_deeptail_short_kalshi", 49, kal_pol,
        FB((0.01, 0.06), "longshot_short")))
    rows.append(run_variant("FLB49_deeptail_short_panel", 49, panel,
        FB((0.01, 0.06), "longshot_short")))
    # 539 deep-longshot 0-0.05 sell-the-noise
    rows.append(run_variant("FLB539_selltheNoise_0_0.05_kalshi", 539, kal_pol,
        FB((0.001, 0.05), "longshot_short")))
    rows.append(run_variant("FLB539_selltheNoise_0_0.05_panel", 539, panel,
        FB((0.001, 0.05), "longshot_short")))

    # ---- both-legs barbell (#239) ----
    rows.append(run_variant("FLB239_barbell_kalshi", 239, kal_pol,
        lambda d: _flb_barbell(d, fav_lo=0.70, ls_hi=0.10)))
    rows.append(run_variant("FLB239_barbell_panel", 239, panel,
        lambda d: _flb_barbell(d, fav_lo=0.70, ls_hi=0.10)))

    # ---- venue-specific debias (#250 PM fee-free, #251 kalshi fee, #252 predictit)
    rows.append(run_variant("FLB250_pm_feefree_debias", 250, pmexp,
        L(theta=1.31, tau=TAU, leg="both"), fee_free=True))
    rows.append(run_variant("FLB251_kalshi_fee_debias", 251, kal_pol,
        L(theta=_theta_for("kalshi", "politics", 7), tau=TAU, leg="both")))
    pred = panel[panel["venue"] == "predictit"].copy()
    if len(pred) > 20:
        rows.append(run_variant("FLB252_predictit_debias", 252, pred,
            L(theta=1.31, tau=TAU, leg="both")))
    else:
        rows.append({"name": "FLB252_predictit_debias", "reg_id": 252,
                     "n_trades": len(pred), "n_clusters": int(pred["race_cluster"].nunique()),
                     "net_ev": float("nan"), "skipped": "predictit_n<20"})

    # ---- office-stratified (#255) on panel + kalshi-by-category ----
    for off, sub in panel.groupby(panel["office"].astype(str).str.lower()):
        if len(sub) < 40 or sub["race_cluster"].nunique() < 20:
            continue
        rows.append(run_variant(f"FLB255_office_{off[:18]}", 255, sub,
            L(theta=1.31, tau=TAU, leg="both")))

    # ---- cross-domain calibration transfer (#574): fit map on SPORTS, apply to
    #      ELECTIONS. Election N no longer binding (placebo must still collapse). ----
    if len(kal_sports) > 200 and len(kal_pol) > 20:
        rows.append(run_variant("FLB574_xdomain_sports2politics_isotonic", 574, kal_pol,
            L(cal="isotonic", tau=TAU, leg="both", fit_df=kal_sports)))
        rows.append(run_variant("FLB574_xdomain_sports2politics_platt", 574, kal_pol,
            L(cal="platt", tau=TAU, leg="both", fit_df=kal_sports)))
    # also transfer kalshi-all (non-politics) -> panel
    kal_nonpol = kal[~kal["category"].str.lower().isin(["politics", "elections"])].copy()
    if len(kal_nonpol) > 500:
        rows.append(run_variant("FLB574_xdomain_kalshiAll2panel_isotonic", 574, panel,
            L(cal="isotonic", tau=TAU, leg="both", fit_df=kal_nonpol)))

    # ---- partisan-asymmetry (#254): theta split by winner_party (panel) ----
    if "party" in panel.columns and panel["party"].astype(str).str.len().gt(0).any():
        for pty in ["D", "R", "DEM", "REP", "Democratic", "Republican"]:
            sub = panel[panel["party"].astype(str).str.upper().str.startswith(pty.upper()[:1])
                        & panel["party"].astype(str).ne("")]
            if len(sub) >= 40 and sub["race_cluster"].nunique() >= 20:
                rows.append(run_variant(f"FLB254_party_{pty[:3]}", 254, sub,
                    L(theta=1.31, tau=TAU, leg="both")))
                break

    # ---- placebo-band null leg (#272): toss-ups 0.45-0.55, expect ~0 edge ----
    rows.append(run_variant("FLB272_placebo_band_kalshi", 272, kal_pol,
        FB((PLACEBO_BAND_LO, PLACEBO_BAND_HI), "both")))
    rows.append(run_variant("FLB272_placebo_band_panel", 272, panel,
        FB((PLACEBO_BAND_LO, PLACEBO_BAND_HI), "both")))

    # ---- cluster-robust pooled one-bet-per-cluster (#274): aggregate to cluster
    rows.append(run_variant("FLB274_cluster_pooled_panel", 274,
        _one_bet_per_cluster(panel, theta=1.31, tau=TAU),
        L(theta=1.31, tau=TAU, leg="both")))

    # ---- horizon sweep (#240-243, #271): T-1/3/14/30 on rmv2 ----
    for h, rid in [(1, 240), (3, 241), (14, 242), (30, 243)]:
        d = ds_rmv2(h)
        if len(d) < 40 or d["race_cluster"].nunique() < 20:
            rows.append({"name": f"FLB{rid}_horizon_T{h}_rmv2", "reg_id": rid,
                         "n_trades": len(d), "n_clusters": int(d["race_cluster"].nunique()),
                         "net_ev": float("nan"), "skipped": "n<40_or_clusters<20"})
            continue
        rows.append(run_variant(f"FLB{rid}_horizon_T{h}_rmv2", rid, d,
            L(theta=1.31, tau=TAU, leg="both")))

    # ---- legacy behavioral FLB-adjacent templates (#529 CPT overlay, #66 base-rate
    #      neglect favorite overbet => SHORT favorites; #47 CPT near-certainty) ----
    rows.append(run_variant("B529_cpt_skew_fade_kalshi", 529, kal_pol,
        lambda d: _cpt_overlay(d)))
    rows.append(run_variant("B66_baserate_neglect_fav_overbet_short_kalshi", 66, kal_pol,
        FB((0.85, 0.999), "longshot_short")))  # if favorites overbet => short high band
    rows.append(run_variant("B47_cpt_near_certainty_carry_kalshi", 47, kal_pol,
        FB((0.95, 0.999), "favorite_only")))   # near-certainty underpriced => buy

    # ---------- WRITE ----------
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # clean NaN -> null for JSON
    def clean(r):
        return {k: (None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v)
                for k, v in r.items()}
    payload = {
        "family": "favorite-longshot",
        "class_covered": "behavioral (favorite-longshot / calibration / longshot-fade)",
        "slippage": SLIPPAGE, "lag_min": LAG_MIN, "tau": TAU, "n_perm": N_PERM,
        "datasets": {
            "kalshi_allcat_politics": {"rows": len(kal_pol), "clusters": int(kal_pol["race_cluster"].nunique())},
            "kalshi_allcat_all": {"rows": len(kal), "clusters": int(kal["race_cluster"].nunique())},
            "pooled_election_panel": {"rows": len(panel), "clusters": int(panel["race_cluster"].nunique())},
            "rmv2_T7": {"rows": len(rmv2), "clusters": int(rmv2["race_cluster"].nunique())},
            "expanded_T7": {"rows": len(expd), "clusters": int(expd["race_cluster"].nunique())},
            "pmexp_T7": {"rows": len(pmexp), "clusters": int(pmexp["race_cluster"].nunique())},
            "kdeep_T7": {"rows": len(kdeep), "clusters": int(kdeep["race_cluster"].nunique())},
        },
        "variants": [clean(r) for r in rows],
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {OUT}  ({len(rows)} variants)")
    # quick console summary
    ok = [r for r in rows if r.get("net_ev") is not None and not (isinstance(r.get("net_ev"), float) and math.isnan(r.get("net_ev", float('nan'))))]
    ok = [r for r in ok if "skipped" not in r]
    ok.sort(key=lambda r: r["net_ev"], reverse=True)
    for r in ok[:8]:
        print(f"  {r['name'][:46]:46s} ev={r['net_ev']:+.4f} n={r['n_trades']} "
              f"clust={r['n_clusters']} p={r.get('p_two_sided')} "
              f"leak={r.get('placebo_leak_suspected')}")
    return payload


def _flb_barbell(d, fav_lo=0.70, ls_hi=0.10):
    p = d["yes_price"].astype(float).to_numpy()
    side = np.full(len(d), None, dtype=object)
    side[p > fav_lo] = "YES"
    side[p < ls_hi] = "NO"
    return pd.Series(side, index=d.index)


def _cpt_overlay(d):
    """#529: BUY YES in [0.80,0.97], SELL YES in [0.03,0.20], no-trade middle."""
    p = d["yes_price"].astype(float).to_numpy()
    side = np.full(len(d), None, dtype=object)
    side[(p >= 0.80) & (p <= 0.97)] = "YES"
    side[(p >= 0.03) & (p <= 0.20)] = "NO"
    return pd.Series(side, index=d.index)


def _one_bet_per_cluster(df, theta=1.31, tau=0.02):
    """#274: collapse to ONE net bet per namespaced cluster. Net edge = mean over
    cluster of (p_star-p); keep one synthetic row per cluster at the mean price
    and the cluster's modal label."""
    g = df.copy()
    g["pstar"] = _power_logit(g["yes_price"].astype(float).to_numpy(), theta)
    g["edge"] = g["pstar"] - g["yes_price"].astype(float)
    agg = g.groupby("race_cluster").agg(
        yes_price=("yes_price", "mean"),
        yes_label=("yes_label", lambda s: int(round(s.mean()))),
        edge=("edge", "mean"),
        venue=("venue", "first"), category=("category", "first"),
        office=("office", "first"), party=("party", "first"),
        entry_as_of=("entry_as_of", "first"),
    ).reset_index()
    agg["market_uid"] = agg["race_cluster"]
    agg["horizon_days"] = 7.0
    return agg


if __name__ == "__main__":
    main()
