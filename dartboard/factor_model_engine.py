"""
factor_model_engine.py -- ONE vectorized executor for the 'factor-model' family.

Covers the registry's factor-model class: PCA national-environment residual
reversion (1/3/5-factor, z-cutoffs, refit windows), PC2 geo/demographic-lean
long-short baskets, factor-momentum (rank-persistence of idiosyncratic returns),
hierarchical (region->race) two-level residual baskets, vol-targeted residual
reversion, liquidity-gated residual reversion, and fundamentals-anchored
cross-sectional residual baskets (using the features_v2 fundamentals proxy).

DESIGN (all causal, trailing-window, leak-free):
  * Build a per-cycle DAILY wide panel of logit(yes_price), one quote per
    market-day (last quote of the day), forward-filled across a market's active
    span ONLY (no fill before first quote / after last quote).
  * Each decision day t (with >= min_cross_N live markets), run a PCA on the
    trailing window of daily logit *changes* (causal: rows strictly < t), get
    PC loadings, reconstruct each market from the top-k PCs, residual r_i, and
    z-standardize r_i by its trailing residual std.
  * Signal -> side: reversion fades |z|>entry_z (long YES where z<<0 i.e.
    underpriced vs factor, short YES where z>>0); momentum goes WITH trailing
    idiosyncratic return; baskets long bottom-decile / short top-decile of the
    chosen residual.
  * Each selected (market, day) becomes ONE trade HELD TO RESOLUTION (the
    harness settles to $0/$1). race_cluster == race_key so CIs/placebo are
    IDENTICAL to the dartboard harness. We score with dartboard.score and test
    with dartboard.stats so EV/CI/placebo are computed identically.

To keep darts from being dominated by a single race's many days, a per-race
de-duplication policy ('one_per_race') keeps the single STRONGEST-signal day per
race per side; 'all_days' keeps every qualifying day (still cluster-robust, but
many trades per cluster). Default = one_per_race (honest, avoids pseudo-n).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load, DartData
from .score import score_trades
from .stats import cluster_robust_t_p, placebo_test
from .base import empty_trades, _tid

EPS = 1e-6

# --- census region proxy for hierarchical / region-neutral variants ----------
_REGION = {
    # Northeast
    "CT": "NE", "ME": "NE", "MA": "NE", "NH": "NE", "RI": "NE", "VT": "NE",
    "NJ": "NE", "NY": "NE", "PA": "NE",
    # Midwest
    "IL": "MW", "IN": "MW", "MI": "MW", "OH": "MW", "WI": "MW", "IA": "MW",
    "KS": "MW", "MN": "MW", "MO": "MW", "NE_": "MW", "ND": "MW", "SD": "MW",
    # South
    "DE": "S", "FL": "S", "GA": "S", "MD": "S", "NC": "S", "SC": "S", "VA": "S",
    "WV": "S", "AL": "S", "KY": "S", "MS": "S", "TN": "S", "AR": "S", "LA": "S",
    "OK": "S", "TX": "S", "DC": "S",
    # West
    "AZ": "W", "CO": "W", "ID": "W", "MT": "W", "NV": "W", "NM": "W", "UT": "W",
    "WY": "W", "AK": "W", "CA": "W", "HI": "W", "OR": "W", "WA": "W",
}


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Panel preparation (shared, computed once)
# ---------------------------------------------------------------------------

def prepare_panel(split: str = "discovery") -> pd.DataFrame:
    """Return a tidy market-day frame for the chosen split (real-money only),
    one row per (market, date) carrying the LAST quote of the day plus metadata
    needed by every variant."""
    d = load()
    p = d.for_split(split)
    p = p[~p["is_play_money"].astype(bool)].copy()
    p["date"] = pd.to_datetime(p["as_of"]).dt.normalize()
    p = p.sort_values("as_of")
    g = p.groupby(["canonical_market_uid", "date"], as_index=False).last()
    g["logit"] = _logit(g["yes_price"].to_numpy())
    g["region"] = g["state"].map(_REGION).fillna("OTH")
    g["chamber"] = g["office"].astype(str)
    return g


def _build_cube(g: pd.DataFrame):
    """Per cycle: wide [date x market] logit matrix, active-span ffill.
    Returns dict cycle -> (wide_logit, meta) where meta has per-market region/
    chamber/venue/last as_of/last yes_price/resolved label/cluster."""
    cubes = {}
    for cyc, sub in g.groupby("cycle"):
        dates = np.sort(sub["date"].unique())
        mkts = sub["canonical_market_uid"].unique()
        if len(dates) < 5 or len(mkts) < 5:
            continue
        wide = (sub.pivot_table(index="date", columns="canonical_market_uid",
                                values="logit", aggfunc="last")
                   .reindex(dates).sort_index())
        # active-span ffill: only fill BETWEEN first and last real quote
        first = wide.apply(lambda c: c.first_valid_index())
        last = wide.apply(lambda c: c.last_valid_index())
        filled = wide.ffill()
        for m in wide.columns:
            fi, la = first[m], last[m]
            if fi is None:
                continue
            mask = (wide.index < fi) | (wide.index > la)
            filled.loc[mask, m] = np.nan
        cubes[cyc] = (filled, sub)
    return cubes


# ---------------------------------------------------------------------------
# Core signal engines (vectorized over markets; loop only over decision days)
# ---------------------------------------------------------------------------

def _pca_residual_z(window_changes: np.ndarray, level_today: np.ndarray,
                    n_factors: int):
    """Given a trailing window of daily logit-CHANGES (rows=days, cols=markets,
    NaNs allowed) and today's logit LEVEL vector, fit PCA on the change cov,
    reconstruct today's level from top-k PCs (cross-sectional regression of the
    level onto the PC loadings), return residual and per-market trailing
    residual std (from the window) for z-scoring. Returns (resid, z, exp_var)."""
    X = window_changes
    valid_cols = ~np.all(np.isnan(X), axis=0)
    # require columns with enough history
    col_count = np.sum(~np.isnan(X), axis=0)
    good = valid_cols & (col_count >= 3) & ~np.isnan(level_today)
    m = good.sum()
    if m < 4:
        return None
    Xg = X[:, good]
    # column-mean-impute remaining NaNs for the covariance
    cmean = np.nanmean(Xg, axis=0)
    Xi = np.where(np.isnan(Xg), cmean, Xg)
    Xc = Xi - Xi.mean(axis=0, keepdims=True)
    # cov over markets (cols)
    C = np.cov(Xc, rowvar=False)
    if not np.all(np.isfinite(C)):
        return None
    try:
        evals, evecs = np.linalg.eigh(C)
    except np.linalg.LinAlgError:
        return None
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    tot = evals[evals > 0].sum()
    k = int(min(n_factors, evecs.shape[1]))
    if k < 1 or tot <= 0:
        return None
    L = evecs[:, :k]                       # loadings (markets x k)
    exp_var = float(evals[:k].sum() / tot)
    # reconstruct today's LEVEL from the PCs via cross-sectional regression of
    # the (centered) level onto loadings -> factor scores f; recon = L @ f
    lvl = level_today[good]
    lvl_c = lvl - lvl.mean()
    # least squares f = (L'L)^-1 L' lvl_c
    try:
        f = np.linalg.lstsq(L, lvl_c, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    recon = L @ f
    resid_full = lvl_c - recon
    # trailing residual std per market: residual of each window day vs same L
    Fwin = Xc @ L                           # (days x k) scores
    recon_win = Fwin @ L.T                  # (days x markets)
    resid_win = Xc - recon_win
    rstd = np.nanstd(resid_win, axis=0)
    rstd = np.where(rstd > EPS, rstd, np.nan)
    z = resid_full / rstd
    out = {
        "markets_idx": np.where(good)[0],
        "resid": resid_full,
        "z": z,
        "exp_var": exp_var,
        "loadings": L,
        "resid_win": resid_win,
        "scores_win": Fwin,
    }
    return out


def generate_trades(variant: dict, split: str = "discovery",
                    g: pd.DataFrame | None = None) -> pd.DataFrame:
    """Map a variant param dict -> canonical trades frame (held to resolution).

    variant keys:
      mode          : 'reversion'|'basket'|'momentum'|'hier'
      n_factors     : int
      refit_window  : trailing days for PCA
      entry_z       : float (reversion)
      selection     : 'decile'|'quintile'|'tercile' (basket)
      direction     : 'reversion'|'momentum'
      lookback_L    : momentum lookback days
      hold_H        : (held-to-resolution always here; H informs re-rank cadence)
      min_cross_N   : min live markets to act
      min_exp_var   : hard stop if PC explained var below this
      group         : None|'region'|'chamber' (hierarchical 2nd-level demeaning)
      liquidity_gate: None|int  (min trailing 7d on-chain fills; needs onchain)
      fundamentals  : None|list of feature cols (cross-sectional regression resid)
      sizing        : 'flat'|'inv_resid_vol'
      dedup         : 'one_per_race'|'all_days'
      step_days     : decision-day stride (speed; default 3)
    """
    if g is None:
        g = prepare_panel(split)
    name = variant.get("name", "fm")
    mode = variant.get("mode", "reversion")
    n_factors = int(variant.get("n_factors", 1))
    win = int(variant.get("refit_window", 30))
    entry_z = float(variant.get("entry_z", 2.0))
    selection = variant.get("selection", "decile")
    direction = variant.get("direction", "reversion")
    lookback_L = int(variant.get("lookback_L", 10))
    min_cross_N = int(variant.get("min_cross_N", 8))
    min_exp_var = float(variant.get("min_exp_var", 0.0))
    group = variant.get("group", None)
    sizing = variant.get("sizing", "flat")
    dedup = variant.get("dedup", "one_per_race")
    step = int(variant.get("step_days", 3))
    fundamentals = variant.get("fundamentals", None)

    frac = {"decile": 0.10, "quintile": 0.20, "tercile": 1/3.0}.get(selection, 0.10)

    # fundamentals-anchored variants use a separate cross-sectional regression
    if fundamentals is not None:
        return _fundamentals_trades(variant, split, g, fundamentals, frac,
                                    min_cross_N, dedup, name)

    cubes = _build_cube(g)
    recs = []  # (market, date, side, signal_strength, size, region, chamber)
    meta_by_cyc = {}

    for cyc, (wide, sub) in cubes.items():
        dates = wide.index.to_numpy()
        mkts = np.array(wide.columns)
        M = wide.to_numpy(dtype=float)         # days x markets (levels)
        dM = np.vstack([np.full((1, M.shape[1]), np.nan), np.diff(M, axis=0)])
        # per-market static meta (region/chamber) for grouping
        msub = sub.drop_duplicates("canonical_market_uid").set_index("canonical_market_uid")
        reg = msub["region"].reindex(mkts).to_numpy()
        cham = msub["chamber"].reindex(mkts).to_numpy()
        meta_by_cyc[cyc] = (wide, sub)

        di_list = range(win + 2, len(dates), max(step, 1))
        for di in di_list:
            level_today = M[di, :]
            wchg = dM[di - win:di, :]          # causal: strictly before today
            if mode == "momentum":
                res = _momentum_signal(wchg, n_factors, lookback_L)
            else:
                res = _pca_residual_z(wchg, level_today, n_factors)
            if res is None:
                continue
            if res.get("exp_var", 1.0) < min_exp_var:
                continue
            idx = res["markets_idx"]
            if len(idx) < min_cross_N:
                continue
            z = res["z"]
            resid = res["resid"]
            sub_mk = mkts[idx]
            sub_reg = reg[idx]
            sub_cham = cham[idx]

            # hierarchical: demean residual within group (region/chamber)
            sig = resid.copy()
            if group in ("region", "chamber"):
                key = sub_reg if group == "region" else sub_cham
                ser = pd.Series(sig, index=key)
                sig = (ser - ser.groupby(level=0).transform("mean")).to_numpy()
                # re-z by trailing resid std (reuse z scale magnitude). NB:
                # res arrays are ALREADY subset to the good/idx markets, so do
                # NOT re-index by idx here (columns are in idx-order already).
                with np.errstate(invalid="ignore"):
                    rstd_sub = np.nanstd(res["resid_win"], axis=0)
                    zsig = sig / (rstd_sub + EPS)
            else:
                zsig = z

            order_date = dates[di]
            # selection of trades for this day
            day_recs = _select_day(mode, direction, zsig, sig, entry_z, frac,
                                   sub_mk, order_date, sub_reg, sub_cham,
                                   res, idx, sizing)
            recs.extend(day_recs)

    if not recs:
        return empty_trades()

    rec_df = pd.DataFrame(recs, columns=[
        "market_uid", "date", "side", "strength", "size"])
    # attach entry quote, venue, label, cluster from g (last quote that day)
    keyed = g.set_index(["canonical_market_uid", "date"])
    rec_df = rec_df.set_index(["market_uid", "date"])
    rec_df["entry_as_of"] = keyed["as_of"].reindex(rec_df.index).values
    rec_df["entry_price"] = keyed["yes_price"].reindex(rec_df.index).astype(float).values
    rec_df["venue"] = keyed["venue"].reindex(rec_df.index).values
    rec_df["race_cluster"] = keyed["race_cluster"].reindex(rec_df.index).values
    rec_df["resolved_outcome"] = keyed["yes_label"].reindex(rec_df.index).values
    rec_df["cycle"] = keyed["cycle"].reindex(rec_df.index).values
    rec_df = rec_df.reset_index().dropna(
        subset=["entry_price", "race_cluster", "resolved_outcome"])

    if rec_df.empty:
        return empty_trades()

    if dedup == "one_per_race":
        rec_df["abs_strength"] = rec_df["strength"].abs()
        rec_df = (rec_df.sort_values("abs_strength", ascending=False)
                       .groupby(["race_cluster", "side"], as_index=False).first())

    out = pd.DataFrame({
        "market_uid": rec_df["market_uid"].values,
        "race_cluster": rec_df["race_cluster"].values,
        "entry_as_of": rec_df["entry_as_of"].values,
        "entry_price": rec_df["entry_price"].astype(float).values,
        "side": rec_df["side"].values,
        "size": rec_df["size"].astype(float).clip(lower=1e-3).values,
        "venue": rec_df["venue"].values,
        "resolved_outcome": rec_df["resolved_outcome"].astype(int).values,
        "cycle": rec_df["cycle"].values,
    })
    out["trade_id"] = [_tid(name, mu, ao) for mu, ao in
                       zip(out["market_uid"], out["entry_as_of"])]
    return out


def _momentum_signal(window_changes, n_factors, lookback_L):
    """Idiosyncratic-return momentum: residualize daily logit-returns vs top-k
    PCs over the window, cumulate the idiosyncratic return over the last L days,
    return per-market cumulative idio return as the 'resid' signal + z."""
    X = window_changes
    col_count = np.sum(~np.isnan(X), axis=0)
    good = (col_count >= max(lookback_L, 3))
    if good.sum() < 4:
        return None
    Xg = X[:, good]
    cmean = np.nanmean(Xg, axis=0)
    Xi = np.where(np.isnan(Xg), cmean, Xg)
    Xc = Xi - Xi.mean(axis=0, keepdims=True)
    C = np.cov(Xc, rowvar=False)
    if not np.all(np.isfinite(C)):
        return None
    try:
        evals, evecs = np.linalg.eigh(C)
    except np.linalg.LinAlgError:
        return None
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    tot = evals[evals > 0].sum()
    k = int(min(n_factors, evecs.shape[1]))
    if k < 1 or tot <= 0:
        return None
    L = evecs[:, :k]
    F = Xc @ L
    idio = Xc - F @ L.T                       # days x markets idiosyncratic ret
    cum = np.nansum(idio[-lookback_L:, :], axis=0)
    rstd = np.nanstd(idio, axis=0)
    rstd = np.where(rstd > EPS, rstd, np.nan)
    z = cum / (rstd * np.sqrt(lookback_L))
    return {
        "markets_idx": np.where(good)[0],
        "resid": cum, "z": z, "exp_var": float(evals[:k].sum() / tot),
        "resid_win": idio,
    }


def _select_day(mode, direction, zsig, sig, entry_z, frac, sub_mk, order_date,
                sub_reg, sub_cham, res, idx, sizing):
    """Return list of trade records for one decision day."""
    recs = []
    n = len(zsig)
    finite = np.isfinite(zsig)
    if finite.sum() < 4:
        return recs

    if mode == "basket" or (mode == "hier"):
        # long bottom-frac (most-underpriced residual -> expect up -> YES),
        # short top-frac. dollar-neutral by equal counts.
        k = max(1, int(np.floor(frac * finite.sum())))
        valid_i = np.where(finite)[0]
        order = valid_i[np.argsort(sig[valid_i])]
        longs = order[:k]
        shorts = order[-k:]
        for i in longs:
            recs.append((sub_mk[i], order_date, "YES", -abs(sig[i]) - 100, 1.0))
        for i in shorts:
            recs.append((sub_mk[i], order_date, "NO", abs(sig[i]) + 100, 1.0))
        return recs

    if mode == "momentum":
        k = max(1, int(np.floor(frac * finite.sum())))
        valid_i = np.where(finite)[0]
        order = valid_i[np.argsort(zsig[valid_i])]
        # momentum: long TOP (rising idio), short BOTTOM
        tops = order[-k:]
        bots = order[:k]
        for i in tops:
            recs.append((sub_mk[i], order_date, "YES", zsig[i], 1.0))
        for i in bots:
            recs.append((sub_mk[i], order_date, "NO", -zsig[i], 1.0))
        return recs

    # reversion: fade |z|>entry_z. z>0 = overpriced vs factor -> SHORT YES (NO).
    # z<0 = underpriced -> LONG YES.
    for i in range(n):
        if not finite[i]:
            continue
        if zsig[i] >= entry_z:
            size = 1.0
            if sizing == "inv_resid_vol":
                rs = np.nanstd(res["resid_win"], axis=0)[i]
                size = float(1.0 / (rs + EPS)) if rs == rs else 1.0
            recs.append((sub_mk[i], order_date, "NO", zsig[i], size))
        elif zsig[i] <= -entry_z:
            size = 1.0
            if sizing == "inv_resid_vol":
                rs = np.nanstd(res["resid_win"], axis=0)[i]
                size = float(1.0 / (rs + EPS)) if rs == rs else 1.0
            recs.append((sub_mk[i], order_date, "YES", -zsig[i], size))
    return recs


def _fundamentals_trades(variant, split, g, fund_cols, frac, min_cross_N,
                         dedup, name):
    """Fundamentals-anchored cross-sectional residual basket using features_v2's
    fundamentals proxy. Daily cross-sectional OLS of logit(price) on the
    fundamentals columns (causal: coefficients fit on the SAME day's cross
    section is contemporaneous, which is standard for a cross-sectional residual
    basket -- residual is mispricing vs peers, not a time forecast). Long
    bottom-frac residual (underpriced vs fundamentals), short top-frac."""
    d = load()
    feats = d.features_for_split(split)
    feats = feats[~feats["is_play_money"].astype(bool)].copy()
    cols = [c for c in fund_cols if c in feats.columns]
    if not cols:
        return empty_trades()
    feats = feats.dropna(subset=cols + ["decision_price"])
    if "has_fundamentals" in feats.columns:
        feats = feats[feats["has_fundamentals"].astype(bool)]
    if feats.empty:
        return empty_trades()
    feats["logit"] = _logit(feats["decision_price"].to_numpy())
    feats["region"] = feats["state"].map(_REGION).fillna("OTH")
    recs = []
    # cross-section per (cycle, horizon_days) decision snapshot
    for (cyc, hor), sub in feats.groupby(["cycle", "horizon_days"]):
        if len(sub) < min_cross_N:
            continue
        X = sub[cols].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(sub)), X])
        y = sub["logit"].to_numpy(dtype=float)
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        resid = y - X @ beta
        k = max(1, int(np.floor(frac * len(sub))))
        order = np.argsort(resid)
        sub = sub.reset_index(drop=True)
        longs = order[:k]; shorts = order[-k:]
        for i in longs:
            recs.append((sub.iloc[i]["canonical_market_uid"], sub.iloc[i]["race_cluster"],
                         sub.iloc[i]["decision_time"], float(sub.iloc[i]["decision_price"]),
                         "YES", sub.iloc[i]["platform"], int(sub.iloc[i]["label"]),
                         cyc, -abs(resid[i]) - 100))
        for i in shorts:
            recs.append((sub.iloc[i]["canonical_market_uid"], sub.iloc[i]["race_cluster"],
                         sub.iloc[i]["decision_time"], float(sub.iloc[i]["decision_price"]),
                         "NO", sub.iloc[i]["platform"], int(sub.iloc[i]["label"]),
                         cyc, abs(resid[i]) + 100))
    if not recs:
        return empty_trades()
    rec = pd.DataFrame(recs, columns=["market_uid", "race_cluster", "entry_as_of",
        "entry_price", "side", "platform", "resolved_outcome", "cycle", "strength"])
    from .data import platform_to_venue
    rec["venue"] = rec["platform"].map(platform_to_venue)
    if dedup == "one_per_race":
        rec["abs_strength"] = rec["strength"].abs()
        rec = (rec.sort_values("abs_strength", ascending=False)
                  .groupby(["race_cluster", "side"], as_index=False).first())
    out = pd.DataFrame({
        "market_uid": rec["market_uid"].values,
        "race_cluster": rec["race_cluster"].values,
        "entry_as_of": rec["entry_as_of"].values,
        "entry_price": rec["entry_price"].astype(float).clip(EPS, 1-EPS).values,
        "side": rec["side"].values,
        "size": 1.0,
        "venue": rec["venue"].values,
        "resolved_outcome": rec["resolved_outcome"].astype(int).values,
        "cycle": rec["cycle"].values,
    })
    out["trade_id"] = [_tid(name, mu, ao) for mu, ao in
                       zip(out["market_uid"], out["entry_as_of"])]
    return out
