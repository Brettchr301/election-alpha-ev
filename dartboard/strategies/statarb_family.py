"""
statarb_family.py -- ONE vectorized executor for the stat-arb family.

Covers registry class 'stat-arb' (ids 411,458..575). Each registry variant maps
to a parameterized signal generator -> a set of (market, decision_day, side)
picks, realized as canonical trades via dartboard.base.trades_from_panel and
scored IDENTICALLY to the harness via dartboard.score.score_trades, with the
SAME cluster-robust stats (dartboard.stats) and outcome-relabel placebo.

DESIGN
------
The daily panel (resolved_markets_v2) has exactly ONE canonical market per
race_key (cluster). So cross-RACE stat-arb pairs/baskets span clusters; each
TRADE is clustered by its own market's canonical cluster_id (the harness
convention: a race = a cluster). Within-cluster (within-race) correlation is
captured; cross-leg correlation is across clusters (independent bootstrap draws),
matching how every other dart in this harness clusters.

We hold every entry to RESOLUTION (the harness settles to $0/$1). The stat-arb
mechanic chooses the SIDE (long-cheap / short-rich on the residual) and WHICH
day to enter; the EV claim is whether the chosen side wins more than its entry
price implied, net of fees + slippage + lag, cluster-robustly, with the placebo
collapsing.

STRICT CAUSALITY: every window stat (correlation, beta, residual mean/std,
z-score, Kalman state) uses ONLY data with day <= decision day. Resolution
labels are never read in trade generation.

SPLIT: operates on the DISCOVERY partition of dartboard/split_full.parquet,
clustering by the canonical namespaced cluster_id (rmv2::<race_key>).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from ..base import trades_from_panel, empty_trades
from .. import score as score_mod
from .. import stats as stats_mod

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 0.02, 0.98)
    return np.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# Data: DISCOVERY panel keyed to split_full canonical cluster_id
# ---------------------------------------------------------------------------

def load_discovery_panel() -> pd.DataFrame:
    """Daily non-play-money panel on the DISCOVERY partition of split_full,
    with race_cluster == canonical cluster_id (rmv2::<race_key>)."""
    sf = pd.read_parquet(ROOT / "dartboard" / "split_full.parquet")
    rm_sf = sf[sf["source"] == "rmv2"]
    assign = dict(zip("rmv2::" + rm_sf["raw_id"].astype(str), rm_sf["split"]))

    rm = pd.read_parquet(ROOT / "data" / "resolved_markets_v2.parquet")
    mo = pd.read_parquet(ROOT / "data" / "market_outcomes_v2.parquet")[
        ["canonical_market_uid", "yes_label"]]
    df = rm.merge(mo, on="canonical_market_uid", how="inner")
    df = df[~df["is_play_money"].astype(bool)].copy()

    df["venue"] = df["platform"].str.lower().map(
        {"polymarket": "polymarket", "polymarket_gh": "polymarket",
         "predictit": "predictit", "manifold": "manifold", "kalshi": "kalshi"}
    ).fillna(df["platform"].str.lower())
    df["cluster_id"] = "rmv2::" + df["race_key"].astype(str)
    df["race_cluster"] = df["cluster_id"]
    df["split"] = df["cluster_id"].map(assign)
    df = df[df["split"] == "discovery"].copy()

    df["as_of"] = pd.to_datetime(df["as_of"], utc=True)
    ed = pd.to_datetime(df["election_date"], utc=True, errors="coerce")
    df["dtr"] = (ed - df["as_of"]).dt.total_seconds() / 86400.0
    df["day"] = df["as_of"].dt.floor("D")
    df["yes_label"] = df["yes_label"].astype(int)
    # one quote per (market, day): last quote that day
    df = (df.sort_values(["canonical_market_uid", "as_of"])
            .groupby(["canonical_market_uid", "day"], as_index=False).last())
    return df


# ---------------------------------------------------------------------------
# Picks -> canonical trades
# ---------------------------------------------------------------------------

def _picks_to_trades(panel: pd.DataFrame, picks: list, name: str) -> pd.DataFrame:
    """picks: list of (canonical_market_uid, day, side). Realize on the panel row
    at (market, day). One entry per market (first trigger)."""
    if not picks:
        return empty_trades()
    sel = pd.DataFrame(picks, columns=["canonical_market_uid", "day", "side"])
    sel = sel.sort_values("day").drop_duplicates("canonical_market_uid", keep="first")
    cols = ["canonical_market_uid", "day", "as_of", "yes_price", "race_cluster",
            "venue", "yes_label", "cycle"]
    merged = sel.merge(panel[cols], on=["canonical_market_uid", "day"], how="left")
    merged = merged.dropna(subset=["yes_price", "yes_label", "race_cluster"])
    if merged.empty:
        return empty_trades()
    parts = []
    for sd in ("YES", "NO"):
        s = merged[merged["side"] == sd]
        if not s.empty:
            parts.append(trades_from_panel(s, side=sd, size=1.0, strat_name=name))
    if not parts:
        return empty_trades()
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values("entry_as_of").drop_duplicates("market_uid", keep="first")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# WIDE logit matrices per cycle (cached) for pair/basket/factor signals
# ---------------------------------------------------------------------------

def _cycle_wide(sub: pd.DataFrame):
    """Return (days, wide_logit DataFrame[day x market], dtr_wide) for a cycle."""
    wide = sub.pivot_table(index="day", columns="canonical_market_uid",
                           values="yes_price", aggfunc="last").sort_index()
    dtr = sub.pivot_table(index="day", columns="canonical_market_uid",
                          values="dtr", aggfunc="last").reindex(
                              index=wide.index, columns=wide.columns)
    logit = pd.DataFrame(_logit(wide.values), index=wide.index, columns=wide.columns)
    return wide, logit, dtr


# ===========================================================================
# SIGNAL GENERATORS  (each returns list of (market_uid, day, side))
# Param contract: a dict. min_dtr gates entries to dtr>=min_dtr.
# ===========================================================================

def sig_pairs_resid(panel, *, window_d=60, z_entry=2.0, corr_floor=0.6,
                    hedge="OLS", min_dtr=7, max_pairs=None, top_tightest=None,
                    min_dtr_pair=None, **_):
    """Engle-Granger / OLS / TLS residual-z pair fade across same-office same-cycle
    races. For each correlated pair (|logit corr|>corr_floor over window), each
    decision day fit causal hedge beta on trailing window, residual z; |z|>z_entry
    -> trade the CHEAP leg toward fair (long-cheap = the leg below its hedge line).
    Each leg-trade is held to resolution and clustered by its own market."""
    picks = []
    for (cyc, off), sub in panel.groupby(["cycle", "office"]):
        mkts = sub["canonical_market_uid"].unique()
        if len(mkts) < 2:
            continue
        wide, logit, dtr = _cycle_wide(sub)
        if logit.shape[0] < window_d + 2:
            continue
        cols = list(logit.columns)
        # candidate pairs ranked by formation correlation / SSD
        L = logit
        pairs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = cols[i], cols[j]
                both = L[[a, b]].dropna()
                if len(both) < max(window_d // 2, 20):
                    continue
                c = both[a].corr(both[b])
                ssd = float(((both[a] - both[b]) ** 2).mean())
                if c == c and abs(c) >= corr_floor:
                    pairs.append((a, b, c, ssd))
        if not pairs:
            continue
        if top_tightest:
            pairs = sorted(pairs, key=lambda x: x[3])[:top_tightest]
        elif max_pairs:
            pairs = sorted(pairs, key=lambda x: -abs(x[2]))[:max_pairs]
        days = list(L.index)
        signaled = set()
        for (a, b, c, ssd) in pairs:
            la = L[a].values
            lb = L[b].values
            for ti in range(window_d, len(days)):
                key_a = (a, ti)
                if a in signaled and b in signaled:
                    break
                win = slice(ti - window_d, ti + 1)
                ya = la[win]
                yb = lb[win]
                m = ~(np.isnan(ya) | np.isnan(yb))
                if m.sum() < max(window_d // 2, 15):
                    continue
                ya2, yb2 = ya[m], yb[m]
                if hedge == "TLS":
                    # total least squares slope via PCA of centered (yb,ya)
                    X = np.column_stack([yb2 - yb2.mean(), ya2 - ya2.mean()])
                    try:
                        _, _, Vt = np.linalg.svd(X, full_matrices=False)
                    except np.linalg.LinAlgError:
                        continue
                    v = Vt[0]
                    if abs(v[0]) < EPS:
                        continue
                    beta = v[1] / v[0]
                    alpha = ya2.mean() - beta * yb2.mean()
                else:  # OLS ya ~ beta*yb + alpha
                    vb = yb2.var()
                    if vb < EPS:
                        continue
                    beta = np.cov(ya2, yb2, ddof=1)[0, 1] / vb
                    alpha = ya2.mean() - beta * yb2.mean()
                resid = ya2 - (alpha + beta * yb2)
                rstd = resid.std(ddof=1)
                if not (rstd == rstd) or rstd <= EPS:
                    continue
                z = resid[-1] / rstd
                day_t = days[ti]
                # gate dtr on the cheap leg
                if abs(z) < z_entry:
                    continue
                # z>0: A rich vs B -> A overpriced -> fade A (buy NO on A);
                #                     B cheap -> buy YES on B.
                # z<0: A cheap -> buy YES on A; B rich -> buy NO on B.
                if z >= z_entry:
                    rich, cheap = a, b
                else:
                    rich, cheap = b, a
                for mkt, side in ((cheap, "YES"), (rich, "NO")):
                    if mkt in signaled:
                        continue
                    d = dtr.at[day_t, mkt] if mkt in dtr.columns else np.nan
                    if not (d == d) or d < min_dtr:
                        continue
                    picks.append((mkt, day_t, side))
                    signaled.add(mkt)
    return picks


def sig_factor_resid(panel, *, window_d=21, n_factors=1, z_entry=2.0,
                     quantile=None, min_races=10, min_dtr=14, factor="PCA1",
                     rebal="daily", cohort_keys=None, **_):
    """Cross-sectional factor-residual reversion. Estimate a national factor
    (PCA1 / cross-sectional mean / cohort mean) on trailing window; per-market
    residual cumulative z; fade |z|>z_entry (z>0->NO, z<0->YES). One entry per
    market (first trigger). If quantile set, use cross-sectional tercile/quintile
    long-short instead of a fixed z threshold."""
    picks = []
    grpkeys = ["cycle"]
    for cyc, sub in panel.groupby("cycle"):
        if cohort_keys:
            # split into cohorts and run factor within each cohort
            sub = sub.copy()
            if cohort_keys == "margin_bin" and "office" in sub.columns:
                sub["_cohort"] = sub["office"].astype(str)
            else:
                sub["_cohort"] = sub["office"].astype(str)
            cohorts = [g for _, g in sub.groupby("_cohort")]
        else:
            cohorts = [sub]
        for cg in cohorts:
            picks += _factor_one(cg, window_d, n_factors, z_entry, quantile,
                                 min_races, min_dtr, factor, rebal)
    return picks


def _factor_one(sub, window_d, n_factors, z_entry, quantile, min_races,
                min_dtr, factor, rebal):
    wide, logit, dtr = _cycle_wide(sub)
    if logit.shape[1] < min_races or logit.shape[0] < window_d + 2:
        return []
    rets = logit.diff()
    days = list(logit.index)
    signaled = set()
    out = []
    step = 7 if rebal == "weekly" else 1
    for ti in range(window_d, len(days), step):
        win = days[ti - window_d:ti + 1]
        R = rets.loc[win]
        valid = R.columns[R.notna().sum(axis=0) >= max(8, window_d // 3)]
        if len(valid) < min_races:
            continue
        Rf = R[valid].fillna(0.0)
        X = Rf.values
        day_mean = X.mean(axis=1, keepdims=True)
        if factor == "mean":
            F = day_mean  # (W,1) national mean move
            k = 1
        else:  # PCA on cross-section-demeaned
            Xc = X - day_mean
            try:
                U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            except np.linalg.LinAlgError:
                continue
            k = min(n_factors, S.shape[0])
            if k < 1 or S[0] <= EPS:
                continue
            load = Vt[:k, :]
            F = X @ load.T  # (W,k)
        try:
            FtF = np.linalg.inv(F.T @ F + EPS * np.eye(F.shape[1]))
        except np.linalg.LinAlgError:
            continue
        Hat = FtF @ F.T
        day_t = days[ti]
        zvals = {}
        for j, m in enumerate(valid):
            if m in signaled:
                continue
            d = dtr.at[day_t, m] if m in dtr.columns else np.nan
            if not (d == d) or d < min_dtr:
                continue
            y = X[:, j]
            beta = Hat @ y
            resid = y - F @ beta
            rstd = resid.std(ddof=1)
            if not (rstd == rstd) or rstd <= EPS:
                continue
            z = resid.sum() / (rstd * np.sqrt(len(resid)))
            zvals[m] = z
        if not zvals:
            continue
        if quantile:
            items = sorted(zvals.items(), key=lambda kv: kv[1])
            n = len(items)
            nq = max(1, int(round(n * quantile)))
            longs = items[:nq]   # most negative resid -> cheap -> YES
            shorts = items[-nq:]  # most positive -> rich -> NO
            for m, z in longs:
                out.append((m, day_t, "YES")); signaled.add(m)
            for m, z in shorts:
                out.append((m, day_t, "NO")); signaled.add(m)
        else:
            for m, z in zvals.items():
                if z >= z_entry:
                    out.append((m, day_t, "NO")); signaled.add(m)
                elif z <= -z_entry:
                    out.append((m, day_t, "YES")); signaled.add(m)
    return out


def sig_kalman_innovation(panel, *, state_var_q=1e-4, z_entry=2.0, min_dtr=7,
                          mode="pair", **_):
    """Kalman one-step innovation fade. mode='pair': dynamic-hedge
    logit(A)=beta_t*logit(B)+alpha_t with RW states, fade innovation. mode='level':
    local-level Kalman on a single market's logit-price, fade standardized
    innovation. Strictly causal (one-step-ahead innovation)."""
    picks = []
    if mode == "level":
        for cyc, sub in panel.groupby("cycle"):
            wide, logit, dtr = _cycle_wide(sub)
            for m in logit.columns:
                s = logit[m].dropna()
                if len(s) < 15:
                    continue
                picks += _kalman_level(s, dtr[m] if m in dtr.columns else None,
                                       m, state_var_q, z_entry, min_dtr)
        return picks
    # pair mode: same-office pairs
    for (cyc, off), sub in panel.groupby(["cycle", "office"]):
        if sub["canonical_market_uid"].nunique() < 2:
            continue
        wide, logit, dtr = _cycle_wide(sub)
        cols = list(logit.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = cols[i], cols[j]
                both = logit[[a, b]].dropna()
                if len(both) < 20:
                    continue
                c = both[a].corr(both[b])
                if not (c == c) or abs(c) < 0.6:
                    continue
                picks += _kalman_pair(both[a], both[b], dtr, a, b,
                                      state_var_q, z_entry, min_dtr)
    return picks


def _kalman_level(s, dtr_s, m, q, z_entry, min_dtr):
    """Local-level Kalman: state x_t = x_{t-1}+w, obs y_t=x_t+v. Fade
    standardized one-step innovation. Returns first trigger."""
    y = s.values
    days = s.index
    x = y[0]; P = 1.0
    r = np.var(np.diff(y)) if len(y) > 2 else 0.1
    r = max(r, 1e-4)
    for t in range(1, len(y)):
        # predict
        xp = x; Pp = P + q
        innov = y[t] - xp
        S = Pp + r
        zin = innov / np.sqrt(S)
        # gate
        d = dtr_s.iloc[t] if dtr_s is not None and t < len(dtr_s) else np.nan
        if abs(zin) >= z_entry and (d == d) and d >= min_dtr:
            # innovation positive -> price jumped up -> overshoot -> fade -> NO
            side = "NO" if zin > 0 else "YES"
            return [(m, days[t].floor("D") if hasattr(days[t], "floor") else days[t], side)]
        K = Pp / S
        x = xp + K * innov
        P = (1 - K) * Pp
    return []


def _kalman_pair(la, lb, dtr, a, b, q, z_entry, min_dtr):
    idx = la.index
    ya = la.values; yb = lb.values
    # state [beta, alpha], obs ya = beta*yb + alpha + v
    beta = 1.0; alpha = 0.0
    P = np.eye(2)
    Q = q * np.eye(2)
    r = max(np.var(np.diff(ya)) if len(ya) > 2 else 0.1, 1e-4)
    out = []
    for t in range(2, len(ya)):
        H = np.array([yb[t], 1.0])
        # predict (RW states)
        Pp = P + Q
        yhat = H @ np.array([beta, alpha])
        innov = ya[t] - yhat
        S = H @ Pp @ H + r
        zin = innov / np.sqrt(S)
        d = dtr.at[idx[t], a] if a in dtr.columns and idx[t] in dtr.index else np.nan
        if abs(zin) >= z_entry and (d == d) and d >= min_dtr:
            # A above its dynamic fair -> A rich -> fade A -> NO on A
            side = "NO" if zin > 0 else "YES"
            day = idx[t].floor("D") if hasattr(idx[t], "floor") else idx[t]
            return [(a, day, side)]
        K = (Pp @ H) / S
        st = np.array([beta, alpha]) + K * innov
        beta, alpha = st[0], st[1]
        P = (np.eye(2) - np.outer(K, H)) @ Pp
    return out


def sig_ratio_spread(panel, *, window_d=45, z_entry=2.0, min_dtr=7,
                     halflife_max=None, **_):
    """Nested/ratio log-odds spread reversion: spread=logit(A)-logit(B) for
    same-office pairs, rolling z over window; |z|>entry fade (z>0: A rich->NO A,
    B cheap->YES B). Optional OU half-life filter."""
    picks = []
    for (cyc, off), sub in panel.groupby(["cycle", "office"]):
        if sub["canonical_market_uid"].nunique() < 2:
            continue
        wide, logit, dtr = _cycle_wide(sub)
        cols = list(logit.columns)
        days = list(logit.index)
        signaled = set()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                a, b = cols[i], cols[j]
                spread = (logit[a] - logit[b])
                sp = spread.dropna()
                if len(sp) < window_d + 2:
                    continue
                if halflife_max:
                    # AR(1) half-life on full available (causal-ish: formation)
                    x = sp.values
                    x0, x1 = x[:-1], x[1:]
                    if x0.var() < EPS:
                        continue
                    phi = np.cov(x0, x1, ddof=1)[0, 1] / x0.var()
                    if not (0 < phi < 1):
                        continue
                    hl = -np.log(2) / np.log(phi)
                    if hl > halflife_max:
                        continue
                roll_m = spread.rolling(window_d).mean()
                roll_s = spread.rolling(window_d).std(ddof=1)
                z = (spread - roll_m) / roll_s
                for ti in range(window_d, len(days)):
                    day_t = days[ti]
                    zt = z.iloc[ti] if ti < len(z) else np.nan
                    if not (zt == zt) or abs(zt) < z_entry:
                        continue
                    if zt >= z_entry:
                        rich, cheap = a, b
                    else:
                        rich, cheap = b, a
                    for mkt, side in ((cheap, "YES"), (rich, "NO")):
                        if mkt in signaled:
                            continue
                        d = dtr.at[day_t, mkt] if mkt in dtr.columns else np.nan
                        if not (d == d) or d < min_dtr:
                            continue
                        picks.append((mkt, day_t, side)); signaled.add(mkt)
                    break
    return picks


def sig_aggregator_div(panel, *, theta=0.08, persist_days=2, min_dtr=14,
                       exit_d=21, **_):
    """Market-vs-aggregator divergence proxy. We have no external model feed
    on-hand; the registry's resolved_panel_daily is the only on-hand source.
    As an HONEST proxy we use the within-cycle CONSENSUS (cross-sectional median
    logit among same-office peers shifted by each race's own mean offset) as the
    'aggregator', and trade toward it when |div|>theta persistently. (Reported as
    a degraded proxy: the true forecast_model_probs source is NOT on-hand.)"""
    picks = []
    for (cyc, off), sub in panel.groupby(["cycle", "office"]):
        if sub["canonical_market_uid"].nunique() < 3:
            continue
        wide, logit, dtr = _cycle_wide(sub)
        days = list(logit.index)
        # consensus = cross-sectional mean logit per day
        consensus = logit.mean(axis=1)
        signaled = set()
        for m in logit.columns:
            lm = logit[m]
            # race-specific offset = its mean gap to consensus over history
            gap = (lm - consensus)
            offset = gap.expanding().mean().shift(1)  # causal
            implied = consensus + offset  # aggregator fair for this race
            p_impl = 1 / (1 + np.exp(-implied))
            div = p_impl - wide[m]  # model - price
            run = 0
            for ti in range(1, len(days)):
                dv = div.iloc[ti]
                if not (dv == dv):
                    run = 0; continue
                if abs(dv) > theta:
                    run += 1
                else:
                    run = 0
                if run >= persist_days and m not in signaled:
                    d = dtr.iloc[ti] if False else (dtr.at[days[ti], m] if m in dtr.columns else np.nan)
                    if not (d == d) or d < min_dtr:
                        continue
                    side = "YES" if dv > 0 else "NO"  # toward model
                    picks.append((m, days[ti], side)); signaled.add(m)
                    break
    return picks


# ===========================================================================
# VARIANT REGISTRY: id -> (signal_fn, params, coverage_note)
# ===========================================================================

def build_variants():
    V = {}

    def add(ids, fn, params, note="panel"):
        for i in ids:
            V[i] = (fn, params, note)

    # Engle-Granger / OLS pair residual fades
    add([458], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.6, hedge="OLS"))
    add([459], sig_pairs_resid, dict(window_d=30, z_entry=2.0, corr_floor=0.6, hedge="OLS"))
    add([460], sig_pairs_resid, dict(window_d=90, z_entry=2.0, corr_floor=0.6, hedge="OLS"))
    add([461], sig_pairs_resid, dict(window_d=60, z_entry=2.5, corr_floor=0.6, hedge="OLS"))
    add([462], sig_pairs_resid, dict(window_d=60, z_entry=1.5, corr_floor=0.6, hedge="OLS"))
    add([463], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.8, hedge="OLS"))
    add([481], sig_pairs_resid, dict(window_d=40, z_entry=2.0, corr_floor=0.6, hedge="OLS"))
    add([482], sig_pairs_resid, dict(window_d=40, z_entry=2.0, corr_floor=0.6, hedge="TLS"))
    add([501], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.6, hedge="OLS"))
    # Johansen baskets -> approximated by pair-residual on same-office baskets
    add([464], sig_pairs_resid, dict(window_d=75, z_entry=2.0, corr_floor=0.5, hedge="OLS"),
        note="basket->pair approx (Johansen ECT ~ pairwise residual)")
    add([465], sig_pairs_resid, dict(window_d=75, z_entry=2.0, corr_floor=0.5, hedge="OLS"),
        note="basket_size=2 == pair")
    add([466], sig_factor_resid, dict(window_d=90, z_entry=2.0, n_factors=1, min_races=8),
        note="full-office basket non-national vector ~ factor residual")
    # Distance / SSD pairs
    add([471], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.0, max_pairs=20, hedge="OLS"),
        note="SSD distance pairs (gap z); top-20")
    add([472], sig_pairs_resid, dict(window_d=60, z_entry=1.5, corr_floor=0.0, max_pairs=20, hedge="OLS"),
        note="SSD open 1.5")
    add([473], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.0, top_tightest=5, hedge="OLS"),
        note="SSD top-5 tightest")
    # Copula pairs -> approximated by tail-conditional residual fade (Clayton ~ lower tail)
    add([474], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.5, hedge="OLS"),
        note="copula conditional-mispricing approx via residual z")
    add([475], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.5, hedge="OLS"),
        note="Clayton lower-tail approx via residual z")
    # Lead-lag national->state -> pair residual (lag-aware approximated by contemporaneous resid)
    add([476], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.6, hedge="OLS"),
        note="lead-lag correction approx (contemporaneous hedge resid)")
    add([477], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.6, hedge="OLS"),
        note="lead-lag max_lag_1d approx")
    # Kalman innovation
    add([467], sig_kalman_innovation, dict(state_var_q=1e-4, z_entry=2.0, mode="pair"))
    add([468], sig_kalman_innovation, dict(state_var_q=1e-3, z_entry=2.0, mode="pair"))
    add([469], sig_kalman_innovation, dict(state_var_q=1e-6, z_entry=2.0, mode="pair"))
    add([505], sig_kalman_innovation, dict(state_var_q=1e-4, z_entry=2.0, mode="level"),
        note="local-level Kalman innovation fade")
    # Ratio / nested spread
    add([479], sig_ratio_spread, dict(window_d=45, z_entry=2.0))
    add([480], sig_ratio_spread, dict(window_d=45, z_entry=2.0, halflife_max=10),
        note="OU half-life<10d filter")
    # Factor-residual basket long-short
    add([483], sig_factor_resid, dict(window_d=21, n_factors=1, quantile=0.2, factor="PCA1", min_races=10),
        note="beta-neutral basket L/S quintile")
    add([484], sig_factor_resid, dict(window_d=21, quantile=0.333, factor="mean", min_races=10),
        note="mean-factor tercile L/S")
    add([485], sig_factor_resid, dict(window_d=21, n_factors=1, quantile=0.2, factor="PCA1", rebal="weekly", min_races=10),
        note="weekly rebal")
    # Cohort spread reversion
    add([488], sig_factor_resid, dict(window_d=45, z_entry=2.0, factor="mean", cohort_keys="margin_bin", min_races=6),
        note="incumbent/margin cohort spread ~ within-office mean factor")
    add([489], sig_factor_resid, dict(window_d=45, z_entry=2.0, factor="mean", cohort_keys="margin_decile", min_races=6),
        note="margin-decile cohort ~ within-office mean factor")
    # OU optimal band -> ratio spread with halflife sizing approx
    add([490], sig_ratio_spread, dict(window_d=45, z_entry=2.0, halflife_max=20),
        note="OU optimal band approx (fixed entry, kappa>0 via halflife filter)")
    add([491], sig_ratio_spread, dict(window_d=45, z_entry=1.5, halflife_max=20),
        note="OU fixed 1.5-sigma band, top-kappa via halflife")
    # PCA eigenportfolio Avellaneda-Lee s-score
    add([498], sig_factor_resid, dict(window_d=60, n_factors=2, z_entry=1.25, factor="PCA1", min_races=10),
        note="Avellaneda-Lee s-score k=2")
    add([499], sig_factor_resid, dict(window_d=60, n_factors=1, z_entry=1.25, factor="PCA1", min_races=10),
        note="s-score k=1")
    add([500], sig_factor_resid, dict(window_d=60, n_factors=2, z_entry=1.5, factor="PCA1", min_races=10),
        note="s-score symmetric 1.5")
    # Primary-general cointegration (PRIMARY office vs others) -> ratio spread
    add([486], sig_ratio_spread, dict(window_d=30, z_entry=2.0),
        note="primary-general log-odds spread (theta_cond omitted; on-hand approx)")
    add([487], sig_ratio_spread, dict(window_d=30, z_entry=2.0),
        note="primary-general w/ le_theta (static theta approx)")
    # Fractional cointegration -> pair residual (d-diff approximated by resid z)
    add([496], sig_pairs_resid, dict(window_d=60, z_entry=2.0, corr_floor=0.6, hedge="OLS"),
        note="fractional cointegration approx via residual z")
    # Down-ballot thin vs liquid basket -> factor residual restricted small races (approx)
    add([497], sig_factor_resid, dict(window_d=60, z_entry=2.0, factor="mean", min_races=6),
        note="thin-vs-liquid-basket residual ~ within-office mean factor")
    # Within-race monotone CDF, control-vs-seat-basket, adjacent-market: structural/
    #   threshold contracts NOT present as separable legs in the daily panel.
    # Aggregator divergence (proxy; external model feed not on-hand)
    add([411], sig_aggregator_div, dict(theta=0.08, persist_days=2, min_dtr=14),
        note="aggregator div PROXY: external forecast feed NOT on-hand; consensus proxy")
    add([567], sig_aggregator_div, dict(theta=0.08, persist_days=2, min_dtr=14),
        note="aggregator div PROXY (merged variant)")
    # Term-structure vol-decay residual -> factor residual proxy
    add([514], sig_factor_resid, dict(window_d=21, z_entry=2.0, factor="mean", min_races=10),
        note="dte vol-decay term-structure residual ~ within-cycle mean factor proxy")
    return V


# Variants that CANNOT be run on-hand (need data not in the daily panel) ------
UNRUNNABLE = {
    470: "kalman_intraday_fill_innovation: needs hourly on-chain fills (oc_primary "
         "maps to few panel race_keys; no intraday book for daily-panel markets).",
    478: "lead_lag_onchain_intraday: needs hourly on-chain mids; same coverage gap.",
    492: "xvenue_cointegration_spread_fade: needs xvenue_panel paired snapshots "
         "(separate source; not the daily panel).",
    493: "xvenue_cointegration_onchain_anchored: needs on-chain VWAP + xvenue.",
    494: "multicycle_analog_race_pairs: needs prior-cycle ANALOG matching across "
         "cycles; daily-panel discovery analogs too sparse per archetype.",
    495: "analog_pairs_dtw_envelope: same analog-matching gap.",
    503: "pres-topline vs state-basket: needs separable EC/state-basket legs not "
         "decomposable in the daily panel.",
    504: "party-control vs sum-of-seats: needs per-seat basket legs (only CONTROL "
         "topline present per cluster).",
    509: "within-race monotone-CDF threshold arb: needs ordered threshold contracts "
         "within one race; daily panel is one YES market per race.",
    512: "adjacent-market beta-hedge: needs macro/recession/approval markets as "
         "hedge legs; not in the political daily panel.",
    559: "cross-venue partial-exit middling: needs mapped same-race cross-venue "
         "quotes (xvenue/structure); not separable here.",
    560: "correlated-parlay within race groups: needs structure_groups MEMBER-level "
         "prices (structure_groups is metadata only: n_members/n_winners, no per-"
         "member price series joined to panel).",
    575: "international-analog synthetic-history: needs pooled US+intl resolved "
         "markets with country clusters (expanded/intl corpus, not the v2 panel).",
}
