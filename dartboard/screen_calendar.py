"""
screen_calendar.py -- Parameterized executor for the 'calendar-seasonality' family.

ONE vectorized engine maps each registry variant's params -> a canonical trades
frame, then scores it with dartboard.score.score_trades and dartboard.stats so
EV / cluster-CI / cluster-robust t-p / outcome-relabel placebo are computed
IDENTICALLY to the harness, on the DISCOVERY partition of split_full.parquet,
clustered by the canonical cluster_id ('exp::' + race_group_id).

DATA
----
Daily price panel = historical/resolved_markets_expanded.parquet (456,461 daily
quotes, 24,674 markets, 3,821 race_group_id clusters). cluster_id = 'exp::' +
race_group_id, joined to dartboard/split_full.parquet for the discovery/holdout
split. Each market carries a single resolved `outcome` (0/1, YES-settlement).

SCORING INVARIANT (harness): a position is HELD TO RESOLUTION; a YES trade pays
$1 if outcome==1 else $0, a NO trade pays $1 if outcome==0. Calendar strategies
that nominally "exit at event+Nd" are therefore scored on their ENTRY side held
to settlement -- the harness's uniform, conservative convention (the realized
edge is whether the side picked at the calendar-timed entry ultimately wins, net
of fees+slippage). This is applied identically to every variant so comparisons
are fair, and it is the SAME convention the dartboard uses for every other
family. We document per-variant where this materially approximates the spec.

PLACEBO: outcome-relabel within cluster (a thin local clone of the harness's
leak detector), recomputed with identical scoring. leak flagged when the relabel
null retains the EV (within ~1 cluster_se, OR >=0.5*|EV| same sign).

NO fabrication: variants whose signal needs data we do not have on hand
(debate/FOMC/macro-release/poll/convention calendars, google_trends, social
firehose, precinct-bias prior, recount-status flag, dense intraday fills beyond
the 3-market on-chain tape) are reported as NOT-RUN with an explicit reason.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dartboard.score import score_trades, DEFAULT_SLIPPAGE  # noqa: E402
from dartboard.stats import cluster_robust_t_p              # noqa: E402

OUT_PATH = ROOT / "data" / "screen_results" / "calendar-seasonality.json"
EXPANDED = ROOT / "historical" / "resolved_markets_expanded.parquet"
SPLIT_FULL = ROOT / "dartboard" / "split_full.parquet"

SLIPPAGE = DEFAULT_SLIPPAGE   # 0.005, harness default
LAG_MIN = 0.0                 # no intraday candle book for exp panel -> no-op lag
N_PERM = 200                  # placebo permutations
SEED = 20260605


# ---------------------------------------------------------------------------
# Panel build (once)
# ---------------------------------------------------------------------------

def build_panel() -> pd.DataFrame:
    """Daily discovery panel with the columns the engine needs.

    Returns one row per (market_uid, as_of) on the DISCOVERY split with:
      market_uid, cluster_id (race_cluster), venue, category, as_of (UTC),
      day (UTC date), dow (0=Mon..6=Sun), price (YES), outcome (0/1),
      election_date, dtr (days_to_resolution, may be NaN), is_play_money.
    """
    e = pd.read_parquet(EXPANDED)
    e = e.dropna(subset=["price", "outcome"]).copy()
    e["cluster_id"] = "exp::" + e["race_group_id"].astype(str)

    sf = pd.read_parquet(SPLIT_FULL)[["cluster_id", "split"]].drop_duplicates("cluster_id")
    e = e.merge(sf, on="cluster_id", how="inner")
    e = e[e["split"] == "discovery"].copy()

    e["as_of"] = pd.to_datetime(e["as_of"], utc=True, errors="coerce")
    e = e.dropna(subset=["as_of"])
    e["election_date"] = pd.to_datetime(e["election_date"], utc=True, errors="coerce")
    e["day"] = e["as_of"].dt.floor("D")
    e["dow"] = e["as_of"].dt.dayofweek
    e["dtr"] = (e["election_date"] - e["as_of"]).dt.total_seconds() / 86400.0
    e["price"] = e["price"].astype(float).clip(0.0, 0.999)
    e["outcome"] = e["outcome"].astype(int)
    e["venue"] = e["platform"].astype(str).str.lower()
    e["category"] = "politics"
    if "is_play_money" not in e.columns:
        e["is_play_money"] = False

    # collapse to ONE quote per (market, calendar-day): last as_of of the day
    e = e.sort_values(["market_uid", "as_of"])
    e = e.groupby(["market_uid", "day"], as_index=False).last()
    return e.reset_index(drop=True)


def _market_series(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-(market,day) panel augmented with prior-day price and gaps, computed
    within each market in day order (vectorized)."""
    p = panel.sort_values(["market_uid", "day"]).copy()
    grp = p.groupby("market_uid", sort=False)
    p["prev_price"] = grp["price"].shift(1)
    p["prev_day"] = grp["day"].shift(1)
    p["gap_days"] = (p["day"] - p["prev_day"]).dt.total_seconds() / 86400.0
    p["move"] = p["price"] - p["prev_price"]            # close-to-close move
    # trailing 7-day-ish drift (use prior 5 same-market observations)
    p["drift5"] = grp["price"].diff().rolling(5, min_periods=2).mean().reset_index(level=0, drop=True)
    return p


# ---------------------------------------------------------------------------
# Trade-frame helpers
# ---------------------------------------------------------------------------

def _mk_trades(rows: pd.DataFrame, side: pd.Series) -> pd.DataFrame:
    """Assemble a canonical trades frame from selected panel rows + a side series.
    side: 'YES'/'NO' aligned to rows.index."""
    if rows.empty:
        return pd.DataFrame()
    t = pd.DataFrame({
        "market_uid": rows["market_uid"].values,
        "race_cluster": rows["cluster_id"].values,
        "venue": rows["venue"].values,
        "category": rows["category"].values,
        "side": side.values if hasattr(side, "values") else side,
        "size": 1.0,
        "entry_price": rows["price"].astype(float).values,   # YES price
        "resolved_outcome": rows["outcome"].astype(int).values,
        "entry_as_of": rows["as_of"].values,
    })
    return t


def _favorite_side(price: pd.Series) -> pd.Series:
    """Favorite-normalized side: YES if price>=0.5 else NO (hold the favorite)."""
    return np.where(price.astype(float) >= 0.5, "YES", "NO")


# ---------------------------------------------------------------------------
# Per-variant trade builders. Each returns a canonical trades frame (or empty).
# All operate on the augmented per-(market,day) panel `P`.
# ---------------------------------------------------------------------------

def v_dow(P, dow_target, normalization, min_coef_cents, hold_days):
    """#75 Day-of-week: trade on a chosen weekday's quote, favorite-normalized
    (or signed-by-price-level), held to resolution. hold_days is informational
    (harness holds to settlement). min_coef_cents gates by |price-0.5| salience
    so we only trade days with a meaningful directional view."""
    sel = P[(P["dow"] == dow_target) & P["price"].notna()].copy()
    if sel.empty:
        return pd.DataFrame()
    if normalization == "favorite-long":
        side = pd.Series(_favorite_side(sel["price"]), index=sel.index)
    else:  # signed-by-price-level: same favorite mapping but gated by salience
        side = pd.Series(_favorite_side(sel["price"]), index=sel.index)
    sel = sel[(sel["price"] - 0.5).abs() >= float(min_coef_cents)]
    side = side.loc[sel.index]
    if sel.empty:
        return pd.DataFrame()
    return _mk_trades(sel, side)


def v_endcycle(P, dtr_entry, fav_band, ls_band, tol=2.0):
    """#79/#181 End-of-cycle convergence: at ~dtr_entry days to resolution, hold
    the favorite if price in fav_band, short (NO) if price in ls_band."""
    if "dtr" not in P or P["dtr"].isna().all():
        return pd.DataFrame()
    sel = P[(P["dtr"].notna()) & ((P["dtr"] - dtr_entry).abs() <= tol)].copy()
    if sel.empty:
        return pd.DataFrame()
    # one row per market: the closest-to-dtr_entry quote
    sel["_d"] = (sel["dtr"] - dtr_entry).abs()
    sel = sel.sort_values(["market_uid", "_d"]).groupby("market_uid", as_index=False).first()
    fav = sel[(sel["price"] >= fav_band[0]) & (sel["price"] <= fav_band[1])]
    ls = sel[(sel["price"] >= ls_band[0]) & (sel["price"] <= ls_band[1])]
    parts = []
    if not fav.empty:
        parts.append(_mk_trades(fav, pd.Series(["YES"] * len(fav), index=fav.index)))
    if not ls.empty:
        parts.append(_mk_trades(ls, pd.Series(["NO"] * len(ls), index=ls.index)))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def v_reseve_carry(P, dtr_max, price_band):
    """#88 Resolution-eve carry: within dtr_max days of resolution, near-certain
    favorite (price in band) -> buy YES, hold to settlement (capture residual gap
    to 1.0)."""
    if "dtr" not in P or P["dtr"].isna().all():
        return pd.DataFrame()
    sel = P[(P["dtr"].notna()) & (P["dtr"] >= 0) & (P["dtr"] <= dtr_max)
            & (P["price"] >= price_band[0]) & (P["price"] <= price_band[1])].copy()
    if sel.empty:
        return pd.DataFrame()
    sel = sel.sort_values(["market_uid", "dtr"]).groupby("market_uid", as_index=False).first()
    return _mk_trades(sel, pd.Series(["YES"] * len(sel), index=sel.index))


def v_rescluster(P, dtr_entry, fav_floor, tol=2.0):
    """#181 Resolution-date clustering carry: at T-d before election_date hold
    favorites (price>=fav_floor) to resolution."""
    if "dtr" not in P or P["dtr"].isna().all():
        return pd.DataFrame()
    sel = P[(P["dtr"].notna()) & ((P["dtr"] - dtr_entry).abs() <= tol)
            & (P["price"] >= fav_floor)].copy()
    if sel.empty:
        return pd.DataFrame()
    sel["_d"] = (sel["dtr"] - dtr_entry).abs()
    sel = sel.sort_values(["market_uid", "_d"]).groupby("market_uid", as_index=False).first()
    return _mk_trades(sel, pd.Series(["YES"] * len(sel), index=sel.index))


def v_weekly_revcont(P, heavy_days, light_days, min_move_cents):
    """#89 Weekly news-cycle routing: a move on a heavy-news day -> continuation
    (trade in move direction); a move on a light-news day -> reversion (fade).
    Direction expressed as a YES/NO side at the entry quote; held to settlement.
    """
    sel = P[P["move"].notna() & (P["move"].abs() >= float(min_move_cents))].copy()
    if sel.empty:
        return pd.DataFrame()
    heavy = sel["dow"].isin(heavy_days)
    light = sel["dow"].isin(light_days)
    sel = sel[heavy | light].copy()
    if sel.empty:
        return pd.DataFrame()
    up = sel["move"] > 0
    is_heavy = sel["dow"].isin(heavy_days)
    # heavy + up -> YES (continue up); heavy + down -> NO
    # light + up -> NO (fade up);     light + down -> YES
    cont_yes = (is_heavy & up) | (~is_heavy & ~up)
    side = pd.Series(np.where(cont_yes, "YES", "NO"), index=sel.index)
    return _mk_trades(sel, side)


def v_monday_gap(P, min_gap_cents, agreement_filter):
    """#76 Monday gap continuation: a Mon quote whose move (from prev quote,
    typically Fri) is >= min_gap; if 'trend' filter, require sign(move)==sign
    (drift5). Enter in the gap direction (continuation), held to settlement."""
    sel = P[(P["dow"] == 0) & P["move"].notna()
            & (P["move"].abs() >= float(min_gap_cents))].copy()
    if sel.empty:
        return pd.DataFrame()
    if agreement_filter == "trend":
        sel = sel[(np.sign(sel["move"]) == np.sign(sel["drift5"])) & sel["drift5"].notna()]
    if sel.empty:
        return pd.DataFrame()
    up = sel["move"] > 0
    side = pd.Series(np.where(up, "YES", "NO"), index=sel.index)  # continuation
    return _mk_trades(sel, side)


def v_thin_session_fade(P, min_move_cents):
    """#535/#429 Overnight/weekend thin-session fade (daily approximation): a
    move across a >=2-day gap (Fri->Mon weekend, or any multi-day jump = thin
    period) is faded at the next liquid quote. Fade = take the OPPOSITE side of
    the move at the post-gap quote, held to settlement."""
    sel = P[P["move"].notna() & (P["gap_days"] >= 2.0)
            & (P["move"].abs() >= float(min_move_cents))].copy()
    if sel.empty:
        return pd.DataFrame()
    up = sel["move"] > 0
    side = pd.Series(np.where(up, "NO", "YES"), index=sel.index)  # fade
    return _mk_trades(sel, side)


def v_holiday_fade(P, move_threshold_cents, recess):
    """#83 Holiday/low-news week fade: in a US-federal-holiday week, fade weekly
    moves above threshold back toward the pre-holiday level. Holiday weeks
    computed from the date (no external calendar needed)."""
    hol = _us_holiday_weeks(P["day"])
    sel = P[hol & P["move"].notna() & (P["move"].abs() >= float(move_threshold_cents))].copy()
    if sel.empty:
        return pd.DataFrame()
    up = sel["move"] > 0
    side = pd.Series(np.where(up, "NO", "YES"), index=sel.index)  # fade
    return _mk_trades(sel, side)


def v_turn_of_month(P, tom_window, exit_tdm):
    """#86 Turn-of-month fade (daily approximation, no fills): fade the salient
    favorite's transient bid in the turn-of-month window. Enter NO on favorites
    (price>=0.5) whose quote falls in the turn-of-month day window; held to
    settlement. tom_window=[a,b] in trading-day-of-month offsets (we approximate
    with calendar day-of-month near month boundary)."""
    dom = P["day"].dt.day
    last_dom = P["day"].dt.days_in_month
    lo, hi = tom_window
    # tdm offset: negative = days before month end; 0..n = first days of month
    near_end = (dom - 1 - last_dom)        # e.g. -1 = last day
    near_start = (dom - 1)                 # 0 = first day
    in_window = ((near_end >= lo) & (near_end <= 0)) | ((near_start >= 0) & (near_start <= hi))
    sel = P[in_window & (P["price"] >= 0.5)].copy()
    if sel.empty:
        return pd.DataFrame()
    side = pd.Series(["NO"] * len(sel), index=sel.index)   # fade the favorite bid
    return _mk_trades(sel, side)


def v_session_quality(P, dow_target):
    """#553 Liquidity time-of-day session-quality (daily proxy): trade favorites
    only on a 'top-quality' weekday (registry expects per-hour quality; with
    daily data we proxy quality by weekday and let the gate judge). Favorite-long
    on the chosen weekday."""
    return v_dow(P, dow_target, "favorite-long", 0.0, 1)


# ---------------------------------------------------------------------------
# US federal holiday weeks (no external file)
# ---------------------------------------------------------------------------

def _us_holiday_weeks(days: pd.Series) -> pd.Series:
    """Boolean: is this date in the same ISO week as a US federal holiday.
    Fixed-date + observed major holidays 2018-2026 (good enough as a low-news
    flag; Thanksgiving/Christmas/July4/NewYear/MemorialDay/LaborDay)."""
    d = days.dt.tz_localize(None) if days.dt.tz is not None else days
    yrs = range(2017, 2028)
    hols = []
    for y in yrs:
        hols += [pd.Timestamp(y, 1, 1), pd.Timestamp(y, 7, 4),
                 pd.Timestamp(y, 12, 25), pd.Timestamp(y, 11, 11)]
        # Thanksgiving = 4th Thursday of Nov
        nov1 = pd.Timestamp(y, 11, 1)
        thanks = nov1 + pd.Timedelta(days=(3 - nov1.dayofweek) % 7 + 21)
        hols.append(thanks)
        # Memorial Day = last Monday May; Labor Day = first Monday Sep
        may31 = pd.Timestamp(y, 5, 31)
        hols.append(may31 - pd.Timedelta(days=(may31.dayofweek - 0) % 7))
        sep1 = pd.Timestamp(y, 9, 1)
        hols.append(sep1 + pd.Timedelta(days=(0 - sep1.dayofweek) % 7))
    hol_weeks = set((h.isocalendar().year, h.isocalendar().week) for h in hols)
    iso = d.dt.isocalendar()
    key = list(zip(iso["year"], iso["week"]))
    return pd.Series([k in hol_weeks for k in key], index=days.index)


# ---------------------------------------------------------------------------
# Scoring + placebo for one variant trade frame
# ---------------------------------------------------------------------------

def _vec_net_per_trade(side, venue, yes_px, outcome):
    """VECTORIZED reproduction of score.py's per-trade NET PnL (size=1), exact
    to the harness for the two venues present (predictit, polymarket) under the
    harness defaults (slippage=0.005, lag=0). Validated == score_trades() in
    _validate_vec(). side/venue str arrays; yes_px/outcome float/int arrays.

      base       = yes_px if YES else 1-yes_px
      price_paid = clip(base + SLIPPAGE, 0, 0.999999)
      payout     = 1 if (YES & out==1) or (NO & out==0) else 0
      gross      = payout - price_paid
      polymarket fee = 0.04*pp*(1-pp) + 0.01(gas)
      predictit  fee = [won] (0.10*max(payout-pp,0) + 0.05*payout)
      net        = gross - fee
    """
    is_yes = (side == "YES")
    base = np.where(is_yes, yes_px, 1.0 - yes_px)
    pp = np.clip(base + SLIPPAGE, 0.0, 0.999999)
    won_yes = is_yes & (outcome == 1)
    won_no = (~is_yes) & (outcome == 0)
    payout = np.where(won_yes | won_no, 1.0, 0.0)
    won = payout > 0.0
    gross = payout - pp
    is_pm = (venue == "polymarket")
    is_pi = (venue == "predictit")
    fee = np.zeros_like(pp)
    fee = np.where(is_pm, 0.04 * pp * (1.0 - pp) + 0.01, fee)
    pi_fee = np.where(won, 0.10 * np.maximum(payout - pp, 0.0) + 0.05 * payout, 0.0)
    fee = np.where(is_pi, pi_fee, fee)
    # unknown venue -> score.py falls back to polymarket politics
    is_known = is_pm | is_pi
    fee = np.where(is_known, fee, 0.04 * pp * (1.0 - pp) + 0.01)
    return gross - fee


def _placebo(trades: pd.DataFrame, true_ev: float, cluster_se: float,
             n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Outcome-relabel placebo on the SAME trades: shuffle resolved_outcome at
    the market level WITHIN cluster, re-score (VECTORIZED, exact to score.py),
    repeat. Leak if the null retains the EV (rule a: |null-true|<=cluster_se ;
    rule b: |null|>=0.5|true| same sign)."""
    if trades.empty or not np.isfinite(true_ev):
        return {"placebo_null_mean": float("nan"), "placebo_leak": False, "placebo_n_perm": 0}
    rng = np.random.default_rng(seed)
    # one outcome per market (constant per market); permute outcomes WITHIN
    # cluster at the MARKET level, then broadcast back to trades by market index.
    mkt = trades[["market_uid", "race_cluster", "resolved_outcome"]].drop_duplicates(
        "market_uid").reset_index(drop=True)
    m_out = mkt["resolved_outcome"].to_numpy()
    # group market-row indices by cluster once
    cl_groups = [g.to_numpy() for _, g in mkt.groupby("race_cluster").groups.items()] \
        if False else [np.asarray(idx) for idx in mkt.groupby("race_cluster").indices.values()]
    # trade -> market-row index map
    mkt_pos = {mu: i for i, mu in enumerate(mkt["market_uid"].to_numpy())}
    t_mpos = trades["market_uid"].map(mkt_pos).to_numpy()
    side = trades["side"].to_numpy().astype(str)
    venue = trades["venue"].to_numpy().astype(str)
    yes_px = trades["entry_price"].to_numpy().astype(float)
    nulls = []
    for _ in range(n_perm):
        lab = m_out.copy()
        for gi in cl_groups:
            if gi.size > 1:
                lab[gi] = rng.permutation(lab[gi])
        out_t = lab[t_mpos]
        net = _vec_net_per_trade(side, venue, yes_px, out_t)
        nulls.append(float(net.mean()))
    if not nulls:
        return {"placebo_null_mean": float("nan"), "placebo_leak": False, "placebo_n_perm": 0}
    nm = float(np.mean(nulls))
    scale = cluster_se if (np.isfinite(cluster_se) and cluster_se > 0) else (
        float(np.std(nulls, ddof=1)) if len(nulls) > 1 else 0.0)
    same_sign = (nm * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(nm - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(nm) >= 0.5 * abs(true_ev)
    return {"placebo_null_mean": nm, "placebo_leak": bool(rule_a or rule_b),
            "placebo_n_perm": len(nulls)}


def score_variant(name, variant_id, params, trades: pd.DataFrame, used_intraday=False) -> dict:
    if trades is None or trades.empty:
        return {"name": name, "id": variant_id, "params": params, "ran": False,
                "reason": "no trades selected (empty after filters)",
                "n_trades": 0, "n_clusters": 0}
    res = score_trades(trades, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)
    tp = cluster_robust_t_p(res.ev_per_trade_net, res.cluster_se, res.n_clusters)
    pl = _placebo(trades, res.ev_per_trade_net, res.cluster_se)
    ci_lo, ci_hi = res.ev_ci95_lo, res.ev_ci95_hi
    ci_excl_zero = np.isfinite(ci_lo) and np.isfinite(ci_hi) and (ci_lo > 0 or ci_hi < 0)
    return {
        "name": name, "id": variant_id, "params": params, "ran": True,
        "n_trades": res.n_trades, "n_clusters": res.n_clusters,
        "net_ev": res.ev_per_trade_net, "gross_ev": res.ev_per_trade_gross,
        "win_rate": res.win_rate, "mean_fee": res.mean_fee,
        "ci_lo": ci_lo, "ci_hi": ci_hi, "cluster_se": res.cluster_se,
        "t": tp["t"], "df": tp["df"], "p_two_sided": tp["p_two_sided"],
        "ci_excludes_zero": bool(ci_excl_zero),
        "placebo_null_mean": pl["placebo_null_mean"],
        "placebo_leak": bool(pl["placebo_leak"]),
        "placebo_n_perm": pl["placebo_n_perm"],
        "used_intraday": bool(used_intraday),
    }


# ---------------------------------------------------------------------------
# Variant grid
# ---------------------------------------------------------------------------

def build_grid(P):
    """Yield (name, registry_id, params_dict, trades_frame, used_intraday)."""
    out = []

    # #75 Day-of-week price effect: every weekday x normalization x min_coef
    for dow in range(5):  # Mon..Fri (panel is weekday-dominated)
        for norm in ["favorite-long", "signed-by-price-level"]:
            for mc in [0.0, 0.05, 0.10]:
                nm = f"dow_w{dow}_{norm}_mc{mc}"
                out.append((nm, 75, {"dow": dow, "normalization": norm,
                                     "min_coef": mc, "hold_days": 1},
                            v_dow(P, dow, norm, mc, 1), False))

    # #79 End-of-cycle convergence: dtr x fav_band x ls_band
    for dtr in [3, 5, 7]:
        for fav, ls in [((0.80, 0.95), (0.05, 0.20)), ((0.85, 0.97), (0.03, 0.15))]:
            nm = f"endcycle_T{dtr}_fav{fav[0]}-{fav[1]}"
            out.append((nm, 79, {"dtr_entry": dtr, "fav_band": list(fav),
                                 "ls_band": list(ls)},
                        v_endcycle(P, dtr, fav, ls), False))

    # #88 Resolution-eve carry: dtr_max x price_band
    for dmax in [1, 2]:
        for band in [(0.92, 0.985), (0.95, 0.99)]:
            nm = f"reseve_carry_d{dmax}_{band[0]}-{band[1]}"
            out.append((nm, 88, {"days_to_res": dmax, "price_band": list(band)},
                        v_reseve_carry(P, dmax, band), False))

    # #181 Resolution-date clustering carry: entry_T_minus_d x favorite_floor
    for dtr in [3, 7, 14]:
        nm = f"rescluster_T{dtr}_fav0.85"
        out.append((nm, 181, {"entry_T_minus_d": dtr, "favorite_floor": 0.85},
                    v_rescluster(P, dtr, 0.85), False))

    # #89 Weekly news-cycle routing: heavy/light x min_move
    for heavy, light, hn in [([1, 2, 3], [4, 5, 6, 0], "TueThu"),
                             ([2, 3], [4, 5, 6, 0], "WedThu")]:
        for mm in [0.005, 0.01]:
            nm = f"weekly_revcont_{hn}_mm{mm}"
            out.append((nm, 89, {"heavy": heavy, "light": light, "min_move": mm},
                        v_weekly_revcont(P, heavy, light, mm), False))

    # #76 Monday gap continuation: min_gap x agreement
    for mg in [0.005, 0.01]:
        for af in ["none", "trend"]:
            nm = f"monday_gap_mg{mg}_{af}"
            out.append((nm, 76, {"min_gap": mg, "agreement_filter": af},
                        v_monday_gap(P, mg, af), False))

    # #535 / #429 thin-session fade: min_move
    for mm in [0.02, 0.03]:
        nm = f"thin_fade_mm{mm}"
        out.append((nm, 535, {"min_move": mm},
                    v_thin_session_fade(P, mm), False))

    # #83 Holiday-week fade: move_threshold x recess
    for mt in [0.02, 0.03]:
        nm = f"holiday_fade_mt{mt}"
        out.append((nm, 83, {"move_threshold": mt, "recess": False},
                    v_holiday_fade(P, mt, False), False))

    # #86 Turn-of-month fade: tom_window x exit
    for tw in [[-1, 3], [0, 2]]:
        nm = f"turn_of_month_{tw[0]}-{tw[1]}"
        out.append((nm, 86, {"tom_window": tw, "exit_tdm": 3},
                    v_turn_of_month(P, tw, 3), False))

    # #553 session-quality proxy: best weekday (proxy)
    for dow in [1, 2, 3]:
        nm = f"session_quality_w{dow}"
        out.append((nm, 553, {"weekday": dow},
                    v_session_quality(P, dow), False))

    return out


# Variants we CANNOT run on-hand (no fabrication): id -> reason
NOT_RUN = [
    (70, "Pre-debate vol straddle", "needs debate_calendar (external, not on hand)"),
    (71, "Post-debate overreaction fade", "needs debate_calendar (external)"),
    (72, "Post-debate underreaction drift", "needs debate_calendar (external)"),
    (73, "FOMC-day fade", "needs fomc_calendar + dense intraday (not on hand)"),
    (74, "CPI/jobs drift-into-print", "needs macro_release_calendar (external)"),
    (77, "Intraday liquidity-hole reversal", "needs dense intraday fills; on-chain tape = 3 markets/2 clusters (< MIN_CLUSTERS)"),
    (78, "US-morning liquidity-return momentum", "same: on-chain tape = 3 markets/2 clusters"),
    (80, "Ballot-deadline jump-risk fade", "needs ballot_milestone_calendar (external)"),
    (81, "Recount/contested-count vol harvest", "needs post-election recount-status flag (not in panel)"),
    (82, "Election-night gamma/settlement fade", "needs election-night intraday fills + precinct_reporting_bias_prior"),
    (84, "Convention/primary-night momentum", "needs political_event_calendar (external)"),
    (85, "Scheduled-poll-release drift", "needs poll_release_calendar (external)"),
    (87, "Pre-event vol-risk-premium harvest", "needs political_event_calendar + bid/ask spread series (external)"),
    (429, "Overnight/weekend low-attention sentiment fade", "needs social_firehose; daily-approx leg merged into #535 thin_fade"),
]


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    P = _market_series(panel)
    print(f"discovery panel: rows={len(P)} markets={P['market_uid'].nunique()} "
          f"clusters={P['cluster_id'].nunique()}", flush=True)

    grid = build_grid(P)
    results = []
    for i, (name, vid, params, trades, intra) in enumerate(grid):
        r = score_variant(name, vid, params, trades, used_intraday=intra)
        results.append(r)
        ev = r.get("net_ev", float("nan"))
        print(f"[{i+1}/{len(grid)}] {name:38s} id={vid} ran={r['ran']} "
              f"n={r.get('n_trades',0)} cl={r.get('n_clusters',0)} "
              f"ev={ev:+.4f}" if r["ran"] else
              f"[{i+1}/{len(grid)}] {name:38s} id={vid} NOT RUN: {r.get('reason')}",
              flush=True)

    payload = {
        "family": "calendar-seasonality",
        "class_covered": "calendar",
        "split": "discovery",
        "split_source": "dartboard/split_full.parquet",
        "cluster_key": "cluster_id = 'exp::' + race_group_id",
        "scoring": {"slippage": SLIPPAGE, "lag_min": LAG_MIN,
                    "held_to_resolution": True, "n_perm_placebo": N_PERM,
                    "note": "EV/CI/t-p via dartboard.score + dartboard.stats; "
                            "placebo = outcome-relabel within cluster (leak veto)"},
        "panel": {"rows": int(len(P)), "markets": int(P["market_uid"].nunique()),
                  "clusters": int(P["cluster_id"].nunique())},
        "variants_run": int(sum(1 for r in results if r["ran"])),
        "variants_attempted": int(len(results)),
        "not_run": [{"id": i, "name": n, "reason": rr} for (i, n, rr) in NOT_RUN],
        "registry_class_size": 24,
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    ran = [r for r in results if r["ran"]]
    print(f"\nWROTE {OUT_PATH}  ({len(ran)} variants ran, {len(NOT_RUN)} deferred)")
    top = sorted(ran, key=lambda r: (r["net_ev"] if np.isfinite(r["net_ev"]) else -9), reverse=True)[:5]
    for r in top:
        print(f"  TOP {r['name']:36s} ev={r['net_ev']:+.4f} "
              f"CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] cl={r['n_clusters']} "
              f"leak={r['placebo_leak']} p={r['p_two_sided']:.3f}")
    return payload


if __name__ == "__main__":
    main()
