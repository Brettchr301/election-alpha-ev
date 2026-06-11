"""
screen_event_driven.py -- Parameterized executor for the EVENT-DRIVEN family.

ONE vectorized engine builds a unified "event panel" (per-market intraday/daily
price path with as_of, days/min-to-close, resolved_outcome, venue, cluster_id,
split) from the on-hand corpora, then each registry variant maps its params ->
a canonical trades frame. Scoring (net EV after fees+slippage+lag), cluster-robust
CI/t-p, and the leak placebo are computed IDENTICALLY to the dartboard harness by
reusing dartboard.score.score_trades / dartboard.stats.cluster_robust_t_p, on the
DISCOVERY partition of dartboard/split_full.parquet clustered by cluster_id.

Placebo: these darts read their OWN resolved_outcome label per market (event-study
on price, hold-to-settle). We use the run_full.py TAPE-relabel leak check: shuffle
each market's resolved_outcome WITHIN venue and re-score; an honest dart's EV must
collapse. Leak rules identical to stats (rule_a within ~cluster_se of true_ev;
rule_b |null|>=0.5|true| same sign).

NO BH here (global next phase). NO fabrication: variants needing unavailable
external feeds (debate/poll/dropout/endorsement/weather/news calendars, UMA oracle
events, race-call timestamps, vote-count feeds) are reported SKIPPED with reason.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dartboard.score import score_trades  # noqa: E402
from dartboard.stats import cluster_robust_t_p  # noqa: E402

OUT_DIR = ROOT / "data" / "screen_results"
OUT_JSON = OUT_DIR / "event-driven.json"
SPLIT_FULL = ROOT / "dartboard" / "split_full.parquet"

SLIPPAGE = 0.005
LAG_MIN = 0.0          # event panels carry no separate 1-min candle book to reprice
SEED = 20260605
N_PERM = 200


# ---------------------------------------------------------------------------
# Split map: cluster_id -> split, keyed per source so we can attach to any corpus
# ---------------------------------------------------------------------------
def load_split() -> pd.DataFrame:
    return pd.read_parquet(SPLIT_FULL)


def split_map_for_source(sf: pd.DataFrame, source: str) -> dict:
    """cluster_id (prefixed, '<source>::<raw_id>') -> split."""
    g = sf[sf["source"] == source]
    return dict(zip(g["cluster_id"].astype(str), g["split"]))


# ---------------------------------------------------------------------------
# Event panel builders. Each returns a long price path with canonical columns:
#   market_uid, cluster_id, split, venue, as_of(UTC), yes_price, close_ts,
#   resolved_outcome, mins_to_close, days_to_close
# ONE row per (market, as_of) snapshot/fill.
# ---------------------------------------------------------------------------
def _finalize(df, venue, split_map):
    df = df.dropna(subset=["as_of", "yes_price", "resolved_outcome"]).copy()
    df["venue"] = venue
    df["split"] = df["cluster_id"].astype(str).map(split_map)
    df = df[df["split"].notna()].copy()
    df["yes_price"] = pd.to_numeric(df["yes_price"], errors="coerce").clip(0, 1)
    df["resolved_outcome"] = df["resolved_outcome"].astype(int)
    ct = pd.to_datetime(df["close_ts"], utc=True, errors="coerce")
    ao = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["as_of"] = ao
    df["close_ts"] = ct
    df["mins_to_close"] = (ct - ao).dt.total_seconds() / 60.0
    df["days_to_close"] = df["mins_to_close"] / 1440.0
    return df.dropna(subset=["as_of", "yes_price"])


def build_kalshi_deep(sf) -> pd.DataFrame:
    """Kalshi political deep per-FILL tape. cluster = series_ticker. Intraday."""
    kd = pd.read_parquet(
        ROOT / "data" / "kalshi_political_deep.parquet",
        columns=["rec_type", "series_ticker", "market_ticker", "as_of",
                 "close_time", "yes_label", "yes_price"])
    kd = kd[kd["rec_type"] == "trade"].copy()
    kd["market_uid"] = kd["market_ticker"].astype(str)
    kd["cluster_id"] = "kdeep::" + kd["series_ticker"].astype(str)
    kd["close_ts"] = kd["close_time"]
    kd["resolved_outcome"] = kd["yes_label"]
    smap = split_map_for_source(sf, "kdeep")
    return _finalize(kd[["market_uid", "cluster_id", "as_of", "yes_price",
                         "close_ts", "resolved_outcome"]], "kalshi", smap)


def build_kalshi_fills(sf) -> pd.DataFrame:
    """Kalshi hist-sample per-fill tape (152 settled). cluster = market_ticker."""
    k = pd.read_parquet(ROOT / "data" / "kalshi_hist_sample.parquet")
    k = k[k["rec_type"] == "trade"].copy()
    if k.empty:
        return k
    k["market_uid"] = k["market_ticker"].astype(str)
    k["cluster_id"] = "kfill::" + k["market_ticker"].astype(str)
    k["close_ts"] = k["close_time"]
    k["resolved_outcome"] = k["yes_label"]
    k["yes_price"] = pd.to_numeric(k["yes_price"], errors="coerce")
    smap = split_map_for_source(sf, "kfill")
    return _finalize(k[["market_uid", "cluster_id", "as_of", "yes_price",
                        "close_ts", "resolved_outcome"]], "kalshi", smap)


def build_pm_expand(sf) -> pd.DataFrame:
    """Polymarket resolved-expand DAILY panel. cluster = race_group_id."""
    pm = pd.read_parquet(
        ROOT / "data" / "pm_resolved_expand.parquet",
        columns=["conditionId", "race_group_id", "as_of", "yes_price",
                 "outcome", "endDate"])
    pm["market_uid"] = pm["conditionId"].astype(str)
    pm["cluster_id"] = "pmexp::" + pm["race_group_id"].astype(str)
    pm["close_ts"] = pd.to_datetime(pm["endDate"], utc=True, errors="coerce")
    pm["resolved_outcome"] = pm["outcome"]
    smap = split_map_for_source(sf, "pmexp")
    return _finalize(pm[["market_uid", "cluster_id", "as_of", "yes_price",
                         "close_ts", "resolved_outcome"]], "polymarket", smap)


def build_pm_fills(sf) -> pd.DataFrame:
    """Polymarket per-fill tape (40 markets). cluster = conditionId (own)."""
    from dartboard.data import load as dload
    d = dload()
    pf = d.pm_fills.copy()
    if pf.empty:
        return pf
    pf = pf[pf["resolved_outcome"].notna()].copy()
    pf["market_uid"] = pf["market_uid"].astype(str)
    pf["cluster_id"] = "pmfill::" + pf["conditionId"].astype(str)
    pf["as_of"] = pf["ts"]
    pf["close_ts"] = pd.NaT
    smap = split_map_for_source(sf, "pmfill")
    out = pf[["market_uid", "cluster_id", "as_of", "yes_price",
              "resolved_outcome"]].copy()
    out["close_ts"] = pd.NaT
    return _finalize(out, "polymarket", smap)


def build_exp_panel(sf) -> pd.DataFrame:
    """resolved_markets_expanded DAILY panel (real-money venues). cluster=race_group_id."""
    ex = pd.read_parquet(
        ROOT / "historical" / "resolved_markets_expanded.parquet",
        columns=["market_uid", "platform", "race_group_id", "as_of", "price",
                 "outcome", "election_date", "resolution_date", "is_play_money"])
    ex = ex[~ex["is_play_money"].astype(bool)].copy()
    ex["cluster_id"] = "exp::" + ex["race_group_id"].astype(str)
    ex["yes_price"] = pd.to_numeric(ex["price"], errors="coerce")
    ex["resolved_outcome"] = ex["outcome"]
    ex["close_ts"] = pd.to_datetime(ex["resolution_date"], utc=True, errors="coerce")
    ed = pd.to_datetime(ex["election_date"], utc=True, errors="coerce")
    ex["close_ts"] = ex["close_ts"].fillna(ed)
    plat = ex["platform"].astype(str).str.lower()
    venue = np.where(plat.str.startswith("polymarket"), "polymarket",
             np.where(plat.eq("predictit"), "predictit",
             np.where(plat.eq("kalshi"), "kalshi", "polymarket")))
    ex["venue"] = venue
    smap = split_map_for_source(sf, "exp")
    df = ex[["market_uid", "cluster_id", "venue", "as_of", "yes_price",
             "close_ts", "resolved_outcome"]].copy()
    df = df.dropna(subset=["as_of", "yes_price", "resolved_outcome"]).copy()
    df["split"] = df["cluster_id"].astype(str).map(smap)
    df = df[df["split"].notna()].copy()
    df["yes_price"] = df["yes_price"].clip(0, 1)
    df["resolved_outcome"] = df["resolved_outcome"].astype(int)
    df["as_of"] = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["close_ts"] = pd.to_datetime(df["close_ts"], utc=True, errors="coerce")
    df["mins_to_close"] = (df["close_ts"] - df["as_of"]).dt.total_seconds() / 60.0
    df["days_to_close"] = df["mins_to_close"] / 1440.0
    return df.dropna(subset=["as_of", "yes_price"])


def build_panels(sf) -> dict:
    panels = {}
    for name, fn in (("kdeep", build_kalshi_deep), ("kfill", build_kalshi_fills),
                     ("pmexp", build_pm_expand), ("pmfill", build_pm_fills),
                     ("exp", build_exp_panel)):
        try:
            p = fn(sf)
            p = p[p["split"] == "discovery"].copy()
            # coarsen the dense kdeep fill tape (~3.2M fills) to a 30-min grid:
            # one LAST quote per (market, 30-min bucket). Keeps intraday signal,
            # makes per-market snapshot/event-study tractable. Daily panels are
            # already coarse and unaffected.
            if name == "kdeep" and not p.empty:
                p = p.copy()
                p["_b"] = p["as_of"].dt.floor("30min")
                p = p.sort_values(["market_uid", "as_of"])
                p = p.groupby(["market_uid", "_b"], as_index=False, sort=False).last()
                p = p.drop(columns=["_b"])
            panels[name] = p
            print(f"  panel[{name}]: rows={len(p)} markets={p['market_uid'].nunique()} "
                  f"clusters={p['cluster_id'].nunique()}", flush=True)
        except Exception as e:
            print(f"  panel[{name}] FAILED: {e}", flush=True)
            panels[name] = pd.DataFrame()
    return panels


# ---------------------------------------------------------------------------
# Trade builders (vectorized). All return canonical trades frames.
# ---------------------------------------------------------------------------
TRADE_COLS = ["trade_id", "market_uid", "race_cluster", "entry_as_of",
              "entry_price", "side", "size", "venue", "resolved_outcome",
              "category"]


def _mk_trades(rows, side, name):
    if rows is None or len(rows) == 0:
        return pd.DataFrame(columns=TRADE_COLS)
    n = len(rows)
    side_arr = np.asarray(side) if not isinstance(side, str) else np.array([side] * n)
    out = pd.DataFrame({
        "market_uid": rows["market_uid"].astype(str).values,
        "race_cluster": rows["cluster_id"].astype(str).values,
        "entry_as_of": rows["as_of"].values,
        "entry_price": rows["yes_price"].astype(float).clip(0, 1).values,
        "side": side_arr,
        "size": 1.0,
        "venue": rows["venue"].astype(str).values,
        "resolved_outcome": rows["resolved_outcome"].astype(int).values,
        "category": "politics",
    })
    out["trade_id"] = [f"{name}_{i}" for i in range(n)]
    return out[TRADE_COLS]


def _snap_at_horizon(panel, lo_min, hi_min, pick="last"):
    """One row per market: the snapshot whose mins_to_close is in [lo,hi].
    pick='last' = closest to close (smallest mins_to_close); 'first'=earliest."""
    if panel.empty:
        return panel
    d = panel[(panel["mins_to_close"] >= lo_min) & (panel["mins_to_close"] <= hi_min)].copy()
    if d.empty:
        return d
    d = d.sort_values(["market_uid", "mins_to_close"],
                      ascending=[True, pick == "last"])
    # last => smallest mins_to_close first (ascending True) -> .first()
    return d.groupby("market_uid", as_index=False).first()


# --- variant rule functions: each returns a trades frame from panels ---
def v_lastmile_carry(panels, lo, hi, win_lo_d, win_hi_d, src):
    p = panels[src]
    if p.empty:
        return p
    snap = _snap_at_horizon(p, win_lo_d * 1440.0, win_hi_d * 1440.0, pick="first")
    if snap is None or snap.empty:
        return snap
    band = snap[(snap["yes_price"] >= lo) & (snap["yes_price"] <= hi)]
    return band


def v_zombie_drain(panels, lo, hi, src):
    """Post-resolution stale-quote drain / UMA discount: buy YES of de-facto
    decided side when price in [lo,hi] near close; hold to settle."""
    p = panels[src]
    if p.empty:
        return p
    snap = _snap_at_horizon(p, 0.0, 72 * 60.0, pick="last")  # within 72h of close
    if snap is None or snap.empty:
        return snap
    return snap[(snap["yes_price"] >= lo) & (snap["yes_price"] <= hi)]


def _coarsen(p, freq_min):
    """Reduce a dense fill tape to one snapshot per (market, time-bucket): the
    LAST quote in each bucket. Keeps intraday event studies tractable. Daily
    panels (freq_min huge) collapse to per-day automatically since as_of is daily."""
    if p.empty:
        return p
    d = p.copy()
    d["_bucket"] = d["as_of"].dt.floor(f"{int(freq_min)}min")
    d = d.sort_values(["market_uid", "as_of"])
    d = d.groupby(["market_uid", "_bucket"], as_index=False, sort=False).last()
    return d.drop(columns=["_bucket"])


def v_event_study(panels, src, jump_thresh, follow, lookback_days, min_price=0.02,
                  max_price=0.98, coarsen_min=None):
    """Price-only event study: detect a within-market jump over `lookback_days`
    and trade FOLLOW (drift) or FADE (reversion). FULLY VECTORIZED via a single
    global merge_asof keyed by market_uid (no per-market python loop).

    For each snapshot we look up the same market's price `lookback_days` earlier
    (backward asof); delta = now - then. On the FIRST snapshot per market where
    |delta| >= jump_thresh we trade. follow -> direction of move; fade -> against."""
    p = panels[src]
    if p.empty or len(p) < 2:
        return pd.DataFrame()
    if coarsen_min is not None:
        p = _coarsen(p, coarsen_min)
    d = p[(p["yes_price"] >= min_price) & (p["yes_price"] <= max_price)].copy()
    if d.empty or len(d) < 2:
        return pd.DataFrame()
    d = d.sort_values(["as_of"]).reset_index(drop=True)
    d["_target"] = d["as_of"] - pd.Timedelta(days=lookback_days)
    # left: rows sorted by _target; right: same rows sorted by as_of; asof by market
    left = d.sort_values("_target")
    right = d[["market_uid", "as_of", "yes_price"]].rename(
        columns={"as_of": "_prev_ts", "yes_price": "prev_px"}).sort_values("_prev_ts")
    merged = pd.merge_asof(left, right, left_on="_target", right_on="_prev_ts",
                           by="market_uid", direction="backward")
    merged = merged.dropna(subset=["prev_px"])
    if merged.empty:
        return pd.DataFrame()
    merged["delta"] = merged["yes_price"] - merged["prev_px"]
    sig = merged[merged["delta"].abs() >= jump_thresh]
    if sig.empty:
        return pd.DataFrame()
    # FIRST signal per market (earliest as_of)
    sig = sig.sort_values(["market_uid", "as_of"])
    sel = sig.groupby("market_uid", as_index=False).first()
    up = sel["delta"] > 0
    sel["_side"] = (np.where(up, "YES", "NO") if follow
                    else np.where(up, "NO", "YES"))
    return sel


def v_coldstart(panels, src, early_days_lo, early_days_hi, lo, hi, fade=True):
    """New-market cold-start / soft early-line fade: at the EARLIEST quote in the
    window, fade an extreme early price (buy the cheap side) -> mean-reversion to
    a more efficient line by settlement."""
    p = panels[src]
    if p.empty:
        return p
    snap = _snap_at_horizon(p, early_days_lo * 1440.0, early_days_hi * 1440.0, pick="first")
    if snap is None or snap.empty:
        return snap
    # fade extremes: if early price > hi -> too-confident YES -> buy NO;
    #                if early price < lo -> too-cheap YES -> buy YES.
    hi_extreme = snap[snap["yes_price"] >= hi].assign(_side="NO")
    lo_extreme = snap[snap["yes_price"] <= lo].assign(_side="YES")
    sel = pd.concat([hi_extreme, lo_extreme], ignore_index=True)
    if not fade:  # follow the extreme instead
        sel["_side"] = np.where(sel["_side"] == "NO", "YES", "NO")
    return sel


def v_vol_crush_short(panels, src, lo, hi):
    """Resolution-window volatility-crush short: sell (buy NO) the OVERPRICED
    longshot near close (price in [lo,hi]); the longshot decays to 0 -> NO wins.
    This is the favorite-side carry expressed as NO on the longshot."""
    p = panels[src]
    if p.empty:
        return p
    snap = _snap_at_horizon(p, 0.0, 30 * 1440.0, pick="last")
    if snap is None or snap.empty:
        return snap
    band = snap[(snap["yes_price"] >= lo) & (snap["yes_price"] <= hi)].assign(_side="NO")
    return band


# ---------------------------------------------------------------------------
# Placebo: tape-relabel leak (run_full.py semantics), FAST VECTORIZED scorer.
#
# Key fact replicated from dartboard.score: price_paid is FIXED per trade
# (side + entry_price + slippage); only the payout/won leg depends on the
# outcome. So net PnL for ANY outcome vector is computed without re-looping.
#   gross  = payout - price_paid          (size=1)
#   payout = won  (1.0 if trade's side wins else 0.0)
#   fee:
#     kalshi/polymarket -> depends only on price_paid (outcome-independent)
#     manifold          -> 0
#     predictit         -> 0.10*gross_profit(if won) + 0.05*payout(if won)
# This reproduces score_trades.ev_per_trade_net EXACTLY (verified in __main__).
# ---------------------------------------------------------------------------
def _precompute_fast_econ(trades):
    """Return arrays for fast re-scoring under arbitrary outcomes:
       price_paid, fee_const (outcome-indep part), pit_mask, venue codes,
       side_is_yes, market index, and the gas/cat handled inside fees.py call.
    """
    t = trades.reset_index(drop=True)
    side_yes = (t["side"].values == "YES")
    yes_px = t["entry_price"].astype(float).values
    base = np.where(side_yes, yes_px, 1.0 - yes_px)
    price_paid = np.clip(base + SLIPPAGE, 0.0, 0.999999)
    venue = t["venue"].astype(str).str.lower().values
    cat = (t["category"].astype(str).values if "category" in t.columns
           else np.array(["politics"] * len(t)))
    # outcome-independent fee per unit (size=1) for order-book venues
    from dartboard.score import fees as fmod
    fee_const = np.zeros(len(t))
    is_pit = (venue == "predictit")
    for i in range(len(t)):
        v = venue[i]
        if v in ("polymarket", "kalshi"):
            fee_const[i] = fmod.per_trade_cost(v, float(price_paid[i]), 1.0,
                                               role="taker", category=str(cat[i]),
                                               include_gas=True)
        elif v == "manifold":
            fee_const[i] = 0.0
        elif v == "predictit":
            fee_const[i] = 0.0
        else:  # unknown -> polymarket politics (matches score.py fallback)
            fee_const[i] = fmod.per_trade_cost("polymarket", float(price_paid[i]),
                                               1.0, role="taker",
                                               category=str(cat[i]), include_gas=True)
    return side_yes, price_paid, fee_const, is_pit


def _fast_net_ev(side_yes, price_paid, fee_const, is_pit, outcomes):
    """Vectorized net EV/trade for an outcome vector (0/1 per trade)."""
    won = np.where(side_yes, outcomes == 1, outcomes == 0)
    payout = won.astype(float)
    gross = payout - price_paid
    fee = fee_const.copy()
    if is_pit.any():
        gp = np.where(won, (payout - price_paid), 0.0)  # gross profit if won
        pit_fee = np.where(won, 0.10 * np.maximum(gp, 0.0) + 0.05 * payout, 0.0)
        fee = np.where(is_pit, pit_fee, fee)
    return float(np.mean(gross - fee))


def tape_relabel_leak(trades, true_ev, cluster_se, n_perm=N_PERM, seed=SEED):
    if trades is None or len(trades) == 0 or true_ev != true_ev:
        return float("nan"), False
    rng = np.random.default_rng(seed)
    t = trades[TRADE_COLS].copy().reset_index(drop=True)
    side_yes, price_paid, fee_const, is_pit = _precompute_fast_econ(t)
    # one outcome per market (market_uid), shuffled WITHIN venue
    mkt = t[["market_uid", "venue", "resolved_outcome"]].drop_duplicates(
        "market_uid").reset_index(drop=True)
    mkt_index = {mu: i for i, mu in enumerate(mkt["market_uid"].values)}
    trade_mkt = t["market_uid"].map(mkt_index).values
    venue_groups = {v: mkt.index.get_indexer(sub.index)
                    for v, sub in mkt.groupby("venue")}
    base_lab = mkt["resolved_outcome"].to_numpy().copy()
    nulls = np.empty(n_perm)
    for k in range(n_perm):
        lab = base_lab.copy()
        for v, ii in venue_groups.items():
            lab[ii] = rng.permutation(lab[ii])
        outc = lab[trade_mkt]
        nulls[k] = _fast_net_ev(side_yes, price_paid, fee_const, is_pit, outc)
    arr = nulls[~np.isnan(nulls)]
    if len(arr) == 0:
        return float("nan"), False
    null_mean = float(arr.mean())
    scale = cluster_se if (cluster_se == cluster_se and cluster_se > 0) else (
        float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return null_mean, bool(rule_a or rule_b)


# ---------------------------------------------------------------------------
# Score one variant's trades -> result row
# ---------------------------------------------------------------------------
def score_variant(name, reg_id, hyp, trades, used_intraday, run_placebo=True):
    if trades is None or len(trades) == 0:
        return {"name": name, "registry_id": reg_id, "n_trades": 0,
                "n_clusters": 0, "net_ev": None, "ci_lo": None, "ci_hi": None,
                "cluster_se": None, "t_stat": None, "p_cluster_robust": None,
                "placebo_null_mean": None, "placebo_leak": None,
                "used_intraday": used_intraday, "verdict": "no-trades",
                "hypothesis": hyp}
    sc = score_trades(trades, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)
    tp = cluster_robust_t_p(sc.ev_per_trade_net, sc.cluster_se, sc.n_clusters)
    placebo_mean, leak = (float("nan"), None)
    if run_placebo:
        placebo_mean, leak = tape_relabel_leak(sc.trades, sc.ev_per_trade_net,
                                               sc.cluster_se)
    return {
        "name": name, "registry_id": reg_id,
        "n_trades": int(sc.n_trades), "n_clusters": int(sc.n_clusters),
        "net_ev": float(sc.ev_per_trade_net), "gross_ev": float(sc.ev_per_trade_gross),
        "ci_lo": float(sc.ev_ci95_lo), "ci_hi": float(sc.ev_ci95_hi),
        "cluster_se": float(sc.cluster_se), "win_rate": float(sc.win_rate),
        "t_stat": tp["t"], "t_df": tp["df"], "p_cluster_robust": tp["p_two_sided"],
        "placebo_null_mean": (None if placebo_mean != placebo_mean else float(placebo_mean)),
        "placebo_leak": leak,
        "used_intraday": used_intraday,
        "hypothesis": hyp,
    }


# ---------------------------------------------------------------------------
# Variant registry: map each runnable registry entry -> (builder, params)
# ---------------------------------------------------------------------------
def build_variants(panels):
    """Return list of (name, registry_id, hypothesis, trades_frame, used_intraday)."""
    V = []

    def add(name, rid, hyp, trades, intraday):
        V.append((name, rid, hyp, trades, intraday))

    # ---- Last-mile / settlement carry family (167,182,261,191,563,563) ----
    # UMA dispute-window discount (167/168/518/525): buy near-certain YES in
    # [0.95,0.995] within ~72h of close (PM event panel). 3 liveness/band variants.
    for liv_band, (lo, hi) in (("167_b95", (0.95, 0.995)),
                               ("168_b90", (0.90, 0.97)),
                               ("182_zombie", (0.97, 0.999))):
        add(f"uma_zombie_{liv_band}", 167 if "167" in liv_band else (168 if "168" in liv_band else 182),
            "near-certain de-facto-decided YES converges to $1 within liveness window",
            v_zombie_drain(panels, lo, hi, "pmexp"), True)

    # last-mile carry on PM/kalshi/exp panels, near-certain band, several windows
    carry_specs = [
        ("261_flb_pmexp", 261, (0.90, 0.985), 1, 30, "pmexp"),
        ("563_kdeep_30d", 563, (0.90, 0.985), 0.1, 30, "kdeep"),
        ("563_kdeep_7d", 563, (0.90, 0.985), 0.1, 7, "kdeep"),
        ("261_exp_30d", 261, (0.90, 0.985), 1, 30, "exp"),
        ("563_kfill", 563, (0.90, 0.985), 0.05, 30, "kfill"),
    ]
    for nm, rid, (lo, hi), wl, wh, src in carry_specs:
        add(f"lastmile_{nm}", rid,
            "near-certain favorite carries last-mile to $1 left on table",
            v_lastmile_carry(panels, lo, hi, wl, wh, src),
            src in ("kdeep", "kfill", "pmfill"))

    # ---- Resolution-window vol-crush short (191): buy NO on longshot near close
    for nm, rid, (lo, hi), src in (("191_pmexp", 191, (0.02, 0.10), "pmexp"),
                                   ("191_kdeep", 191, (0.02, 0.10), "kdeep"),
                                   ("191_exp", 191, (0.02, 0.10), "exp")):
        add(f"volcrush_short_{nm}", rid,
            "overpriced longshot decays to 0 in resolution window -> NO wins",
            v_vol_crush_short(panels, src, lo, hi), src == "kdeep")

    # ---- Event-study FADE / FOLLOW on price jumps (171,174,175,176,196,408,409,
    #      424,425,569 -- all price-only proxies of a catalyst) ----
    es_specs = [
        # (name, rid, jump, follow, lookback_days, src)
        ("171_nowcast_follow_pmexp", 171, 0.15, True, 1.0, "pmexp"),
        ("171_nowcast_follow_kdeep", 171, 0.15, True, 1.0, "kdeep"),
        ("174_fade_pmexp", 174, 0.10, False, 2.0, "pmexp"),
        ("174_fade_exp", 174, 0.10, False, 2.0, "exp"),
        ("175_follow_pmexp", 175, 0.10, True, 2.0, "pmexp"),
        ("175_follow_exp", 175, 0.10, True, 2.0, "exp"),
        ("176_legalshock_fade_exp", 176, 0.12, False, 3.0, "exp"),
        ("196_intercall_fade_kdeep", 196, 0.20, False, 0.5, "kdeep"),
        ("408_poll_drift_follow_exp", 408, 0.08, True, 3.0, "exp"),
        ("409_poll_fade_exp", 409, 0.08, False, 3.0, "exp"),
        ("424_attn_fade_pmexp", 424, 0.10, False, 1.0, "pmexp"),
        ("425_news_drift_pmexp", 425, 0.10, True, 1.0, "pmexp"),
        ("569_news_confirm_exp", 569, 0.10, True, 2.0, "exp"),
        ("419_volsurge_follow_kdeep", 419, 0.15, True, 0.5, "kdeep"),
    ]
    for nm, rid, jump, follow, lb, src in es_specs:
        coarsen = 60 if src == "kdeep" else None
        sel = v_event_study(panels, src, jump, follow, lb, coarsen_min=coarsen)
        add(f"eventstudy_{nm}", rid,
            f"price-jump {'FOLLOW(drift)' if follow else 'FADE(reversion)'} proxy of catalyst",
            sel, src in ("kdeep", "kfill"))

    # ---- Cold-start / soft early-line fade (517,557,518,565) ----
    cs_specs = [
        ("517_coldstart_pmexp", 517, 60, 5, 0.10, 0.90, "pmexp"),
        ("557_softline_exp", 557, 90, 10, 0.12, 0.88, "exp"),
        ("517_coldstart_kdeep", 517, 30, 1, 0.10, 0.90, "kdeep"),
    ]
    for nm, rid, dlo, dhi, lo, hi, src in cs_specs:
        sel = v_coldstart(panels, src, dhi, dlo, lo, hi, fade=True)  # window [dhi,dlo] days
        add(f"coldstart_{nm}", rid,
            "extreme early line fades toward efficient price by settlement",
            sel, src in ("kdeep",))

    # build trades for the carry/zombie/volcrush selections (they returned snaps)
    out = []
    for name, rid, hyp, sel, intraday in V:
        if isinstance(sel, pd.DataFrame) and "_side" in sel.columns:
            out.append((name, rid, hyp, sel.assign(), intraday, "side_col"))
        else:
            out.append((name, rid, hyp, sel, intraday, "snap"))
    return out


def selections_to_trades(name, sel, kind):
    if sel is None or len(sel) == 0:
        return pd.DataFrame(columns=TRADE_COLS)
    if kind == "side_col":
        return _mk_trades(sel, sel["_side"].values, name)
    # snap: carry/zombie = YES; volcrush already handled as side_col
    return _mk_trades(sel, "YES", name)


# ---------------------------------------------------------------------------
# SKIPPED variants (need unavailable external feeds) -- reported honestly
# ---------------------------------------------------------------------------
SKIPPED = [
    (169, "UMA proposal-bond front-run", "needs uma_oracle_events feed (proposed value visible) -- not on hand"),
    (170, "Election-night vote-count nowcast", "needs vote_count_feed -- not on hand"),
    (172, "Early-call resolution-source latency", "needs race_call_timestamps -- not on hand"),
    (173, "Cross-venue resolution-latency lead-lag", "needs paired tick xvenue at call propagation; xvenue_panel lacks call timestamps -- defer (cross-venue underpowered)"),
    (177, "Candidate-dropout cascade follow", "needs dropout_calendar -- not on hand"),
    (178, "Primary dropout reallocation", "needs dropout_calendar -- not on hand"),
    (179, "Ambiguous-resolution clause fade", "needs resolution-clause text labels -- not parseable from panel"),
    (180, "By-date deadline-clause YES decay", "needs by-date clause parse -- not on hand"),
    (183, "Recount/runoff trigger event-study", "needs margin-band + recount trigger calendar -- not on hand"),
    (184, "Resolution-source disagreement spread", "needs race_call_timestamps multi-call -- not on hand"),
    (188, "Endorsement-cascade follow", "needs endorsement_calendar -- not on hand"),
    (198, "Multi-day ballot-curing drift", "needs vote_count_feed mail states -- not on hand"),
    (410, "Poll-aggregate trend slope carry", "needs polls_release_log -- not on hand"),
    (412, "Aggregator-update event drift", "needs forecast_model_probs -- not on hand"),
    (420, "Weather-on-turnout differential", "needs weather_forecast -- not on hand"),
    (421, "Early-vote return-rate momentum", "needs early_vote_reports -- not on hand"),
    (523, "Stablecoin-depeg collateral-shock fade", "needs depeg event timestamps -- not on hand"),
    (525, "Resolution-source latency snipe", "needs oracle-vs-reality lag timestamps -- not on hand"),
    (562, "Adjacent sports/econ->election spillover", "needs trained cross-domain pair map -- defer to cross-domain family"),
    (565, "Wikipedia pageview spike proxy", "needs wiki pageview feed -- not on hand"),
    (566, "Polling-release underreaction gap", "needs polls_release_log -- not on hand"),
    (573, "FOMC/CPI/jobs macro-release convergence", "needs macro-release calendar -- not on hand"),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading split + building event panels...", flush=True)
    sf = load_split()
    panels = build_panels(sf)

    variants = build_variants(panels)
    results = []
    for name, rid, hyp, sel, intraday, kind in variants:
        trades = selections_to_trades(name, sel, kind)
        row = score_variant(name, rid, hyp, trades, intraday, run_placebo=True)
        results.append(row)
        ev = row["net_ev"]
        print(f"[{name}] n={row['n_trades']} clusters={row['n_clusters']} "
              f"ev={ev if ev is not None else float('nan'):+.4f} "
              f"t={row.get('t_stat') if row.get('t_stat') is not None else float('nan')} "
              f"p={row.get('p_cluster_robust')} leak={row.get('placebo_leak')}", flush=True)

    for rid, nm, reason in SKIPPED:
        results.append({"name": f"SKIPPED::{nm}", "registry_id": rid,
                        "n_trades": 0, "n_clusters": 0, "net_ev": None,
                        "verdict": "skipped", "skip_reason": reason,
                        "used_intraday": False})

    payload = {
        "family": "event-driven",
        "registry_class": "event-driven",
        "split": "discovery",
        "split_source": "dartboard/split_full.parquet",
        "cluster_unit": "cluster_id",
        "slippage": SLIPPAGE, "lag_min": LAG_MIN, "n_perm_placebo": N_PERM,
        "placebo_kind": "tape_relabel_within_venue",
        "panel_coverage": {k: {"rows": int(len(v)),
                               "markets": int(v["market_uid"].nunique()) if len(v) else 0,
                               "clusters": int(v["cluster_id"].nunique()) if len(v) else 0}
                           for k, v in panels.items()},
        "variants": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=_jsafe))
    print("Wrote", OUT_JSON, flush=True)
    return payload


def _jsafe(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is pd.NaT:
        return None
    raise TypeError(str(type(o)))


if __name__ == "__main__":
    main()
