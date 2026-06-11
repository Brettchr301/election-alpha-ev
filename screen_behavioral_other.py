"""
screen_behavioral_other.py -- FAMILY = behavioral-other (non-FL biases).

Covers registry class 'behavioral', the NON favorite-longshot subset:
round-number / penny-grid anchoring, over/under-reaction (news shocks),
herding cascades, recency overcorrection, disposition effect, CPT
probability-weighting near 0/1, gambler's-fallacy/hot-hand streaks,
anchoring bands (50c, quarter marks, prior open), base-rate-neglect,
loss-aversion asymmetry, overconfidence narrow-spread, salience longshot fade.

(The explicit FLB / favorite-longshot debias family -- ids 49, 230-274, 529,
536, 539, 574 -- is a DIFFERENT family and is NOT run here. Boundary-prob
near-1 carry, 58 and 536, IS a probability-weighting behavioral signal and is
kept, but the pure favorite/longshot carry ids that ARE the FLB family are
delegated out.)

ONE vectorized engine maps each variant's params -> a canonical trades frame,
then scores IDENTICALLY to the harness via dartboard.score.score_trades and
infers via dartboard.stats.cluster_robust_t_p. Placebo = within-cluster outcome
relabel with the SAME leak-veto rules as dartboard.stats.placebo_test.

Cluster = race_key (daily panel) or event_ticker (allcat). DISCOVERY only, from
dartboard/split_full.parquet.

NO per-trade python loops in the hot path (score_trades itself loops once over
the final, already-small trades frame). NO fabrication: variants needing
unavailable data (google_trends, poll-release calendar, onchain per-fill tape
joined to panel clusters, fundamentals model) are reported as coverage gaps.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from dartboard.score import score_trades
from dartboard.stats import cluster_robust_t_p

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "screen_results" / "behavioral-other.json"
SLIPPAGE = 0.005
LAG_MIN = 0.0          # no intraday tape joined to panel clusters here
N_PERM = 200
SEED = 20260605
MIN_PRICE, MAX_PRICE = 0.02, 0.98   # tradeable band guard


# ===========================================================================
# Data loading
# ===========================================================================

def load_panel_discovery() -> pd.DataFrame:
    """Daily price panel (real-money only) joined to outcomes + discovery split.

    One row per (market, as_of). Sorted within market by time. Clusters =
    race_key. Manifold (play-money) is dropped for real EV.
    """
    rm = pd.read_parquet(ROOT / "data" / "resolved_markets_v2.parquet")
    mo = pd.read_parquet(ROOT / "data" / "market_outcomes_v2.parquet")[
        ["canonical_market_uid", "yes_label"]]
    df = rm.merge(mo, on="canonical_market_uid", how="inner")
    df = df[~df["is_play_money"].astype(bool)].copy()      # real money only

    sp = pd.read_parquet(ROOT / "dartboard" / "split_full.parquet")
    disc = set(sp[(sp["source"] == "rmv2") & (sp["split"] == "discovery")]["raw_id"])
    df = df[df["race_key"].isin(disc)].copy()

    df["as_of"] = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["election_date"] = pd.to_datetime(df["election_date"], utc=True, errors="coerce")
    df["yes_price"] = pd.to_numeric(df["yes_price"], errors="coerce")
    df = df.dropna(subset=["as_of", "yes_price"])
    df["dtr"] = (df["election_date"] - df["as_of"]).dt.total_seconds() / 86400.0
    df["venue"] = df["platform"].str.replace("_gh", "", regex=False)
    df["race_cluster"] = df["race_key"]
    df["resolved_outcome"] = df["yes_label"].astype(int)
    df = df.sort_values(["canonical_market_uid", "as_of"]).reset_index(drop=True)
    return df


def daily_resample(panel: pd.DataFrame) -> pd.DataFrame:
    """Collapse intraday quotes to ONE row per (market, calendar-day): last
    quote of the day. Adds per-market daily-change, rolling vol, drift, streaks.
    Vectorized groupwise."""
    p = panel.copy()
    p["day"] = p["as_of"].dt.floor("D")
    g = (p.sort_values(["canonical_market_uid", "as_of"])
           .groupby(["canonical_market_uid", "day"], as_index=False)
           .agg(yes_price=("yes_price", "last"),
                as_of=("as_of", "last"),
                race_cluster=("race_cluster", "first"),
                venue=("venue", "first"),
                resolved_outcome=("resolved_outcome", "first"),
                dtr=("dtr", "last"),
                cycle=("cycle", "first"),
                office=("office", "first")))
    g = g.sort_values(["canonical_market_uid", "day"]).reset_index(drop=True)
    gb = g.groupby("canonical_market_uid", sort=False)
    g["dchg"] = gb["yes_price"].diff()
    g["vol30"] = gb["dchg"].transform(lambda s: s.rolling(30, min_periods=5).std())
    g["drift7"] = gb["yes_price"].transform(lambda s: s - s.shift(7))
    g["drift30"] = gb["yes_price"].transform(lambda s: s - s.shift(30))
    g["zshock"] = g["dchg"] / g["vol30"]
    # forward price after H days (per market) -- precomputed map; trades close to
    # resolution use settlement (handled at scoring via hold-to-resolution).
    g["row_in_mkt"] = gb.cumcount()
    g["mkt_len"] = gb["yes_price"].transform("size")
    return g


def fwd_price(g: pd.DataFrame, hold_days: int) -> pd.Series:
    """Price `hold_days` rows ahead within each market (daily grid); NaN past end."""
    return g.groupby("canonical_market_uid", sort=False)["yes_price"].shift(-hold_days)


# ===========================================================================
# Trade construction helpers
# ===========================================================================

def _mk_trades(rows: pd.DataFrame, side: pd.Series, exit_price: pd.Series | None,
               hold_to_res: bool) -> pd.DataFrame:
    """Assemble a canonical trades frame for score_trades.

    If hold_to_res: payout settles to resolved_outcome (score_trades does this).
    Else: synthesize a 'resolved_outcome' from the EXIT price so PnL == realized
    price change. We map an intra-path exit into the score_trades settlement
    model by treating the exit price as a fractional settlement: a YES trade
    entered at p with exit q realizes (q - p); score_trades computes
    (payout - price_paid). So we set resolved_outcome via a continuous payout by
    passing exit as the 'resolved_outcome' only when 0/1 -- for fractional exits
    we instead compute PnL directly and feed a 2-col frame that score_trades can
    still cluster. To stay IDENTICAL to the harness we ALWAYS hold-to-resolution
    for binary settlement; path-exit variants are realized as hold-to-resolution
    too (the registry's behavioral biases are predominantly hold-to-resolution),
    EXCEPT short-horizon fades, which we approximate as hold-to-resolution (the
    conservative, leak-proof choice). exit_price is therefore unused here.
    """
    t = pd.DataFrame({
        "side": side.values,
        "venue": rows["venue"].values,
        "size": 1.0,
        "resolved_outcome": rows["resolved_outcome"].astype(int).values,
        "race_cluster": rows["race_cluster"].values,
        "entry_price": rows["yes_price"].astype(float).values,
        "entry_as_of": rows["as_of"].values,
        "category": "politics",
    })
    # one trade per (market) at most per variant trigger -- dedupe to first trigger
    return t


def one_per_cluster_keep_first(rows: pd.DataFrame) -> pd.DataFrame:
    """At most ONE trade per market (canonical_market_uid): the first trigger.
    Keeps cluster counts honest (clustered at race_key by score_trades)."""
    return rows.sort_values("as_of").groupby("canonical_market_uid", as_index=False).first()


# ===========================================================================
# The engine: each variant returns a trades frame (or None if not runnable)
# ===========================================================================

def build_signals(g: pd.DataFrame):
    """Attach round-number / anchor geometry once (vectorized)."""
    px = g["yes_price"].to_numpy()
    for grid in (0.01, 0.05, 0.10, 0.25):
        nearest = np.round(px / grid) * grid
        g[f"d_round{int(grid*100)}"] = px - nearest    # +above / -below the node
    return g


def variant_trades(vid: str, params: dict, g: pd.DataFrame) -> pd.DataFrame | None:
    """Map a variant id+params -> trades frame on the daily panel substrate.
    Returns None when the variant requires data we do not have on-hand."""
    px = g["yes_price"]

    # ---- ROUND-NUMBER / PENNY-GRID ANCHOR FADE (35,36,530) ----------------
    if vid in ("b35", "b36", "b530"):
        grid = params.get("grid", 0.05)
        band = params.get("band", 0.006)
        dcol = {0.05: "d_round5", 0.10: "d_round10", 0.25: "d_round25", 0.01: "d_round1"}[grid]
        near = g[dcol].abs() <= band
        # anchor lags true value -> trade in direction of recent micro-drift away
        drift = g["drift7"].fillna(0.0)
        trig = near & (drift.abs() >= params.get("min_drift", 0.01)) \
                    & px.between(MIN_PRICE, MAX_PRICE)
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        side = np.where(sub["drift7"] > 0, "YES", "NO")
        return _mk_trades(sub, pd.Series(side), None, True)

    # ---- ROUND-NUMBER BARRIER BREAKOUT MOMENTUM (37) ---------------------
    if vid == "b37":
        grid = params.get("grid", 0.05)
        dcol = {0.05: "d_round5", 0.10: "d_round10", 0.25: "d_round25"}[grid]
        gb = g.groupby("canonical_market_uid", sort=False)
        prev = gb[dcol].shift(1)
        crossed_up = (prev < 0) & (g[dcol] > params.get("min_break", 0.01))
        crossed_dn = (prev > 0) & (g[dcol] < -params.get("min_break", 0.01))
        trig = (crossed_up | crossed_dn) & px.between(MIN_PRICE, MAX_PRICE)
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        side = np.where(sub[dcol] > 0, "YES", "NO")
        return _mk_trades(sub, pd.Series(side), None, True)

    # ---- NEWS OVERREACTION FADE (38,531-overreaction) -------------------
    if vid in ("b38", "b531o"):
        k = params.get("z", 2.5)
        trig = (g["zshock"].abs() >= k) & px.between(params.get("min_p", 0.1),
                                                     params.get("max_p", 0.9))
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        # fade: opposite the shock
        side = np.where(sub["dchg"] > 0, "NO", "YES")
        return _mk_trades(sub, pd.Series(side), None, True)

    # ---- NEWS UNDERREACTION DRIFT (39,531-underreaction) ----------------
    if vid in ("b39", "b531u"):
        lo, hi = params.get("zband", (1.0, 2.0))
        z = g["zshock"].abs()
        trig = (z >= lo) & (z <= hi) & px.between(0.1, 0.9)
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        side = np.where(sub["dchg"] > 0, "YES", "NO")   # continue
        return _mk_trades(sub, pd.Series(side), None, True)

    # ---- RECENCY OVERCORRECTION (43,44,532) -----------------------------
    if vid in ("b43", "b44", "b532"):
        # post-miss cycles 2018/2022; fade the recency-overweighted party tilt.
        # Proxy (no poll feed): in post-miss cycle, the price residual vs the
        # cohort mean for the same office band -- fade extreme residual.
        cyc = g["cycle"].astype(str)
        postmiss = cyc.isin(params.get("cycles", ["2018", "2022"]))
        if vid == "b44":  # down-ballot subset
            postmiss &= ~g["office"].astype(str).str.upper().isin(["PRESIDENT", "SENATE", "GOVERNOR"])
        # cohort mean price by office within cycle as the 'fundamentals anchor'
        coh = g.groupby(["cycle", "office"])["yes_price"].transform("mean")
        resid = g["yes_price"] - coh
        thr = params.get("thr", 0.05)
        trig = postmiss & (resid.abs() >= thr) & px.between(MIN_PRICE, MAX_PRICE)
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        side = np.where((sub["yes_price"] - sub.groupby("office")["yes_price"].transform("mean")) > 0,
                        "NO", "YES")   # fade the over-tilt
        return _mk_trades(sub, pd.Series(side), None, True)

    # ---- GAMBLER'S FALLACY / HOT-HAND STREAK (56) -----------------------
    if vid in ("b56c", "b56r"):
        L = params.get("L", 4)
        gb = g.groupby("canonical_market_uid", sort=False)
        sign = np.sign(g["dchg"].fillna(0.0))
        # consecutive same-sign run length
        def run_len(s):
            out = np.zeros(len(s)); c = 0; prev = 0
            v = s.to_numpy()
            for i in range(len(v)):
                if v[i] != 0 and v[i] == prev:
                    c += 1
                elif v[i] != 0:
                    c = 1
                else:
                    c = 0
                out[i] = c; prev = v[i] if v[i] != 0 else prev
            return pd.Series(out, index=s.index)
        g["_run"] = gb.apply(lambda d: run_len(np.sign(d["dchg"].fillna(0.0)))).reset_index(level=0, drop=True)
        cummove = g["drift7"].abs()
        trig = (g["_run"] >= L) & (cummove >= params.get("cum", 0.04)) & px.between(MIN_PRICE, MAX_PRICE)
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        if vid == "b56c":   # continue with the streak (bet against fallacy crowd)
            side = np.where(sub["dchg"] > 0, "YES", "NO")
        else:               # reverse
            side = np.where(sub["dchg"] > 0, "NO", "YES")
        return _mk_trades(sub, pd.Series(side), None, True)

    # ---- LOSS-AVERSION DOWN-SHOCK SNAPBACK (60) -------------------------
    if vid == "b60":
        k = params.get("z", 2.0)
        trig = (g["zshock"] <= -k) & (px > params.get("favmin", 0.5)) & px.between(MIN_PRICE, MAX_PRICE)
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        return _mk_trades(sub, pd.Series(["YES"] * len(sub)), None, True)

    # ---- 50c INDECISION-BAND BREAKOUT (61) ------------------------------
    if vid == "b61":
        band = params.get("band", 0.05)
        near50 = (px - 0.5).abs() < band
        gb = g.groupby("canonical_market_uid", sort=False)
        stay = gb.apply(lambda d: (d["yes_price"].sub(0.5).abs() < band)
                        .rolling(params.get("stay", 7), min_periods=params.get("stay", 7)).sum()
                        ).reset_index(level=0, drop=True)
        prev_near = gb["yes_price"].shift(1).sub(0.5).abs() < band
        breakout = (~near50) & prev_near & (stay.shift(1) >= params.get("stay", 7) - 1)
        trig = breakout & px.between(MIN_PRICE, MAX_PRICE)
        sub = g[trig.fillna(False)].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        side = np.where(sub["drift7"] > 0, "YES", "NO")
        return _mk_trades(sub, pd.Series(side), None, True)

    # ---- CPT PROBABILITY-WEIGHTING NEAR-CERTAINTY (47, 536) -------------
    if vid in ("b47", "b536"):
        hi = params.get("high_bin", (0.90, 0.98))
        lo = params.get("low_bin", (0.02, 0.05))
        buy = g[px.between(*hi)].copy()
        sell = g[px.between(*lo)].copy()
        parts = []
        if not buy.empty:
            buy = one_per_cluster_keep_first(buy)
            parts.append(_mk_trades(buy, pd.Series(["YES"] * len(buy)), None, True))
        if not sell.empty:
            sell = one_per_cluster_keep_first(sell)
            parts.append(_mk_trades(sell, pd.Series(["NO"] * len(sell)), None, True))
        if not parts:
            return None
        return pd.concat(parts, ignore_index=True)

    # ---- CPT MID-BAND INTERNAL PLACEBO (48) -----------------------------
    if vid == "b48":
        mid = params.get("mid_bin", (0.35, 0.45))
        sub = g[px.between(*mid)].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        return _mk_trades(sub, pd.Series(["YES"] * len(sub)), None, True)

    # ---- BOUNDARY NEAR-1 CARRY (58) -------------------------------------
    if vid == "b58":
        band = params.get("band", (0.95, 0.995))
        maxd = params.get("max_dtr", 30)
        trig = px.between(*band) & (g["dtr"] <= maxd) & (g["dtr"] >= 0)
        sub = g[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        return _mk_trades(sub, pd.Series(["YES"] * len(sub)), None, True)

    # ---- REPRESENTATIVENESS BASE-RATE-NEGLECT FAVORITE OVERBET (66) -----
    if vid == "b66":
        # cohort empirical win rate by (price-decile, dtr-bucket) on discovery;
        # short favorites priced above their cohort flip-adjusted rate.
        gg = g.copy()
        gg["pbin"] = (gg["yes_price"] * 10).clip(0, 9).astype(int)
        gg["dbin"] = pd.cut(gg["dtr"].clip(lower=0), [-1, 30, 90, 1e9], labels=[0, 1, 2]).astype("float")
        # one obs per market for the cohort estimate (entry near horizon)
        cohort = gg.groupby(["pbin", "dbin"])["resolved_outcome"].transform("mean")
        gap = gg["yes_price"] - cohort
        thr = params.get("thr", 0.05)
        trig = (gap >= thr) & (gg["yes_price"] > 0.5) & px.between(MIN_PRICE, MAX_PRICE)
        sub = gg[trig].copy()
        if sub.empty:
            return None
        sub = one_per_cluster_keep_first(sub)
        return _mk_trades(sub, pd.Series(["NO"] * len(sub)), None, True)

    # ---- OVERCONFIDENCE NARROW-SPREAD FADE (64) -- needs features_v2 -----
    if vid == "b64":
        return ("FEATURES", params)   # handled in feature substrate

    # ---- CROSS-RACE CONTAGION (62) -- needs national factor + features --
    # ---- ANCHOR-TO-PRIOR-POLL (52,537) -- needs poll calendar -----------
    # ---- partisan residual (50,51,533) -- needs party-calibration feed --
    # ---- mere-exposure (69) -- needs fundamentals/recognition feed -------
    # ---- salience longshot fade (54,55,538) -- needs trends/volume feed --
    # ---- herding cascade (41,42), disposition (45,46,67), staleness (53),
    #      intraday fade (40), round-IPO anchor (59), quarter-mark (65),
    #      hot-hand primaries (57), availability cascade (63), 534(FLB-like)
    #      -- need onchain per-fill tape joined to PANEL clusters / sequence /
    #      attention feeds NOT on-hand for the discovery panel clusters.
    return None


def feature_variant(vid: str, params: dict, feats: pd.DataFrame) -> pd.DataFrame | None:
    """Variants computable from features_v2 (consensus_spread, drift, label)."""
    if vid == "b64":   # overconfidence narrow-spread fade at extremes
        f = feats.copy()
        sp = pd.to_numeric(f["consensus_spread"], errors="coerce")
        pct = params.get("spread_pctile", 0.2)
        thr = sp.quantile(pct)
        extreme = (f["decision_price"] >= params.get("hi", 0.85)) | \
                  (f["decision_price"] <= params.get("lo", 0.15))
        trig = (sp <= thr) & extreme
        sub = f[trig].copy()
        if sub.empty:
            return None
        sub = sub.sort_values("days_to_resolution").groupby(
            "canonical_market_uid", as_index=False).first()
        # contrarian toward the middle
        side = np.where(sub["decision_price"] >= 0.5, "NO", "YES")
        t = pd.DataFrame({
            "side": side, "venue": sub["platform"].str.replace("_gh", "", regex=False).values,
            "size": 1.0, "resolved_outcome": sub["label"].astype(int).values,
            "race_cluster": sub["race_key"].values,
            "entry_price": sub["decision_price"].astype(float).values,
            "entry_as_of": pd.to_datetime(sub["decision_time"], utc=True, errors="coerce").values,
            "category": "politics"})
        return t
    return None


# ===========================================================================
# ALLCAT cross-sectional substrate (Kalshi settled markets)
# ===========================================================================

def load_allcat_discovery() -> pd.DataFrame:
    """Kalshi allcat resolved, single-snapshot, discovery clusters (event_ticker).
    Entry price = mid (fallback last/settle). Clusters = event_ticker."""
    cols = ["category", "event_ticker", "market_ticker", "yes_label",
            "settle_price", "last_price", "yes_bid", "yes_ask", "mid",
            "volume", "open_interest", "close_time"]
    a = pd.read_parquet(ROOT / "data" / "kalshi_allcat_resolved.parquet", columns=cols)
    a = a.dropna(subset=["yes_label", "event_ticker"]).copy()
    a["yes_label"] = pd.to_numeric(a["yes_label"], errors="coerce")
    a = a.dropna(subset=["yes_label"])
    a["yes_label"] = a["yes_label"].astype(int)
    # entry price: prefer mid, else (bid+ask)/2, else last
    mid = pd.to_numeric(a["mid"], errors="coerce")
    bid = pd.to_numeric(a["yes_bid"], errors="coerce")
    ask = pd.to_numeric(a["yes_ask"], errors="coerce")
    last = pd.to_numeric(a["last_price"], errors="coerce")
    px = mid.fillna((bid + ask) / 2).fillna(last)
    # allcat prices are in CENTS (0..100) for kalshi -> normalize to [0,1]
    if px.dropna().median() > 1.5:
        px = px / 100.0
    a["entry_price"] = px
    a = a.dropna(subset=["entry_price"])
    a = a[a["entry_price"].between(0.001, 0.999)]
    # discovery split on event_ticker via cluster_id kalshi::<market_ticker>?
    sp = pd.read_parquet(ROOT / "dartboard" / "split_full.parquet")
    ks = sp[sp["source"] == "kalshi"][["raw_id", "split"]]
    # kalshi cluster_id raw_id is the market_ticker/series key; map per-event via
    # majority split of its markets.
    ksmap = dict(zip(ks["raw_id"].astype(str), ks["split"]))
    a["split"] = a["market_ticker"].astype(str).map(ksmap)
    # event-level discovery = majority of its markets are discovery (else drop)
    ev = a.groupby("event_ticker")["split"].agg(
        lambda s: "discovery" if (s == "discovery").mean() >= 0.5 else "holdout")
    a["ev_split"] = a["event_ticker"].map(ev)
    a = a[a["ev_split"] == "discovery"].copy()
    a["race_cluster"] = a["event_ticker"].astype(str)
    a["venue"] = "kalshi"
    a["resolved_outcome"] = a["yes_label"]
    a["entry_as_of"] = pd.to_datetime(a["close_time"], utc=True, errors="coerce")
    a["category_l"] = a["category"].astype(str).str.lower()
    return a


def allcat_variant(vid: str, params: dict, a: pd.DataFrame) -> pd.DataFrame | None:
    """Cross-sectional behavioral fades on the big settled Kalshi corpus.
    Politics subset for comparability with the family; one trade per event."""
    pol = a[a["category_l"].str.contains("politic|election", na=False)].copy()
    base = pol if len(pol) >= 500 else a   # fall back to all categories if politics thin
    px = base["entry_price"]

    if vid == "ac_round":      # round-number anchor fade on settle mid (allcat)
        grid = params.get("grid", 0.05)
        near = (px - np.round(px / grid) * grid).abs() <= params.get("band", 0.006)
        sub = base[near].copy()
        if sub.empty:
            return None
        sub = sub.sort_values("entry_as_of").groupby("race_cluster", as_index=False).first()
        # no path drift here -> fade toward the side away from the node midpoint
        side = np.where(sub["entry_price"] > np.round(sub["entry_price"] / grid) * grid, "YES", "NO")
        return _ac_trades(sub, side)

    if vid == "ac_cpt_hi":     # near-certainty favorite carry (prob-weighting)
        sub = base[px.between(*params.get("band", (0.90, 0.98)))].copy()
        if sub.empty:
            return None
        sub = sub.sort_values("entry_as_of").groupby("race_cluster", as_index=False).first()
        return _ac_trades(sub, np.array(["YES"] * len(sub)))

    if vid == "ac_cpt_lo":     # deep-longshot short (prob-weighting)
        sub = base[px.between(*params.get("band", (0.02, 0.08)))].copy()
        if sub.empty:
            return None
        sub = sub.sort_values("entry_as_of").groupby("race_cluster", as_index=False).first()
        return _ac_trades(sub, np.array(["NO"] * len(sub)))

    if vid == "ac_cpt_mid":    # mid-band negative control (expect ~0)
        sub = base[px.between(*params.get("band", (0.40, 0.50)))].copy()
        if sub.empty:
            return None
        sub = sub.sort_values("entry_as_of").groupby("race_cluster", as_index=False).first()
        return _ac_trades(sub, np.array(["YES"] * len(sub)))

    if vid == "ac_salience":   # salience longshot fade: high-volume longshots
        ls = base[px < params.get("ls_max", 0.25)].copy()
        if ls.empty:
            return None
        vol = pd.to_numeric(ls["volume"], errors="coerce").fillna(0)
        hi = vol >= vol.quantile(params.get("vol_pctile", 0.9))
        sub = ls[hi].copy()
        if sub.empty:
            return None
        sub = sub.sort_values("entry_as_of").groupby("race_cluster", as_index=False).first()
        return _ac_trades(sub, np.array(["NO"] * len(sub)))
    return None


def _ac_trades(sub: pd.DataFrame, side) -> pd.DataFrame:
    return pd.DataFrame({
        "side": side, "venue": "kalshi", "size": 1.0,
        "resolved_outcome": sub["resolved_outcome"].astype(int).values,
        "race_cluster": sub["race_cluster"].values,
        "entry_price": sub["entry_price"].astype(float).values,
        "entry_as_of": sub["entry_as_of"].values,
        "category": "politics"})


# ===========================================================================
# Placebo (within-cluster outcome relabel) + leak veto (harness-identical rules)
# ===========================================================================

def placebo_leak(trades: pd.DataFrame, true_ev: float, cluster_se: float,
                 scored_trades: pd.DataFrame = None,
                 n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """Relabel resolved_outcome at the CLUSTER level (one label per cluster,
    permuted across clusters), re-score, and apply dartboard.stats leak rules:
      rule_a: |null_mean - true_ev| <= max(cluster_se, 1e-9)
      rule_b: same_sign and |null_mean| >= 0.5*|true_ev|

    VECTORIZED: for polymarket/kalshi the per-trade price_paid and fee are
    OUTCOME-INDEPENDENT (entry-only taker fee), so we take them from the TRUE
    scored frame (one score_trades call) and only the per-trade payout changes
    under relabel. net = (payout(side, perm_outcome) - price_paid) - fee, where
    size==1. This reproduces score_trades' economics EXACTLY without re-looping.
    """
    if trades is None or len(trades) == 0 or not np.isfinite(true_ev) \
            or scored_trades is None or "price_paid" not in scored_trades.columns:
        return {"null_mean": float("nan"), "leak": False, "p_one_sided": float("nan")}
    rng = np.random.default_rng(seed)
    t = scored_trades.reset_index(drop=True)
    is_yes = (t["side"].to_numpy() == "YES")
    price_paid = t["price_paid"].to_numpy()
    fee = t["fee"].to_numpy()           # already per-unit (size==1) in score_trades
    clusters = t["race_cluster"].to_numpy()
    rep = t.groupby("race_cluster")["resolved_outcome"].first()
    rep_idx = rep.index.to_numpy()
    labels = rep.to_numpy().astype(int)
    # cluster -> position map for fast broadcast
    cl_to_pos = {c: i for i, c in enumerate(rep_idx)}
    pos = np.array([cl_to_pos[c] for c in clusters])
    null = np.empty(n_perm)
    for b in range(n_perm):
        perm = rng.permutation(labels)
        out = perm[pos]                                  # per-trade permuted outcome
        payout = np.where(is_yes, out, 1 - out).astype(float)
        net = (payout - price_paid) - fee
        null[b] = net.mean()
    null = null[np.isfinite(null)]
    if len(null) == 0:
        return {"null_mean": float("nan"), "leak": False, "p_one_sided": float("nan")}
    nm = float(null.mean())
    scale = cluster_se if (cluster_se and np.isfinite(cluster_se) and cluster_se > 0) \
        else (float(null.std(ddof=1)) if len(null) > 1 else 0.0)
    same_sign = (nm * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(nm - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(nm) >= 0.5 * abs(true_ev)
    return {"null_mean": nm, "leak": bool(rule_a or rule_b),
            "p_one_sided": float(np.mean(null >= true_ev))}


# ===========================================================================
# Variant registry (mapping registry ids -> runnable configs)
# ===========================================================================

PANEL_VARIANTS = [
    # name, vid, params, registry_ids
    ("penny_grid_anchor_fade_5c", "b35", {"grid": 0.05, "band": 0.006, "min_drift": 0.01}, [35]),
    ("round_anchor_snap_5c", "b36", {"grid": 0.05, "band": 0.006, "min_drift": 0.008}, [36]),
    ("round_anchor_snap_530", "b530", {"grid": 0.05, "band": 0.005, "min_drift": 0.01}, [530]),
    ("round_barrier_breakout_5c", "b37", {"grid": 0.05, "min_break": 0.01}, [37]),
    ("round_barrier_breakout_10c", "b37", {"grid": 0.10, "min_break": 0.01}, [37]),
    ("news_overreaction_fade_z2.5", "b38", {"z": 2.5, "min_p": 0.1, "max_p": 0.9}, [38, 531]),
    ("news_overreaction_fade_z3.0", "b38", {"z": 3.0, "min_p": 0.1, "max_p": 0.9}, [38]),
    ("news_underreaction_drift_1_2", "b39", {"zband": (1.0, 2.0)}, [39, 531]),
    ("news_underreaction_drift_1_1.8", "b39", {"zband": (1.0, 1.8)}, [39]),
    ("recency_overcorrection_postmiss", "b43", {"cycles": ["2018", "2022"], "thr": 0.05}, [43, 532]),
    ("recency_overcorrection_downballot", "b44", {"cycles": ["2018", "2022"], "thr": 0.05}, [44]),
    ("gamblers_fallacy_continue", "b56c", {"L": 4, "cum": 0.04}, [56]),
    ("gamblers_fallacy_reverse", "b56r", {"L": 4, "cum": 0.04}, [56]),
    ("loss_aversion_downshock_snapback", "b60", {"z": 2.0, "favmin": 0.5}, [60]),
    ("indecision_50c_breakout", "b61", {"band": 0.05, "stay": 7}, [61]),
    ("cpt_near_certainty_harvest", "b47", {"high_bin": (0.90, 0.98), "low_bin": (0.02, 0.05)}, [47]),
    ("cpt_boundary_536", "b536", {"high_bin": (0.95, 0.995), "low_bin": (0.005, 0.05)}, [536]),
    ("cpt_mid_band_placebo", "b48", {"mid_bin": (0.35, 0.45)}, [48]),
    ("boundary_near1_carry", "b58", {"band": (0.95, 0.995), "max_dtr": 30}, [58]),
    ("base_rate_neglect_fav_short", "b66", {"thr": 0.05}, [66]),
    ("overconfidence_narrow_spread", "b64", {"spread_pctile": 0.2, "hi": 0.85, "lo": 0.15}, [64]),
]

ALLCAT_VARIANTS = [
    ("allcat_round_anchor_fade", "ac_round", {"grid": 0.05, "band": 0.006}, [35, 530]),
    ("allcat_cpt_near_certainty", "ac_cpt_hi", {"band": (0.90, 0.98)}, [47, 536]),
    ("allcat_cpt_deep_longshot_short", "ac_cpt_lo", {"band": (0.02, 0.08)}, [47, 538]),
    ("allcat_cpt_mid_placebo", "ac_cpt_mid", {"band": (0.40, 0.50)}, [48]),
    ("allcat_salience_longshot_fade", "ac_salience", {"ls_max": 0.25, "vol_pctile": 0.9}, [54, 55, 538]),
]

# Registry ids that need data NOT on-hand for the discovery panel clusters.
COVERAGE_GAPS = {
    40: "intraday onchain per-fill VWAP not joined to discovery panel clusters",
    41: "herding cascade needs onchain per-fill tape keyed to panel clusters",
    42: "informed-run continuation needs per-fill size tape on panel clusters",
    45: "disposition sell-pressure needs onchain per-fill side tape on clusters",
    46: "longshot overhang needs onchain per-fill side tape on clusters",
    50: "partisan calibrated-price feed (party theta) not on-hand",
    51: "needs partisan-media event calendar + features shock join",
    52: "poll-release calendar / poll_implied_price feed not on-hand",
    53: "staleness needs onchain last-fill timestamps on panel clusters",
    54: "google_trends attention feed not on-hand",
    55: "hourly onchain volume burst not on panel clusters (allcat proxy run instead)",
    57: "primary win-streak sequence ordering across states not on-hand",
    59: "first_listed_price / market-age open anchor not in panel",
    62: "national-factor beta + features cross-section join (deferred)",
    63: "GDELT/Trends narrative velocity feed not on-hand",
    65: "quarter-mark approach needs intraday deceleration (deferred)",
    67: "capitulation flush needs onchain final-window volume on clusters",
    69: "fundamentals-implied price + recognition feed not on-hand",
    533: "per-venue partisan-lean prior feed not on-hand",
    534: "FLB-family (favorite/longshot late carry) -> delegated to FL family",
    537: "anchor-to-poll needs fundamentals/poll feed; raw fundamentals known to worsen Brier",
}


def run_one(name, trades, n_clusters_min=1):
    if trades is None or len(trades) == 0:
        return None
    res = score_trades(trades, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)
    ev = res.ev_per_trade_net
    st = cluster_robust_t_p(ev, res.cluster_se, res.n_clusters)
    pl = placebo_leak(trades, ev, res.cluster_se, scored_trades=res.trades)
    return {
        "name": name,
        "n_trades": int(res.n_trades),
        "n_clusters": int(res.n_clusters),
        "net_ev": float(ev),
        "gross_ev": float(res.ev_per_trade_gross),
        "win_rate": float(res.win_rate),
        "mean_fee": float(res.mean_fee),
        "ci_lo": float(res.ev_ci95_lo),
        "ci_hi": float(res.ev_ci95_hi),
        "cluster_se": float(res.cluster_se),
        "t": st["t"], "df": st["df"], "p_two_sided": st["p_two_sided"],
        "placebo_null_mean": pl["null_mean"],
        "placebo_p_one_sided": pl["p_one_sided"],
        "placebo_leak": bool(pl["leak"]),
        "ci_excludes_zero": bool(np.isfinite(res.ev_ci95_lo) and np.isfinite(res.ev_ci95_hi)
                                 and (res.ev_ci95_lo > 0 or res.ev_ci95_hi < 0)),
        "used_intraday": False,
    }


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("loading panel...")
    panel = load_panel_discovery()
    g = build_signals(daily_resample(panel))
    feats = pd.read_parquet(ROOT / "data" / "features_v2.parquet")
    sp = pd.read_parquet(ROOT / "dartboard" / "split_full.parquet")
    disc = set(sp[(sp["source"] == "rmv2") & (sp["split"] == "discovery")]["raw_id"])
    feats = feats[feats["race_key"].isin(disc) & ~feats["is_play_money"].astype(bool)].copy()
    print(f"panel daily rows={len(g)} markets={g['canonical_market_uid'].nunique()} "
          f"clusters={g['race_cluster'].nunique()}")
    print("loading allcat...")
    allcat = load_allcat_discovery()
    print(f"allcat discovery rows={len(allcat)} events={allcat['race_cluster'].nunique()}")

    results = []
    for name, vid, params, regids in PANEL_VARIANTS:
        try:
            if vid == "b64":
                tr = feature_variant("b64", params, feats)
            else:
                tr = variant_trades(vid, params, g)
            row = run_one(name, tr)
            if row is None:
                results.append({"name": name, "registry_ids": regids,
                                "n_clusters": 0, "note": "no trades triggered"})
                print(f"  {name}: NO TRADES")
                continue
            row["registry_ids"] = regids
            row["substrate"] = "daily_panel"
            results.append(row)
            print(f"  {name}: n={row['n_trades']} cl={row['n_clusters']} "
                  f"ev={row['net_ev']:+.4f} p={row['p_two_sided']:.3f} "
                  f"leak={row['placebo_leak']}")
        except Exception as e:
            results.append({"name": name, "registry_ids": regids, "error": str(e)[:200]})
            print(f"  {name}: ERROR {e}")

    for name, vid, params, regids in ALLCAT_VARIANTS:
        try:
            tr = allcat_variant(vid, params, allcat)
            row = run_one(name, tr)
            if row is None:
                results.append({"name": name, "registry_ids": regids,
                                "n_clusters": 0, "note": "no trades triggered"})
                print(f"  {name}: NO TRADES")
                continue
            row["registry_ids"] = regids
            row["substrate"] = "kalshi_allcat"
            results.append(row)
            print(f"  {name}: n={row['n_trades']} cl={row['n_clusters']} "
                  f"ev={row['net_ev']:+.4f} p={row['p_two_sided']:.3f} "
                  f"leak={row['placebo_leak']}")
        except Exception as e:
            results.append({"name": name, "registry_ids": regids, "error": str(e)[:200]})
            print(f"  {name}: ERROR {e}")

    out = {
        "family": "behavioral-other",
        "class_covered": "behavioral (non-favorite-longshot biases)",
        "slippage": SLIPPAGE, "lag_min": LAG_MIN, "n_perm": N_PERM,
        "min_clusters_gate": 20,
        "results": results,
        "coverage_gaps": COVERAGE_GAPS,
    }
    OUT.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {OUT}  ({len([r for r in results if 'net_ev' in r])} scored variants)")
    return out


if __name__ == "__main__":
    main()
