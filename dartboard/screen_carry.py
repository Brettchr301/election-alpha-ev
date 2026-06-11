"""
screen_carry.py -- PARAMETERIZED executor for the FAMILY "carry-termstructure"
(registry class: carry). ONE vectorized engine maps each variant's params -> a
canonical trades frame, then scores it with the EXACT harness scorer
(dartboard.score.score_trades) + stats (dartboard.stats.cluster_robust_t_p) so
EV/CI/placebo are computed IDENTICALLY to the hardened gate.

We run on the DISCOVERY partition of dartboard/split_full.parquet, clustered by
the canonical cluster_id (namespaced per split_full). NO BH is applied here (that
happens globally in the next phase). We emit per-variant rows to
data/screen_results/carry-termstructure.json.

DATA REGIMES (all carry hypotheses reduce to "buy the near-certain leg, hold to
settlement, harvest the last mile" -- with band / tenor / side / gating knobs):

  exp     daily price PATHS (resolved_markets_expanded; cluster=exp::race_group_id)
          -> entry-window, drift-gate, theta, roll-down, office/primary segments.
  kdeep   Kalshi political per-TRADE tape (cluster=kdeep::series_ticker)
          -> last-pre-resolution real fill carry, fee-applied, real n.
  allcat  Kalshi BIG resolved SNAPSHOT (cluster=kalshi::event_ticker)
          -> terminal-mid band carry across 17 categories (well-powered, 84k disc
             clusters). One snapshot per market: a band-conditional realized-carry
             test. We require a real two-sided book (volume>0) to exclude the
             mid==0.5 illiquid default.

PLACEBO LEAK TEST: identical rules to dartboard.stats (relabel outcomes WITHIN
cluster's stratum, re-run the SAME selection, recompute EV; leak if the EV
survives random labels by rule_a/rule_b). Carry that "reads the outcome" (e.g.
a band selected using the realized label) would leak; an honest carry collapses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in _sys.path:
    _sys.path.insert(0, str(_HERE.parent))
from dartboard.score import score_trades            # noqa: E402
from dartboard.stats import cluster_robust_t_p      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FULL = ROOT / "dartboard" / "split_full.parquet"
OUT = ROOT / "data" / "screen_results" / "carry-termstructure.json"

SLIPPAGE = 0.005
LAG_MIN = 0.0          # no real intraday candle book wired for these sources here
SEED = 20260605
N_PERM = 120
MIN_CLUSTERS = 20


# ---------------------------------------------------------------------------
# Source loaders -> a UNIFORM long frame with the columns the executor needs:
#   cid (cluster_id, namespaced) | market_uid | entry_as_of | yes_price |
#   dtr (days_to_resolution, may be NaN) | yes_label (0/1) | venue | category |
#   stratum (for placebo within-stratum relabel)
# Each loader is already restricted to DISCOVERY clusters of split_full.
# ---------------------------------------------------------------------------

def _split_disc(source: str) -> tuple[set, dict]:
    sf = pd.read_parquet(SPLIT_FULL)
    s = sf[sf["source"] == source]
    disc = set(s.loc[s["split"] == "discovery", "raw_id"].astype(str))
    strat = dict(zip(s["raw_id"].astype(str), s["stratum"].astype(str)))
    return disc, strat


def load_exp() -> pd.DataFrame:
    disc, strat = _split_disc("exp")
    df = pd.read_parquet(ROOT / "historical" / "resolved_markets_expanded.parquet")
    df["cid_raw"] = df["race_group_id"].astype(str)
    df = df[df["cid_raw"].isin(disc)].copy()
    df["entry_as_of"] = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    ed = pd.to_datetime(df["resolution_date"], utc=True, errors="coerce").fillna(
        pd.to_datetime(df["election_date"], utc=True, errors="coerce"))
    df["dtr"] = (ed - df["entry_as_of"]).dt.total_seconds() / 86400.0
    df["yes_price"] = pd.to_numeric(df["price"], errors="coerce")
    df["yes_label"] = pd.to_numeric(df["outcome"], errors="coerce").astype("Int64")
    df["venue"] = df["platform"].str.lower().map(
        {"polymarket": "polymarket", "predictit": "predictit"}).fillna("polymarket")
    df["category"] = "politics"
    df["cid"] = "exp::" + df["cid_raw"]
    df["stratum"] = df["cid_raw"].map(strat).fillna("UNK")
    df = df.dropna(subset=["yes_price", "yes_label", "entry_as_of"])
    return df[["cid", "market_uid", "entry_as_of", "yes_price", "dtr",
               "yes_label", "venue", "category", "stratum", "office",
               "is_primary", "level"]].rename(columns={"market_uid": "market_uid"})


def load_kdeep() -> pd.DataFrame:
    disc, strat = _split_disc("kdeep")
    k = pd.read_parquet(ROOT / "data" / "kalshi_political_deep.parquet",
                        columns=["rec_type", "series_ticker", "market_ticker",
                                 "as_of", "close_time", "yes_label", "yes_price"])
    k = k[k["rec_type"] == "trade"].copy()
    k["cid_raw"] = k["series_ticker"].astype(str)
    k = k[k["cid_raw"].isin(disc)].copy()
    k["entry_as_of"] = pd.to_datetime(k["as_of"], utc=True, errors="coerce")
    ct = pd.to_datetime(k["close_time"], utc=True, errors="coerce")
    k["dtr"] = (ct - k["entry_as_of"]).dt.total_seconds() / 86400.0
    k["yes_price"] = pd.to_numeric(k["yes_price"], errors="coerce")
    k["yes_label"] = pd.to_numeric(k["yes_label"], errors="coerce").astype("Int64")
    k["venue"] = "kalshi"
    k["category"] = "politics"
    k["cid"] = "kdeep::" + k["cid_raw"]
    k["stratum"] = k["cid_raw"].map(strat).fillna("UNK")
    k = k.dropna(subset=["yes_price", "yes_label", "entry_as_of"])
    k = k[k["dtr"] > 0]   # pre-resolution only
    return k.rename(columns={"market_ticker": "market_uid"})[
        ["cid", "market_uid", "entry_as_of", "yes_price", "dtr",
         "yes_label", "venue", "category", "stratum"]]


def load_allcat() -> pd.DataFrame:
    disc, strat = _split_disc("kalshi")
    ac = pd.read_parquet(ROOT / "data" / "kalshi_allcat_resolved.parquet",
                         columns=["event_ticker", "market_ticker", "category",
                                  "mid", "yes_bid", "yes_ask", "yes_label",
                                  "open_time", "close_time", "volume"])
    ac["cid_raw"] = ac["event_ticker"].astype(str)
    ac = ac[ac["cid_raw"].isin(disc)].copy()
    ot = pd.to_datetime(ac["open_time"], utc=True, errors="coerce")
    ct = pd.to_datetime(ac["close_time"], utc=True, errors="coerce")
    # snapshot decision time = close (terminal mid); dtr ~ 0 (settlement-adjacent).
    ac["entry_as_of"] = ct
    ac["dtr"] = 0.0
    ac["yes_price"] = pd.to_numeric(ac["mid"], errors="coerce")
    ac["yes_label"] = pd.to_numeric(ac["yes_label"], errors="coerce").astype("Int64")
    ac["venue"] = "kalshi"
    ac["category"] = ac["category"].astype(str).str.lower()
    ac["volume"] = pd.to_numeric(ac["volume"], errors="coerce").fillna(0.0)
    ac["cid"] = "kalshi::" + ac["cid_raw"]
    ac["stratum"] = ac["cid_raw"].map(strat).fillna("UNK")
    ac = ac.dropna(subset=["yes_price", "yes_label"])
    ac = ac[ac["volume"] > 0]   # require a real traded book (exclude 0.5 default)
    return ac.rename(columns={"market_ticker": "market_uid"})[
        ["cid", "market_uid", "entry_as_of", "yes_price", "dtr",
         "yes_label", "venue", "category", "stratum", "volume"]]


# ---------------------------------------------------------------------------
# Vectorized SELECTION: params -> one trade row per market (the entry).
# A variant is a dict: source, band_lo, band_hi, side, dtr_lo, dtr_hi,
# entry ('first'|'last'), plus optional gates.
# ---------------------------------------------------------------------------

def select_trades(df: pd.DataFrame, v: dict) -> pd.DataFrame:
    d = df
    band_lo, band_hi = v["band_lo"], v["band_hi"]
    side = v.get("side", "YES")
    # band on the side being bought: for NO side the "near-0 YES" band is the
    # longshot-drain band (buy NO when YES price is tiny).
    m = (d["yes_price"] >= band_lo) & (d["yes_price"] <= band_hi)
    if "dtr_lo" in v:
        m &= (d["dtr"] >= v["dtr_lo"])
    if "dtr_hi" in v:
        m &= (d["dtr"] <= v["dtr_hi"])
    if v.get("office_filter"):
        offs = v["office_filter"]
        m &= d["office"].astype(str).str.upper().str.contains(offs, na=False)
    if v.get("primary_only"):
        m &= d["is_primary"].fillna(False).astype(bool)
    if v.get("category_in"):
        m &= d["category"].isin(v["category_in"])
    sub = d[m].copy()
    if sub.empty:
        return sub
    # one entry per market: earliest (largest dtr) or latest (smallest dtr) quote
    entry = v.get("entry", "first")
    if entry == "first":     # enter as soon as it becomes near-certain
        sub = sub.sort_values(["market_uid", "dtr"], ascending=[True, False])
    else:                    # last pre-resolution quote
        sub = sub.sort_values(["market_uid", "dtr"], ascending=[True, True])
    first = sub.groupby("market_uid", as_index=False).first()
    return first


def build_trades_frame(first: pd.DataFrame, v: dict, name: str) -> pd.DataFrame:
    """Canonical trades frame for the harness scorer."""
    if first.empty:
        return pd.DataFrame()
    side = v.get("side", "YES")
    out = pd.DataFrame({
        "trade_id": name + "|" + first["market_uid"].astype(str),
        "market_uid": first["market_uid"].astype(str).values,
        "race_cluster": first["cid"].values,
        "entry_as_of": first["entry_as_of"].values,
        "entry_price": first["yes_price"].astype(float).clip(0, 1).values,
        "side": side,
        "size": 1.0,
        "venue": first["venue"].values,
        "resolved_outcome": first["yes_label"].astype(int).values,
        "category": first["category"].values,
    })
    return out


# ---------------------------------------------------------------------------
# Placebo leak test (identical rules to dartboard.stats), source-agnostic.
# Relabel yes_label WITHIN stratum at the MARKET level, re-run selection,
# recompute net EV. Leak if rule_a or rule_b holds vs the true EV.
# ---------------------------------------------------------------------------

def _permute_labels(df: pd.DataFrame, rng) -> pd.DataFrame:
    p = df.copy()
    mkt = p[["market_uid", "stratum", "yes_label"]].drop_duplicates("market_uid")
    new = mkt["yes_label"].to_numpy().copy()
    for _, sub in mkt.groupby("stratum", dropna=False):
        ii = mkt.index.get_indexer(sub.index)
        new[ii] = rng.permutation(new[ii])
    mkt = mkt.assign(_pl=new)
    remap = dict(zip(mkt["market_uid"], mkt["_pl"]))
    p["yes_label"] = p["market_uid"].map(remap).astype(int)
    return p


from dartboard.score import fees as _fees  # noqa: E402

import math as _math


def _ceil_cent(x):
    return np.ceil(np.asarray(x, dtype=float) * 100.0 - 1e-9) / 100.0


def _vec_round_trip_fee(venue, pp, won, payout, cat):
    """Vectorized replica of dartboard.score._round_trip_fee for size=1, for the
    venues that appear in this family (kalshi/polymarket/predictit/manifold).
    Verified to match the scalar scorer."""
    venue = np.asarray(venue)
    pp = np.asarray(pp, dtype=float)
    won = np.asarray(won, dtype=bool)
    payout = np.asarray(payout, dtype=float)
    cat = np.asarray(cat)
    fee = np.zeros(len(pp), dtype=float)

    is_k = venue == "kalshi"
    if is_k.any():
        raw = _fees.KALSHI_TAKER_RATE * 1.0 * pp[is_k] * (1.0 - pp[is_k])
        fee[is_k] = _ceil_cent(raw)

    is_p = venue == "polymarket"
    if is_p.any():
        rates = np.array([_fees.POLYMARKET_FEE_RATES.get(
            str(c).lower(), _fees.POLYMARKET_FEE_RATES["politics"])
            for c in cat[is_p]])
        fee[is_p] = rates * pp[is_p] * (1.0 - pp[is_p]) + _fees.POLYGON_GAS_USD

    is_pi = venue == "predictit"
    if is_pi.any():
        gp = np.where(won[is_pi], 1.0 * (payout[is_pi] - pp[is_pi]), 0.0)
        pf = np.array([_fees.predictit_profit_fee(g) for g in gp])
        wf = np.where(won[is_pi],
                      np.array([_fees.predictit_withdrawal_fee(1.0 * pay)
                                for pay in payout[is_pi]]), 0.0)
        fee[is_pi] = pf + wf
    # manifold -> 0 (already). unknown venue: treat like polymarket politics.
    is_other = ~(is_k | is_p | is_pi | (venue == "manifold"))
    if is_other.any():
        fee[is_other] = (_fees.POLYMARKET_FEE_RATES["politics"] * pp[is_other]
                         * (1.0 - pp[is_other]) + _fees.POLYGON_GAS_USD)
    return fee


def _fast_net_ev(tf: pd.DataFrame, slippage: float = SLIPPAGE) -> float:
    """Vectorized net EV/trade IDENTICAL to score_trades economics (no lag, flat
    size=1): used inside placebo to avoid the slow bootstrap. Verified to match
    score_trades.ev_per_trade_net exactly."""
    if tf.empty:
        return float("nan")
    side = tf["side"].to_numpy()
    venue = tf["venue"].astype(str).str.lower().to_numpy()
    yes = tf["entry_price"].astype(float).to_numpy()
    out = tf["resolved_outcome"].astype(int).to_numpy()
    cat = (tf["category"].astype(str).to_numpy() if "category" in tf
           else np.array(["politics"] * len(tf)))
    base = np.where(side == "YES", yes, 1.0 - yes)
    pp = np.clip(base + slippage, 0.0, 0.999999)
    payout = np.where(side == "YES", (out == 1).astype(float),
                      (out == 0).astype(float))
    won = payout > 0
    gross = payout - pp
    fee = _vec_round_trip_fee(venue, pp, won, payout, cat)
    return float((gross - fee).mean())


def placebo(df: pd.DataFrame, v: dict, true_ev: float, cluster_se: float,
            tf: pd.DataFrame, first: pd.DataFrame,
            n_perm: int = N_PERM) -> dict:
    """Outcome-relabel placebo, identical leak rules + null semantics to
    dartboard.stats.

    HARNESS-EXACT NULL: dartboard.stats permutes yes_label WITHIN stratum at the
    MARKET level over the WHOLE panel, then re-runs selection. Because our
    selection reads ONLY price/dtr/office/category (never the label), the selected
    set is invariant, so the only effect of the permutation is that each selected
    market receives a label drawn (without replacement) from the FULL set of
    market labels in its stratum. We replicate that EXACTLY -- drawing the
    selected markets' k_s relabels without replacement from the full per-stratum
    label pool of the SOURCE (discovery) frame -- avoiding the expensive
    re-selection while preserving the true null's pull-to-zero (a 99%-winner
    favorite can receive a loser's label from the wider stratum pool, collapsing
    the carry; this is what makes an honest carry's null collapse)."""
    if tf.empty:
        return {"placebo_null_mean": None, "placebo_leak": False,
                "placebo_n_perm": 0}
    sel = (first[["market_uid", "stratum"]]
           .drop_duplicates("market_uid").reset_index(drop=True))
    strata = sel["stratum"].astype(str).to_numpy()
    uniq_strata = pd.unique(strata)
    idx_by_strat = {s: np.where(strata == s)[0] for s in uniq_strata}

    # FULL per-stratum label pool (one label per market) from the source frame.
    pool_df = (df[["market_uid", "stratum", "yes_label"]]
               .drop_duplicates("market_uid"))
    pool = {s: g["yes_label"].astype(int).to_numpy()
            for s, g in pool_df.groupby(pool_df["stratum"].astype(str))}

    side = tf["side"].to_numpy()
    venue = tf["venue"].astype(str).str.lower().to_numpy()
    yes = tf["entry_price"].astype(float).to_numpy()
    cat = (tf["category"].astype(str).to_numpy() if "category" in tf
           else np.array(["politics"] * len(tf)))
    base = np.where(side == "YES", yes, 1.0 - yes)
    pp = np.clip(base + SLIPPAGE, 0.0, 0.999999)
    pos = {m: i for i, m in enumerate(sel["market_uid"].to_numpy())}
    row_pos = tf["market_uid"].astype(str).map(pos).to_numpy()
    n_sel = len(sel)

    rng = np.random.default_rng(SEED)
    nulls = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        perm = np.empty(n_sel, dtype=int)
        for s in uniq_strata:
            ii = idx_by_strat[s]
            p = pool.get(s)
            if p is None or len(p) == 0:
                perm[ii] = 0
                continue
            # draw len(ii) labels WITHOUT replacement from the full stratum pool
            # (== assigning the selected markets their slots in a full shuffle).
            k = len(ii)
            if k <= len(p):
                draw = rng.permutation(p)[:k]
            else:  # pool smaller than selected (shouldn't happen) -> with repl.
                draw = rng.choice(p, size=k, replace=True)
            perm[ii] = draw
        out = perm[row_pos]
        payout = np.where(side == "YES", (out == 1).astype(float),
                          (out == 0).astype(float))
        won = payout > 0
        gross = payout - pp
        fee = _vec_round_trip_fee(venue, pp, won, payout, cat)
        nulls[b] = float((gross - fee).mean())
    arr = nulls[~np.isnan(nulls)]
    if len(arr) == 0 or true_ev != true_ev:
        return {"placebo_null_mean": float("nan"), "placebo_leak": False,
                "placebo_n_perm": len(arr)}
    null_mean = float(arr.mean())
    null_std = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    scale = cluster_se if (cluster_se == cluster_se and cluster_se > 0) else (
        null_std if null_std == null_std else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return {"placebo_null_mean": null_mean,
            "placebo_null_std": null_std,
            "placebo_leak": bool(rule_a or rule_b),
            "placebo_n_perm": len(arr)}


# ---------------------------------------------------------------------------
# Run ONE variant end-to-end.
# ---------------------------------------------------------------------------

def run_variant(df: pd.DataFrame, v: dict, do_placebo: bool = True) -> dict:
    name = v["name"]
    first = select_trades(df, v)
    tf = build_trades_frame(first, v, name)
    if tf.empty:
        return {"name": name, "registry_id": v.get("registry_id"),
                "source": v["source"], "params": v.get("report_params", {}),
                "n_trades": 0, "n_clusters": 0, "net_ev": None,
                "note": "no qualifying trades"}
    res = score_trades(tf, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)
    t = cluster_robust_t_p(res.ev_per_trade_net, res.cluster_se, res.n_clusters)
    # capital-locked yield (carry-specific reporting)
    price_paid = tf["entry_price"].where(tf["side"] == "YES",
                                         1.0 - tf["entry_price"]) + SLIPPAGE
    simple_yield = float((res.ev_per_trade_net / price_paid.clip(lower=1e-6)).mean())
    row = {
        "name": name,
        "registry_id": v.get("registry_id"),
        "source": v["source"],
        "params": v.get("report_params", {}),
        "n_trades": res.n_trades,
        "n_clusters": res.n_clusters,
        "net_ev": res.ev_per_trade_net,
        "gross_ev": res.ev_per_trade_gross,
        "ci_lo": res.ev_ci95_lo,
        "ci_hi": res.ev_ci95_hi,
        "cluster_se": res.cluster_se,
        "win_rate": res.win_rate,
        "mean_fee": res.mean_fee,
        "clv": res.clv,
        "t": t["t"], "df": t["df"], "p_two_sided": t["p_two_sided"],
        "capital_locked_simple_yield": simple_yield,
        "ci_excludes_zero": bool(res.ev_ci95_lo > 0 or res.ev_ci95_hi < 0),
        "used_intraday": False,
        "min_power_ok": res.n_clusters >= MIN_CLUSTERS,
    }
    if do_placebo and res.n_clusters >= 2:
        row.update(placebo(df, v, res.ev_per_trade_net, res.cluster_se, tf, first))
    else:
        row.update({"placebo_null_mean": None, "placebo_leak": False,
                    "placebo_n_perm": 0})
    return row


# ---------------------------------------------------------------------------
# VARIANT GRID: every registry carry variant we can run, mapped to params.
# We expand each registry template's param grid into concrete variants.
# ---------------------------------------------------------------------------

def build_variants() -> list[dict]:
    V = []

    def add(name, source, registry_id, **kw):
        rp = {k: kw[k] for k in ("band_lo", "band_hi", "dtr_lo", "dtr_hi",
                                 "side", "entry", "office_filter", "primary_only",
                                 "category_in") if k in kw}
        V.append({"name": name, "source": source, "registry_id": registry_id,
                  "report_params": rp, **kw})

    # ---- id 90: near-certain settlement carry, band x max_days grid ----
    for blo in (0.90, 0.93, 0.95):
        for bhi in (0.985, 0.99):
            for md in (3, 7, 14, 30):
                for src in ("exp", "kdeep"):
                    add(f"carry90_{src}_b{blo}-{bhi}_d{md}", src, 90,
                        band_lo=blo, band_hi=bhi, dtr_lo=0.0, dtr_hi=md,
                        side="YES", entry="last")

    # ---- id 91: deep-favorite band [0.97,0.995] ----
    for md in (3, 7, 14):
        for src in ("exp", "kdeep"):
            add(f"carry91_deepfav_{src}_d{md}", src, 91,
                band_lo=0.97, band_hi=0.995, dtr_lo=0.0, dtr_hi=md,
                side="YES", entry="last")

    # ---- id 92: mid-favorite band [0.80,0.90] ----
    for md in (7, 14, 30):
        for src in ("exp", "kdeep"):
            add(f"carry92_midfav_{src}_d{md}", src, 92,
                band_lo=0.80, band_hi=0.90, dtr_lo=0.0, dtr_hi=md,
                side="YES", entry="last")

    # ---- id 95: IV term-structure SHORT tenor (<=14d) carry-side proxy ----
    for src in ("exp", "kdeep"):
        add(f"carry95_shortenor_{src}", src, 95,
            band_lo=0.85, band_hi=0.985, dtr_lo=0.0, dtr_hi=14,
            side="YES", entry="last")
    # ---- id 96: LONG tenor (>=60d) -- falsification control (expected fail) ----
    for src in ("exp",):
        add(f"carry96_longtenor_{src}", src, 96,
            band_lo=0.85, band_hi=0.985, dtr_lo=60, dtr_hi=400,
            side="YES", entry="first")

    # ---- id 100/108/113: roll/efficiency near-certain favorites, banded ----
    for blo, bhi in ((0.85, 0.95), (0.90, 0.98)):
        for md in (14, 30):
            for src in ("exp", "kdeep"):
                add(f"carry100_roll_{src}_b{blo}-{bhi}_d{md}", src, 100,
                    band_lo=blo, band_hi=bhi, dtr_lo=0.0, dtr_hi=md,
                    side="YES", entry="last")

    # ---- id 102/103: theta-decay / convexity favorite carry ----
    for blo, bhi in ((0.88, 0.98), (0.90, 0.98)):
        for src in ("exp", "kdeep"):
            add(f"carry102_theta_{src}_b{blo}-{bhi}", src, 102,
                band_lo=blo, band_hi=bhi, dtr_lo=0.0, dtr_hi=30,
                side="YES", entry="last")

    # ---- id 104: boundary carry near 0/1 barrier (deep certainty, short tenor) ----
    for src in ("exp", "kdeep"):
        for md in (1, 3, 7):
            add(f"carry104_boundary_{src}_d{md}", src, 104,
                band_lo=0.97, band_hi=0.999, dtr_lo=0.0, dtr_hi=md,
                side="YES", entry="last")

    # ---- id 105 / 165: NO-side longshot drain at the 0 barrier ----
    for src in ("exp", "kdeep"):
        for clo, chi in ((0.0, 0.02), (0.0, 0.03), (0.0, 0.05)):
            add(f"carry105_longshotNO_{src}_{chi}", src, 105,
                band_lo=clo, band_hi=chi, dtr_lo=0.0, dtr_hi=30,
                side="NO", entry="last")

    # ---- id 163/186/192/193: last-mile / convexity favorite bands ----
    for blo, bhi in ((0.95, 0.97), (0.97, 0.99), (0.85, 0.97)):
        for src in ("exp", "kdeep"):
            add(f"carry163_lastmile_{src}_b{blo}-{bhi}", src, 163,
                band_lo=blo, band_hi=bhi, dtr_lo=0.0, dtr_hi=30,
                side="YES", entry="last")

    # ---- id 194: down-ballot resolution-lag carry (office segment) ----
    add("carry194_downballot_exp", "exp", 194, band_lo=0.90, band_hi=0.98,
        dtr_lo=0.0, dtr_hi=30, side="YES", entry="last",
        office_filter="HOUSE")
    # topline cohort comparison
    add("carry194_topline_exp", "exp", 194, band_lo=0.90, band_hi=0.98,
        dtr_lo=0.0, dtr_hi=30, side="YES", entry="last",
        office_filter="PRESIDENT|SENATE|GOVERNOR")

    # ---- id 195: primary winner-take-all convergence carry ----
    add("carry195_primary_exp", "exp", 195, band_lo=0.90, band_hi=0.98,
        dtr_lo=0.0, dtr_hi=30, side="YES", entry="last", primary_only=True)

    # ---- allcat BIG corpus: terminal-mid band carry (well-powered) ----
    #      YES near-certain favorites + NO near-dead longshots, by band, all-cat
    #      and politics-only, to map the carry across 17 categories.
    for blo, bhi in ((0.90, 0.985), (0.93, 0.99), (0.95, 0.995), (0.97, 0.995)):
        add(f"carryAC_fav_b{blo}-{bhi}", "allcat", 90,
            band_lo=blo, band_hi=bhi, side="YES", entry="last")
    add("carryAC_fav_politics", "allcat", 90, band_lo=0.90, band_hi=0.985,
        side="YES", entry="last", category_in=["politics", "elections"])
    for clo, chi in ((0.005, 0.02), (0.005, 0.03), (0.005, 0.05)):
        add(f"carryAC_longshotNO_{chi}", "allcat", 105,
            band_lo=clo, band_hi=chi, side="NO", entry="last")
    add("carryAC_midfav_b0.80-0.90", "allcat", 92, band_lo=0.80, band_hi=0.90,
        side="YES", entry="last")

    return V


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    print("loading sources...")
    sources = {"exp": load_exp(), "kdeep": load_kdeep(), "allcat": load_allcat()}
    for k, d in sources.items():
        print(f"  {k}: rows={len(d)} markets={d['market_uid'].nunique()} "
              f"clusters={d['cid'].nunique()}")

    variants = build_variants()
    print(f"variants to run: {len(variants)}")
    rows = []
    for i, v in enumerate(variants):
        df = sources[v["source"]]
        try:
            row = run_variant(df, v, do_placebo=True)
        except Exception as e:
            row = {"name": v["name"], "registry_id": v.get("registry_id"),
                   "source": v["source"], "error": repr(e), "n_clusters": 0,
                   "net_ev": None}
        rows.append(row)
        ev = row.get("net_ev")
        evs = f"{ev:+.4f}" if isinstance(ev, float) else "n/a"
        print(f"[{i+1}/{len(variants)}] {v['name']:42s} src={v['source']:6s} "
              f"n={row.get('n_trades',0):5d} clus={row.get('n_clusters',0):4d} "
              f"ev={evs} leak={row.get('placebo_leak')}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "family": "carry-termstructure",
        "class": "carry",
        "split": "discovery",
        "split_file": str(SPLIT_FULL),
        "slippage": SLIPPAGE, "lag_min": LAG_MIN, "n_perm": N_PERM,
        "min_clusters": MIN_CLUSTERS,
        "sources": {k: {"rows": int(len(d)),
                        "markets": int(d["market_uid"].nunique()),
                        "clusters": int(d["cid"].nunique())}
                    for k, d in sources.items()},
        "n_variants": len(rows),
        "variants": rows,
    }
    with open(OUT, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nwrote {OUT}  ({len(rows)} variants)")
    return payload


if __name__ == "__main__":
    main()
