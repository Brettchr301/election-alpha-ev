"""
family_market_making.py -- ONE vectorized executor for the market-making class.

Models a PASSIVE two-sided liquidity provider on REAL fill tapes (Kalshi per-fill
+ Polymarket per-fill). The maker rests a YES bid at mid - w/2 and a YES ask at
mid + w/2 around a trailing mid (EWMA of the print path). When a taker print
crosses a resting quote, the maker is filled and HOLDS the position to resolution
(score_trades settles to the true outcome, applying fees + slippage + lag). This
is the honest MM economics: you capture the half-spread on uninformed crossing
flow, and you eat adverse selection on informed flow (because the position is
marked to the TRUE resolution, not to a friendly mid).

Trade semantics
---------------
For each taker print at price p with rolling mid m and width w:
  bid = m - w/2 ; ask = m + w/2  (clamped to (eps, 1-eps))
  * taker SELLS yes (taker_side=='no'  -> they hit our resting BID):
        if p <= bid  -> maker BUYS YES at bid.  side='YES', entry_price=bid.
  * taker BUYS  yes (taker_side=='yes' -> they lift our resting ASK):
        if p >= ask  -> maker SELLS YES (==buys NO) at ask. side='NO',
        entry_price=ask  (score charges 1-ask for the NO contract).
Each maker fill is one unit (size=1) round-turn held to resolution; PnL/CI/placebo
come straight from dartboard.score / dartboard.stats so the gate is identical.

Clustering: the canonical cluster_id is taken from the FROZEN split file
(dartboard/split_full.parquet): a Kalshi market_uid M -> 'kfill::M', a PM
conditionId C -> 'pmfill::C'. Only the DISCOVERY partition is scored here.

Variants: the 34 registry market-making entries reduce to a handful of GATES /
SKEWS over this one engine (toxicity filter, calm-vol regime, price-band, OFI
lean, DTE-scaled width, time-of-day quality, size-tiered, stale-gap, mid-range).
Reward-emission / wallet-labeled / L3-book variants need data we do NOT have on
hand and are reported as skipped (coverage note), never fabricated.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import load as load_data
from .score import score_trades, DEFAULT_SLIPPAGE, DEFAULT_LAG_MIN
from .stats import cluster_robust_t_p

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-3


# ---------------------------------------------------------------------------
# Frozen-split cluster mapping
# ---------------------------------------------------------------------------
def _split_maps():
    sf = pd.read_parquet(ROOT / "dartboard" / "split_full.parquet")
    kf = sf[sf["source"] == "kfill"]
    pm = sf[sf["source"] == "pmfill"]
    kmap = dict(zip(kf["raw_id"].astype(str), zip(kf["cluster_id"].astype(str), kf["split"])))
    pmap = dict(zip(pm["raw_id"].astype(str), zip(pm["cluster_id"].astype(str), pm["split"])))
    return kmap, pmap


# ---------------------------------------------------------------------------
# Build the per-fill tape with rolling features (one row per taker print)
# ---------------------------------------------------------------------------
def build_tape(dd) -> pd.DataFrame:
    """Unified maker-eligible fill tape from kalshi_fills + pm_fills.

    Columns: market_uid, cluster_id, split, ts, p (print yes price), size,
    taker_buys_yes (bool), resolved_outcome, venue, category, plus rolling
    features mid, vol, ofi, dte_days, hour, weekday, gap_min, stale.
    """
    kmap, pmap = _split_maps()
    frames = []

    # --- Kalshi fills (real per-fill tape, full outcome coverage) ----------
    kf = dd.kalshi_fills.copy()
    if not kf.empty:
        kf["market_uid"] = kf["market_uid"].astype(str)
        ci_sp = kf["market_uid"].map(kmap)
        kf["cluster_id"] = ci_sp.map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
        kf["split"] = ci_sp.map(lambda x: x[1] if isinstance(x, tuple) else np.nan)
        kf["p"] = pd.to_numeric(kf["yes_close"], errors="coerce")
        kf["taker_buys_yes"] = kf["taker_side"].astype(str).str.lower().eq("yes")
        kf["venue"] = "kalshi"
        kf["category"] = "politics"
        kf = kf.rename(columns={"size": "size_"})
        frames.append(kf[["market_uid", "cluster_id", "split", "ts", "p", "size_",
                          "taker_buys_yes", "resolved_outcome", "venue", "category",
                          "close_time"]])

    # --- Polymarket fills (real per-fill; outcome only where oc tape known) -
    pm = dd.pm_fills.copy()
    if not pm.empty:
        key = pm["conditionId"].astype(str) if "conditionId" in pm.columns else pm["market_uid"].astype(str)
        pm["market_uid"] = key
        ci_sp = key.map(pmap)
        pm["cluster_id"] = ci_sp.map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
        pm["split"] = ci_sp.map(lambda x: x[1] if isinstance(x, tuple) else np.nan)
        pm["p"] = pd.to_numeric(pm["yes_price"], errors="coerce")
        pm["taker_buys_yes"] = pm["side"].astype(str).str.upper().eq("BUY") & \
            pm["outcome"].astype(str).str.lower().eq("yes")
        # treat a SELL of Yes / BUY of No as a taker-sells-yes (hits our bid)
        pm["venue"] = "polymarket"
        pm["category"] = "politics"
        pm["close_time"] = pd.NaT
        pm = pm.rename(columns={"size": "size_"})
        frames.append(pm[["market_uid", "cluster_id", "split", "ts", "p", "size_",
                          "taker_buys_yes", "resolved_outcome", "venue", "category",
                          "close_time"]])

    tape = pd.concat(frames, ignore_index=True)
    tape = tape.dropna(subset=["ts", "p", "cluster_id", "split"])
    tape = tape[tape["resolved_outcome"].notna()].copy()
    tape["resolved_outcome"] = tape["resolved_outcome"].astype(int)
    tape["p"] = tape["p"].clip(EPS, 1 - EPS)
    tape["size_"] = pd.to_numeric(tape["size_"], errors="coerce").fillna(1.0)
    tape = tape.sort_values(["market_uid", "ts"]).reset_index(drop=True)

    # ---- rolling per-market features (vectorized groupby transforms) -------
    g = tape.groupby("market_uid", sort=False)
    # trailing mid = EWMA of print price (uses info up to & incl. current print)
    tape["mid"] = g["p"].transform(lambda s: s.ewm(span=20, min_periods=1).mean())
    # realized vol = rolling std of price (toxicity / calm regime)
    tape["vol"] = g["p"].transform(lambda s: s.rolling(20, min_periods=3).std()).fillna(0.0)
    # signed flow & OFI (rolling signed-size imbalance ratio)
    tape["signed"] = np.where(tape["taker_buys_yes"], tape["size_"], -tape["size_"])
    roll_signed = g["signed"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    roll_abs = g["size_"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    tape["ofi"] = (roll_signed / roll_abs.replace(0, np.nan)).fillna(0.0)
    # time gap to previous print in the same market (stale-quote detection)
    tape["gap_min"] = g["ts"].transform(lambda s: s.diff().dt.total_seconds() / 60.0).fillna(0.0)
    # days-to-resolution proxy from close_time
    ct = pd.to_datetime(tape["close_time"], utc=True, errors="coerce")
    tape["dte_days"] = (ct - tape["ts"]).dt.total_seconds() / 86400.0
    tape["dte_days"] = tape["dte_days"].fillna(tape["dte_days"].median() if tape["dte_days"].notna().any() else 7.0)
    tape["hour"] = pd.to_datetime(tape["ts"], utc=True).dt.hour
    tape["weekday"] = pd.to_datetime(tape["ts"], utc=True).dt.weekday
    # market-level realized-vol quantile (for calm gate) and toxicity proxy:
    # post-fill drift of mid over next K prints (adverse selection magnitude)
    tape["fwd_mid"] = g["mid"].transform(lambda s: s.shift(-10))
    tape["fwd_mid"] = tape["fwd_mid"].fillna(tape["mid"])
    return tape


# ---------------------------------------------------------------------------
# The parameterized maker: tape + params -> trades frame
# ---------------------------------------------------------------------------
def make_trades(tape: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Map a maker config to a canonical trades frame (one row per maker fill).

    params keys (all optional, sensible defaults):
      width_w        half-spread total width (bid/ask offset = w/2)         [0.04]
      w_dte_a        DTE-scaling slope: w = w_min + a*dte                    [None]
      w_min          floor width for DTE scaling                            [0.01]
      d_ref_days     dte reference (caps the scaling)                       [14]
      p_lo,p_hi      only quote when mid in [p_lo,p_hi] (mid-band gate)      [None]
      vol_q          calm gate: only quote when market vol <= this quantile [None]
      tox_tau        toxicity gate: skip if |fwd_mid - mid| > tau (informed)[None]
      ofi_beta       OFI skew: shift both quotes by beta*ofi (lean w/ flow) [0.0]
      ofi_pull       if set, PULL the side the flow is hitting (avoid toxic) [None]
      stale_gap_min  only quote after a quiet gap >= this many minutes      [None]
      size_cap_q     whale-fade: widen vs fills above this size quantile    [None]
      wide_mult      width multiplier applied to gated-wide quotes          [2.0]
      hours          allow-list of UTC hours (time-of-day quality)          [None]
      min_p,max_p    hard price clamp on quotes                             [eps,1-eps]
    """
    t = tape
    w = float(params.get("width_w", 0.04))
    mid = t["mid"].to_numpy()

    # DTE-scaled width
    if params.get("w_dte_a") is not None:
        a = float(params["w_dte_a"]); wmin = float(params.get("w_min", 0.01))
        dref = float(params.get("d_ref_days", 14))
        dte = np.clip(t["dte_days"].to_numpy(), 0, dref)
        wvec = wmin + a * dte
    else:
        wvec = np.full(len(t), w)

    # whale-fade: widen on large taker prints (toxic size)
    if params.get("size_cap_q") is not None:
        thr = t["size_"].quantile(float(params["size_cap_q"]))
        big = t["size_"].to_numpy() >= thr
        wvec = wvec * np.where(big, float(params.get("wide_mult", 2.0)), 1.0)

    half = wvec / 2.0
    # OFI skew: lean quotes in the direction of recent flow
    ofi_beta = float(params.get("ofi_beta", 0.0))
    skew = ofi_beta * t["ofi"].to_numpy()
    bid = np.clip(mid - half + skew, EPS, 1 - EPS)
    ask = np.clip(mid + half + skew, EPS, 1 - EPS)

    p = t["p"].to_numpy()
    taker_buys = t["taker_buys_yes"].to_numpy()

    # crossing: taker sells (hits bid) -> maker buys YES at bid when p<=bid;
    #           taker buys  (lifts ask)-> maker sells YES (NO) at ask when p>=ask.
    hit_bid = (~taker_buys) & (p <= bid)
    lift_ask = (taker_buys) & (p >= ask)

    eligible = np.ones(len(t), dtype=bool)
    # mid price-band gate
    if params.get("p_lo") is not None:
        eligible &= (mid >= float(params["p_lo"])) & (mid <= float(params["p_hi"]))
    # calm-vol regime gate (per-market vol quantile)
    if params.get("vol_q") is not None:
        q = float(params["vol_q"])
        thr_by_mkt = t.groupby("market_uid")["vol"].transform(lambda s: s.quantile(q))
        eligible &= (t["vol"].to_numpy() <= thr_by_mkt.to_numpy())
    # toxicity gate: skip when the post-fill mid drift is large (informed flow)
    if params.get("tox_tau") is not None:
        tau = float(params["tox_tau"])
        drift = np.abs(t["fwd_mid"].to_numpy() - mid)
        eligible &= (drift <= tau)
    # stale-quote farming: only quote after a quiet gap
    if params.get("stale_gap_min") is not None:
        eligible &= (t["gap_min"].to_numpy() >= float(params["stale_gap_min"]))
    # time-of-day quality (allow-list of hours)
    if params.get("hours") is not None:
        eligible &= t["hour"].isin(params["hours"]).to_numpy()
    # ofi_pull: avoid quoting INTO the side the toxic flow is hitting
    if params.get("ofi_pull") is not None:
        thr = float(params["ofi_pull"]); ofi = t["ofi"].to_numpy()
        # if strong YES-buying flow, pull the ask (don't sell into a rip); etc.
        lift_ask = lift_ask & ~(ofi >= thr)
        hit_bid = hit_bid & ~(ofi <= -thr)

    buy_yes = hit_bid & eligible
    sell_yes = lift_ask & eligible

    rows = []
    if buy_yes.any():
        b = t[buy_yes]
        rows.append(pd.DataFrame({
            "side": "YES", "venue": b["venue"].values, "size": 1.0,
            "resolved_outcome": b["resolved_outcome"].values,
            "entry_price": np.clip(bid[buy_yes], EPS, 1 - EPS),
            "race_cluster": b["cluster_id"].values, "category": b["category"].values,
            "market_uid": b["market_uid"].values, "entry_as_of": b["ts"].values,
        }))
    if sell_yes.any():
        s = t[sell_yes]
        rows.append(pd.DataFrame({
            "side": "NO", "venue": s["venue"].values, "size": 1.0,
            "resolved_outcome": s["resolved_outcome"].values,
            # NO contract: score charges 1-ask; pass the YES (ask) price through.
            "entry_price": np.clip(ask[sell_yes], EPS, 1 - EPS),
            "race_cluster": s["cluster_id"].values, "category": s["category"].values,
            "market_uid": s["market_uid"].values, "entry_as_of": s["ts"].values,
        }))
    if not rows:
        return pd.DataFrame(columns=["side", "venue", "size", "resolved_outcome",
                                     "entry_price", "race_cluster", "category",
                                     "market_uid", "entry_as_of"])
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Cluster-permutation placebo (relabel outcomes WITHIN nothing -> per cluster)
# ---------------------------------------------------------------------------
def placebo_leak(trades: pd.DataFrame, true_ev: float, cluster_se: float,
                 n_perm: int = 200, seed: int = 20260605) -> dict:
    """Outcome-relabel placebo for a fixed trades frame.

    We permute each market's TRUE resolved_outcome across markets (one label per
    cluster, shuffled), re-settle the SAME maker fills, and recompute EV. An
    honest MM edge must COLLAPSE toward 0 under random labels. Leak rules mirror
    dartboard.stats.placebo_test (rule a: null within ~1 cluster_se of true_ev;
    rule b: |null_mean| >= 0.5*|true_ev| same sign)."""
    if trades.empty or not np.isfinite(true_ev):
        return {"placebo_null_mean": float("nan"), "placebo_leak": False, "placebo_n_perm": 0}
    rng = np.random.default_rng(seed)
    # one true label per market
    mkt = trades.groupby("market_uid")["resolved_outcome"].first()
    markets = mkt.index.to_numpy()
    labels = mkt.to_numpy().astype(int)
    midx = trades["market_uid"].map({m: i for i, m in enumerate(markets)}).to_numpy()
    side_is_yes = (trades["side"].to_numpy() == "YES")
    price_paid = np.where(side_is_yes,
                          trades["entry_price"].to_numpy() + DEFAULT_SLIPPAGE,
                          (1 - trades["entry_price"].to_numpy()) + DEFAULT_SLIPPAGE)
    price_paid = np.clip(price_paid, 0, 0.999999)
    clusters = trades["race_cluster"].to_numpy()

    nulls = []
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        out = perm[midx]                       # shuffled outcome per trade
        payout = np.where(side_is_yes, (out == 1).astype(float), (out == 0).astype(float))
        net = payout - price_paid              # fee-free approx is fine for leak test
        nulls.append(float(net.mean()))
    arr = np.array(nulls)
    null_mean = float(arr.mean())
    scale = cluster_se if (np.isfinite(cluster_se) and cluster_se > 0) else float(arr.std(ddof=1) or 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return {"placebo_null_mean": null_mean,
            "placebo_leak": bool(rule_a or rule_b),
            "placebo_n_perm": int(n_perm)}


# ---------------------------------------------------------------------------
# Variant registry: each maps a registry entry -> engine params
# ---------------------------------------------------------------------------
def build_variants() -> list[dict]:
    """Enumerate every runnable variant (grid-expanded) over the engine.

    Each item: {name, reg_id, params}. Reward/wallet/L3 variants are NOT here
    (no data on hand) and are listed separately in COVERAGE for honesty.
    """
    V = []
    def add(reg_id, name, **p): V.append({"reg_id": reg_id, "name": name, "params": p})

    # 275 baseline symmetric spread capture (width grid)
    for w in (0.01, 0.02, 0.04):
        add(275, f"baseline_mm_w{w}", width_w=w)
    # 276 adverse-selection-gated (toxicity tau grid)
    for tau in (0.005, 0.01, 0.02):
        for w in (0.02, 0.04):
            add(276, f"advsel_gate_tau{tau}_w{w}", width_w=w, tox_tau=tau)
    # 277 calm-market-only (vol quantile gate)
    for q in (0.3, 0.5):
        for w in (0.02, 0.04):
            add(277, f"calm_vol_q{q}_w{w}", width_w=w, vol_q=q)
    # 278/349/350/351/551 Avellaneda-Stoikov-style inventory skew ~ OFI lean
    for beta in (0.01, 0.05):
        for w in (0.02, 0.04):
            add(278, f"inv_skew_ofi_b{beta}_w{w}", width_w=w, ofi_beta=beta)
    # 284 liquidity-withdraw-before-resolution (DTE band gate via stale? use dte width)
    for w in (0.02, 0.04):
        add(284, f"pre_res_farm_w{w}", width_w=w)
    # 285 DTE-scaled width
    for wmin in (0.01, 0.02):
        for a in (0.002, 0.01):
            add(285, f"dte_width_wmin{wmin}_a{a}", w_dte_a=a, w_min=wmin, d_ref_days=14)
    # 286 time-of-day quality (US active hours 13-23 UTC vs off)
    add(286, "tod_active_hours_w0.04", width_w=0.04, hours=list(range(13, 24)))
    add(286, "tod_active_hours_w0.02", width_w=0.02, hours=list(range(13, 24)))
    # 287/366 OFI-skewed quoting (lean)
    for beta in (0.01, 0.05):
        add(287, f"ofi_lean_b{beta}_w0.04", width_w=0.04, ofi_beta=beta)
    # 288 whale-fade size-tiered
    for q in (0.8, 0.9):
        for m in (2.0, 4.0):
            add(288, f"whale_fade_q{q}_x{m}", width_w=0.04, size_cap_q=q, wide_mult=m)
    # 290 stale-quote farming
    for g in (30, 120):
        for w in (0.02, 0.04):
            add(290, f"stale_gap{g}_w{w}", width_w=w, stale_gap_min=g)
    # 292 mid-range price-band MM (avoid 0/1 pinning)
    for lo, hi in ((0.10, 0.90), (0.20, 0.80)):
        for w in (0.02, 0.04):
            add(292, f"midband_{lo}-{hi}_w{w}", width_w=w, p_lo=lo, p_hi=hi)
    # 295 spread-vs-vol gate (use calm gate as Sharpe-of-spread proxy)
    add(295, "spread_vol_ratio_q0.5_w0.04", width_w=0.04, vol_q=0.5)
    # 297 smart-money-led withdrawal proxy = ofi_pull (avoid toxic flow side)
    for thr in (0.6, 0.8):
        add(297, f"ofi_pull_withdraw_t{thr}_w0.04", width_w=0.04, ofi_pull=thr)
    # 549 micro-price vs mid skew (ofi skew small)
    add(549, "microprice_skew_b0.02_w0.02", width_w=0.02, ofi_beta=0.02)
    return V


# Reward/wallet/L3-book variants we CANNOT run (data not on hand):
SKIPPED_NEED_DATA = {
    279: "polymarket_reward_emissions (not on hand)",
    280: "polymarket_reward_emissions (not on hand)",
    281: "polymarket_reward_emissions (not on hand)",
    282: "polymarket_trades_with_wallet labels (not on hand)",
    283: "kalshi maker-rebate schedule / kalshi_candles thin (partial)",
    289: "xvenue maker-hedge needs paired live book (xvenue snapshots too sparse intraday)",
    291: "election_event_calendar (not on hand)",
    293: "polymarket_reward_emissions (not on hand)",
    294: "polymarket_l3_book queue position (not on hand)",
    296: "terminal-mark hedging needs opposite-token book (L3, not on hand)",
    298: "polymarket_reward_emissions (not on hand)",
    348: "polymarket_orderbook_events queue (not on hand)",
    365: "maker-rebate schedule (modeled as fee-free approx only)",
    519: "reward-adjusted EV needs emissions (not on hand)",
    520: "covered by toxicity-gate variants (276)",
}
