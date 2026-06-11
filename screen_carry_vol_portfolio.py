"""
screen_carry_vol_portfolio.py -- FAMILY = "carry-vol-portfolio"
Registry class: portfolio + ensemble (single-signal-testable variants only).

ONE vectorized engine maps each variant's params -> a canonical trades frame,
then scores it with dartboard.score.score_trades + dartboard.stats so EV/CI/
placebo/t-p are computed IDENTICALLY to the hardened harness.

UNIVERSE: historical/resolved_markets_expanded.parquet (daily price panel,
24,674 markets, 3,821 race_group_id clusters, real-money predictit+polymarket).
SPLIT: dartboard/split_full.parquet, source=='exp', cluster_id = exp::<race_group_id>,
DISCOVERY partition only. Cluster = race_group_id (the independent unit).

CAUSALITY: each market contributes at most ONE trade, taken at a decision quote
located K positions before the market's LAST quote (so the signal uses only quotes
up to/including the decision; the future quotes after it are never read by the
signal). Entry price = price at the decision quote. Held to resolution.

WHY single-signal: pure capital-SIZING overlays (Kelly fraction, vol-target scalar,
CPPI, anti-martingale) do NOT change per-CONTRACT EV (score.py reports PnL per unit
staked, size-invariant for a held-to-resolution binary). They only rescale stakes.
So the EV-moving content of this family is the TRADE-SELECTION logic: which markets
trade and on which SIDE, plus 0/1 GATES (vol-regime gate, horizon bucket, calibration
band, confluence). Those are what we test here. Pure-sizing-only meta-allocators that
need other strategies' live PnL streams are DEFERRED (noted in coverage).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dartboard.score import score_trades                       # noqa: E402
from dartboard.stats import cluster_robust_t_p                 # noqa: E402

EXP_PATH = ROOT / "historical" / "resolved_markets_expanded.parquet"
SPLIT_PATH = ROOT / "dartboard" / "split_full.parquet"
OUT_DIR = ROOT / "data" / "screen_results"
OUT_PATH = OUT_DIR / "carry-vol-portfolio.json"

SLIPPAGE = 0.005
LAG_MIN = 0.0          # daily panel has no intraday tape -> lag re-price is a no-op
N_PLACEBO = 200
SEED = 20260605


# ---------------------------------------------------------------------------
# Load + prepare the per-market causal decision panel ONCE.
# ---------------------------------------------------------------------------

def load_decision_panel() -> pd.DataFrame:
    df = pd.read_parquet(EXP_PATH, columns=[
        "race_group_id", "market_uid", "as_of", "price", "outcome", "platform"])
    sp = pd.read_parquet(SPLIT_PATH)
    amap = dict(zip(sp["cluster_id"], sp["split"]))
    df["cluster_id"] = "exp::" + df["race_group_id"].astype(str)
    df["split"] = df["cluster_id"].map(amap)
    df = df[df["split"] == "discovery"].copy()
    df = df.dropna(subset=["price", "outcome", "as_of"])
    df["price"] = df["price"].astype(float).clip(0.0001, 0.9999)
    df["outcome"] = df["outcome"].astype(int)
    df["venue"] = df["platform"].astype(str).str.lower()
    df = df.sort_values(["market_uid", "as_of"]).reset_index(drop=True)
    return df


def build_market_arrays(df: pd.DataFrame) -> pd.DataFrame:
    """One row per market with the full sorted price path + meta, as numpy arrays.
    Vectorized engine slices these to build each variant's trades."""
    g = df.groupby("market_uid", sort=False)
    rec = g.agg(
        race_group_id=("race_group_id", "first"),
        outcome=("outcome", "first"),
        venue=("venue", "first"),
    ).reset_index()
    paths = g["price"].apply(lambda s: s.to_numpy())
    times = g["as_of"].apply(lambda s: s.to_numpy())
    rec = rec.merge(paths.rename("path").reset_index(), on="market_uid")
    rec = rec.merge(times.rename("times").reset_index(), on="market_uid")
    rec["n"] = rec["path"].apply(len)
    return rec


# ---------------------------------------------------------------------------
# Signal helpers (all causal: computed from path[:decision_idx+1])
# ---------------------------------------------------------------------------

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def theta_recal(p: float, theta: float) -> float:
    """Power-logit recalibration: p* = sigmoid(theta*logit(p))."""
    z = theta * _logit(p)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# The ENGINE: map variant params -> a trades DataFrame (canonical schema).
# Each market contributes <=1 trade at decision_idx = n-1-K_back (causal).
# signal_fn(path_up_to_decision) -> (do_trade: bool, side: 'YES'|'NO').
# ---------------------------------------------------------------------------

def build_trades(markets: pd.DataFrame, signal_fn, k_back: int,
                 min_quotes: int, strat: str) -> pd.DataFrame:
    rows = []
    mu = markets["market_uid"].to_numpy()
    rg = markets["race_group_id"].to_numpy()
    oc = markets["outcome"].to_numpy()
    ve = markets["venue"].to_numpy()
    paths = markets["path"].to_numpy()
    times = markets["times"].to_numpy()
    ns = markets["n"].to_numpy()
    for i in range(len(markets)):
        n = ns[i]
        if n < min_quotes:
            continue
        d = n - 1 - k_back
        if d < 1:          # need >=2 points up to decision for a return/window
            continue
        hist = paths[i][:d + 1]
        res = signal_fn(hist)
        if res is None:
            continue
        side = res
        rows.append((mu[i], rg[i], times[i][d], float(paths[i][d]),
                     side, ve[i], int(oc[i])))
    if not rows:
        return pd.DataFrame(columns=[
            "trade_id", "market_uid", "race_cluster", "entry_as_of",
            "entry_price", "side", "size", "venue", "resolved_outcome"])
    t = pd.DataFrame(rows, columns=[
        "market_uid", "race_cluster", "entry_as_of", "entry_price",
        "side", "venue", "resolved_outcome"])
    t["size"] = 1.0
    t["trade_id"] = strat + "_" + t["market_uid"].astype(str)
    return t[["trade_id", "market_uid", "race_cluster", "entry_as_of",
              "entry_price", "side", "size", "venue", "resolved_outcome"]]


# ---------------------------------------------------------------------------
# Signal-rule factories (return a signal_fn closure for the engine).
# All return None (no trade) or 'YES'/'NO'.
# ---------------------------------------------------------------------------

def sig_tsmom(Lb: int, thr_logit: float):
    """Time-series momentum: sign of logit-change over the last Lb steps."""
    def f(hist):
        if len(hist) < Lb + 1:
            return None
        mom = _logit(hist[-1]) - _logit(hist[-1 - Lb])
        if abs(mom) < thr_logit:
            return None
        return "YES" if mom > 0 else "NO"
    return f


def sig_reversion(Lw: int, band: float):
    """Mean-reversion: deviation of logit(p) from its SMA over Lw; fade extremes.
    Trade AGAINST the deviation when |z| > band (overextended)."""
    def f(hist):
        if len(hist) < Lw + 1:
            return None
        lg = _logit(hist[-Lw:])
        dev = _logit(hist[-1]) - lg.mean()
        sd = lg.std(ddof=1)
        if sd <= 0:
            return None
        z = dev / sd
        if abs(z) < band:
            return None
        # overextended UP -> fade -> bet NO; overextended DOWN -> bet YES
        return "NO" if z > 0 else "YES"
    return f


def sig_two_speed(Ls: int, Lw: int, thr_logit: float, band: float):
    """momentum_then_reversion: momentum direction when within band, flip to
    reversion when |slow_dev| exceeds outer band."""
    mom_f = sig_tsmom(Ls, thr_logit)
    rev_f = sig_reversion(Lw, band)

    def f(hist):
        if len(hist) < Lw + 1:
            return None
        lg = _logit(hist[-Lw:])
        sd = lg.std(ddof=1)
        if sd <= 0:
            return None
        z = (_logit(hist[-1]) - lg.mean()) / sd
        if abs(z) >= band:
            return rev_f(hist)        # overextended -> reversion
        return mom_f(hist)            # trending region -> momentum
    return f


def sig_trend_regime(ER_win: int, t_hi: float, t_lo: float, Lb: int,
                     thr_logit: float, Lw: int, band: float):
    """trend_strength_regime_switch: efficiency ratio ER = |net move| /
    sum(|step move|). ER>=t_hi -> momentum (breakout); ER<=t_lo -> reversion;
    else flat."""
    mom_f = sig_tsmom(Lb, thr_logit)
    rev_f = sig_reversion(Lw, band)

    def f(hist):
        if len(hist) < ER_win + 1:
            return None
        lg = _logit(hist[-(ER_win + 1):])
        steps = np.abs(np.diff(lg))
        denom = steps.sum()
        if denom <= 0:
            return None
        er = abs(lg[-1] - lg[0]) / denom
        if er >= t_hi:
            return mom_f(hist)
        if er <= t_lo:
            return rev_f(hist)
        return None
    return f


def sig_carry(price_lo: float, price_hi: float, side_extreme: bool):
    """Carry = hold a stable favorite/longshot to resolution. side_extreme:
    True -> trade the side the price favors (buy YES if p>=hi, buy NO if p<=lo)
    == 'fade-the-longshot / ride-the-favorite' carry. This is the canonical carry
    sleeve that the portfolio/sizing variants wrap."""
    def f(hist):
        p = hist[-1]
        if p >= price_hi:
            return "YES"
        if p <= price_lo:
            return "NO"
        return None
    return f


def sig_carry_gated(price_lo, price_hi, vol_win, vol_pctile_thr, vol_ref):
    """vol-regime gate (379): carry only when the market's recent realized
    logit-vol is BELOW a discovery-global threshold (calm regime)."""
    base = sig_carry(price_lo, price_hi, True)

    def f(hist):
        s = base(hist)
        if s is None:
            return None
        if len(hist) < vol_win + 1:
            return None
        lg = _logit(hist[-(vol_win + 1):])
        v = np.abs(np.diff(lg)).mean()
        if v > vol_ref:           # too volatile -> gate off
            return None
        return s
    return f


def sig_calib_band(theta: float, band: float):
    """calibration-aware sizing / trade-the-gap (389): recalibrate the current
    price via power-logit theta; trade toward the calibrated prob when the gap
    |p* - p| > band. Side = sign(p* - p)."""
    def f(hist):
        p = float(hist[-1])
        pc = theta_recal(p, theta)
        gap = pc - p
        if abs(gap) < band:
            return None
        return "YES" if gap > 0 else "NO"
    return f


# global vol reference computed on discovery (set at runtime)
_VOL_REF = {}


def compute_vol_ref(markets: pd.DataFrame, vol_win: int, pctile: float) -> float:
    vs = []
    for hist, n in zip(markets["path"], markets["n"]):
        if n < vol_win + 1:
            continue
        lg = _logit(hist[-(vol_win + 1):])
        vs.append(np.abs(np.diff(lg)).mean())
    if not vs:
        return float("inf")
    return float(np.percentile(vs, pctile))


# ---------------------------------------------------------------------------
# Placebo leak detector (IDENTICAL logic to dartboard.stats): relabel outcomes
# within cluster, re-run the SAME signal/engine, flag leak by rules (a)/(b).
# ---------------------------------------------------------------------------

def _fast_net_ev(side_is_yes: np.ndarray, entry: np.ndarray, venue: np.ndarray,
                 outcome: np.ndarray) -> np.ndarray:
    """Vectorized per-trade NET PnL per contract IDENTICAL to score.py's economics
    for the daily-panel venues here (polymarket/predictit, size=1, held to
    resolution, lag_min=0). Used ONLY inside the placebo loop for speed; the REAL
    EV/CI always come from dartboard.score.score_trades.

      price_paid = (entry if YES else 1-entry) + SLIPPAGE, clipped [0,0.999999]
      payout     = 1 if chosen side won else 0
      gross      = payout - price_paid
      fee        : polymarket -> fees.per_trade_cost(taker,politics); predictit ->
                   10% profit + 5% withdrawal on a win (size=1).
    """
    base = np.where(side_is_yes, entry, 1.0 - entry)
    price_paid = np.clip(base + SLIPPAGE, 0.0, 0.999999)
    won = np.where(side_is_yes, outcome == 1, outcome == 0)
    payout = won.astype(float)
    gross = payout - price_paid
    # fees per contract (size=1)
    fee = np.zeros_like(gross)
    is_pm = venue == "polymarket"
    if is_pm.any():
        fee[is_pm] = np.array([
            _PM_FEE(pp) for pp in price_paid[is_pm]])
    is_pi = venue == "predictit"
    if is_pi.any():
        gp = np.where(won[is_pi], payout[is_pi] - price_paid[is_pi], 0.0)
        pf = 0.10 * np.maximum(gp, 0.0)
        wf = np.where(won[is_pi], 0.05 * payout[is_pi], 0.0)
        fee[is_pi] = pf + wf
    return gross - fee


from dartboard.score import fees as _FEES                       # noqa: E402
_PM_FEE_CACHE = {}


def _PM_FEE(price_paid: float) -> float:
    k = round(price_paid, 5)
    v = _PM_FEE_CACHE.get(k)
    if v is None:
        v = _FEES.per_trade_cost("polymarket", k, 1.0, role="taker",
                                 category="politics", include_gas=True)
        _PM_FEE_CACHE[k] = v
    return v


def run_placebo_on_trades(t: pd.DataFrame, true_ev, cluster_se,
                          n_perm=N_PLACEBO, seed=SEED):
    """FAST placebo: the signal selects trades INDEPENDENTLY of labels, so we keep
    the fixed trade frame `t` and only permute resolved_outcome WITHIN race_cluster,
    re-computing net EV vectorized. Leak rules are IDENTICAL to dartboard.stats."""
    if not np.isfinite(true_ev) or t.empty:
        return float("nan"), False
    rng = np.random.default_rng(seed)
    side_is_yes = (t["side"].to_numpy() == "YES")
    entry = t["entry_price"].to_numpy(dtype=float)
    venue = t["venue"].to_numpy().astype(str)
    outcome = t["resolved_outcome"].to_numpy().astype(int)
    clusters = t["race_cluster"].to_numpy()
    grp_idx = {g: np.where(clusters == g)[0]
               for g in pd.unique(clusters)}
    nulls = []
    for _ in range(n_perm):
        perm = outcome.copy()
        for g, idx in grp_idx.items():
            if len(idx) > 1:
                perm[idx] = rng.permutation(perm[idx])
        ev = _fast_net_ev(side_is_yes, entry, venue, perm).mean()
        nulls.append(ev)
    arr = np.array([x for x in nulls if np.isfinite(x)], dtype=float)
    if len(arr) == 0:
        return float("nan"), False
    null_mean = float(arr.mean())
    null_std = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    scale = cluster_se if (cluster_se is not None and np.isfinite(cluster_se)
                           and cluster_se > 0) else (null_std if np.isfinite(null_std) else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return null_mean, bool(rule_a or rule_b)


# ---------------------------------------------------------------------------
# Score one variant end-to-end.
# ---------------------------------------------------------------------------

def score_variant(markets, signal_fn, k_back, min_quotes, name, registry_id,
                  cls, do_placebo=True):
    t = build_trades(markets, signal_fn, k_back, min_quotes, name)
    if t.empty or t["race_cluster"].nunique() < 2:
        return {
            "name": name, "registry_id": registry_id, "class": cls,
            "n_trades": int(len(t)), "n_clusters": int(t["race_cluster"].nunique()) if len(t) else 0,
            "net_ev": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
            "cluster_se": float("nan"), "t": float("nan"), "p_two_sided": float("nan"),
            "placebo_null_mean": float("nan"), "placebo_leak": False,
            "used_intraday": False, "ci_excludes_zero": False,
            "note": "empty/too-few-clusters",
        }
    sr = score_trades(t, data=None, slippage=SLIPPAGE, lag_min=LAG_MIN)
    tp = cluster_robust_t_p(sr.ev_per_trade_net, sr.cluster_se, sr.n_clusters)
    null_mean, leak = (float("nan"), False)
    if do_placebo:
        null_mean, leak = run_placebo_on_trades(
            t, sr.ev_per_trade_net, sr.cluster_se)
    ci_excl = bool(np.isfinite(sr.ev_ci95_lo) and np.isfinite(sr.ev_ci95_hi)
                   and (sr.ev_ci95_lo > 0 or sr.ev_ci95_hi < 0))
    return {
        "name": name, "registry_id": registry_id, "class": cls,
        "n_trades": int(sr.n_trades), "n_clusters": int(sr.n_clusters),
        "net_ev": float(sr.ev_per_trade_net),
        "gross_ev": float(sr.ev_per_trade_gross),
        "ci_lo": float(sr.ev_ci95_lo), "ci_hi": float(sr.ev_ci95_hi),
        "cluster_se": float(sr.cluster_se),
        "win_rate": float(sr.win_rate), "mean_fee": float(sr.mean_fee),
        "t": tp["t"], "p_two_sided": tp["p_two_sided"],
        "placebo_null_mean": null_mean, "placebo_leak": bool(leak),
        "used_intraday": False, "ci_excludes_zero": ci_excl,
        "note": "",
    }


# ---------------------------------------------------------------------------
# Variant grid (registry params expanded). registry_id ties each to STRATEGY_REGISTRY.
# ---------------------------------------------------------------------------

def make_variants(markets):
    """Yield (name, registry_id, class, signal_fn, k_back, min_quotes)."""
    K_BACK = [3, 7]            # decision = 3 or 7 quotes before last (causal horizon proxy)
    variants = []

    # --- 330 vol_targeted_tsmom_portfolio (TS-momentum core) ---
    for Lb in (10, 30):
        for thr in (0.0, 0.2):
            for kb in K_BACK:
                variants.append((
                    f"tsmom_Lb{Lb}_thr{thr}_k{kb}", 330, "portfolio",
                    sig_tsmom(Lb, thr), kb, max(Lb + 2, 8)))

    # --- 323 momentum_then_reversion_two_speed ---
    for Ls in (3, 5):
        for Lw in (30, 60):
            for band in (1.5, 2.5):
                for kb in K_BACK:
                    variants.append((
                        f"twospeed_Ls{Ls}_Lw{Lw}_band{band}_k{kb}", 323, "ensemble",
                        sig_two_speed(Ls, Lw, 0.2, band), kb, max(Lw + 2, 12)))

    # --- 329 trend_strength_regime_switch ---
    for ER in (14, 20):
        for kb in K_BACK:
            variants.append((
                f"trendregime_ER{ER}_k{kb}", 329, "ensemble",
                sig_trend_regime(ER, 0.4, 0.2, 10, 0.2, 30, 2.0), kb,
                max(ER + 2, 12)))

    # --- carry core (the sleeve wrapped by portfolio/sizing variants) ---
    for lo, hi in ((0.10, 0.90), (0.05, 0.95)):
        for kb in K_BACK:
            variants.append((
                f"carry_lo{lo}_hi{hi}_k{kb}", 330, "portfolio",
                sig_carry(lo, hi, True), kb, 8))

    # --- 379 vol-regime gate on carry (gate CHANGES the trade set -> testable) ---
    for vw in (7, 14):
        for pct in (40, 60):
            ref = compute_vol_ref(markets, vw, pct)
            for kb in K_BACK:
                variants.append((
                    f"carrygate_vw{vw}_pct{pct}_k{kb}", 379, "portfolio",
                    sig_carry_gated(0.10, 0.90, vw, pct, ref), kb,
                    max(vw + 2, 10)))

    # --- 389 calibration-aware trade-the-gap (theta shrinkage) ---
    # politics theta point estimates: PM 1.31, Kalshi long-horizon ~1.73-1.83.
    for theta in (1.31, 1.73):
        for band in (0.02, 0.05):
            for kb in K_BACK:
                variants.append((
                    f"calibgap_th{theta}_band{band}_k{kb}", 389, "portfolio",
                    sig_calib_band(theta, band), kb, 8))

    return variants


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("loading decision panel ...")
    df = load_decision_panel()
    markets = build_market_arrays(df)
    print(f"discovery markets={len(markets)} clusters={markets['race_group_id'].nunique()}")

    variants = make_variants(markets)
    print(f"variants to run: {len(variants)}")

    results = []
    for k, (name, rid, cls, fn, kb, mq) in enumerate(variants, 1):
        r = score_variant(markets, fn, kb, mq, name, rid, cls)
        results.append(r)
        print(f"[{k}/{len(variants)}] {name}: n={r['n_trades']} "
              f"cl={r['n_clusters']} ev={r['net_ev']:+.4f} "
              f"CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] p={r['p_two_sided']} "
              f"leak={r['placebo_leak']}")

    payload = {
        "family": "carry-vol-portfolio",
        "class_covered": "portfolio+ensemble (single-signal-testable)",
        "universe": "historical/resolved_markets_expanded.parquet (exp:: clusters), DISCOVERY split",
        "cluster_unit": "race_group_id",
        "scorer": "dartboard.score.score_trades + dartboard.stats.cluster_robust_t_p (IDENTICAL to harness)",
        "slippage": SLIPPAGE, "lag_min": LAG_MIN, "n_placebo": N_PLACEBO,
        "n_variants": len(results),
        "deferred_note": (
            "Pure capital-SIZING / meta-allocator entries (373 Kelly, 374 CPPI, "
            "375 vol-target scalar, 376/377 corr/HRP weights, 381-386/391-395 "
            "weight-blend meta-allocators, 392 anti-martingale, 558 venue-routing) "
            "do NOT change per-CONTRACT held-to-resolution EV (score.py is "
            "size-invariant) OR require other strategies' live PnL streams -> "
            "DEFERRED. Their EV-moving content (signal direction + 0/1 gates) is "
            "captured by the tsmom/carry/two-speed/trend-regime/vol-gate/calib-gap "
            "variants run here."),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
