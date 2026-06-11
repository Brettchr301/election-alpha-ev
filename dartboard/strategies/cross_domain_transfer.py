"""
cross_domain_transfer.py -- FAMILY executor for registry class 'cross-domain'.

ONE vectorized engine that maps each registry variant's params -> a canonical
trades frame, then scores it with dartboard.score.score_trades and
dartboard.stats.cluster_robust_t_p so EV / CI / t-p / placebo are computed
IDENTICALLY to the harness.

CORE IDEA (the family's reason to exist): the favorite-longshot / calibration
bias is fit on a LARGE non-politics corpus (kalshi_allcat_resolved: sports 267k,
crypto 66k, weather, econ, ...) where N is huge, then APPLIED to the sparse
POLITICS target so politics small-N never bottlenecks the bias fit. Variants also
cover intl-election analogs (non-US -> US), multi-cycle self-transfer
(leave-one-cycle-out), and down-ballot/primary N-expansion.

ENTRY PRICE: allcat `last_price` (the last traded price) -- a real, pre-settlement
quote. We EXCLUDE settled extremes (last_price<=0.02 or >=0.98) so we never enter
at the resolution price (that would be a leak). `settle_price`==`yes_label`
(corr 1.0) is the OUTCOME and is NEVER used as a price. For panel targets we use
the daily `price`/`yes_price` quote.

SPLIT: every trade is filtered to the DISCOVERY partition of
dartboard/split_full.parquet and clustered by its canonical cluster_id
(kalshi event_ticker, or expanded-panel race_group_id).

PLACEBO (leak veto): the bias map is FROZEN on a disjoint fit domain, so relabeling
the TARGET outcomes within cluster must collapse EV toward 0. We relabel target
yes-labels within cluster, re-score, and apply the SAME two leak rules as
dartboard/stats.py (rule_a: null within ~cluster_se of true_ev; rule_b:
|null|>=0.5|true| same sign).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dartboard.score import score_trades            # noqa: E402
from dartboard.stats import cluster_robust_t_p       # noqa: E402

DATA = ROOT / "data"
HIST = ROOT / "historical"
SPLIT_FULL = ROOT / "dartboard" / "split_full.parquet"

POLITICS_CATS = ("Politics", "Elections")
PRICE_FLOOR, PRICE_CEIL = 0.02, 0.98   # exclude settled extremes


# ---------------------------------------------------------------------------
# Data loading (cached at module level)
# ---------------------------------------------------------------------------

_CACHE: dict = {}


def _split_map() -> dict:
    """event_ticker / race_group_id -> 'discovery'/'holdout' from split_full."""
    if "split_map" in _CACHE:
        return _CACHE["split_map"]
    sf = pd.read_parquet(SPLIT_FULL, columns=["raw_id", "split"])
    m = dict(zip(sf["raw_id"].astype(str), sf["split"].astype(str)))
    _CACHE["split_map"] = m
    return m


def _load_allcat() -> pd.DataFrame:
    if "allcat" in _CACHE:
        return _CACHE["allcat"]
    k = pd.read_parquet(DATA / "kalshi_allcat_resolved.parquet",
                        columns=["category", "event_ticker", "market_ticker",
                                 "last_price", "yes_label", "volume",
                                 "open_interest"])
    sm = _split_map()
    k["split"] = k["event_ticker"].astype(str).map(sm)
    k["last_price"] = pd.to_numeric(k["last_price"], errors="coerce")
    k["yes_label"] = pd.to_numeric(k["yes_label"], errors="coerce")
    k = k.dropna(subset=["last_price", "yes_label"])
    k["yes_label"] = k["yes_label"].astype(int)
    _CACHE["allcat"] = k
    return k


def _load_expanded() -> pd.DataFrame:
    if "expanded" in _CACHE:
        return _CACHE["expanded"]
    e = pd.read_parquet(HIST / "resolved_markets_expanded.parquet",
                        columns=["market_uid", "platform", "level", "is_primary",
                                 "race_group_id", "as_of", "price", "outcome"])
    sm = _split_map()
    e["split"] = e["race_group_id"].astype(str).map(sm)
    e["price"] = pd.to_numeric(e["price"], errors="coerce")
    e["outcome"] = pd.to_numeric(e["outcome"], errors="coerce")
    e = e.dropna(subset=["price", "outcome", "as_of"])
    e["outcome"] = e["outcome"].astype(int)
    e["year"] = pd.to_datetime(e["as_of"], utc=True, errors="coerce").dt.year
    # cycle = nearest even election year (2017/2018->2018, 2019/2020->2020,...)
    e["cycle"] = (np.ceil(e["year"] / 2.0) * 2).astype("Int64")
    _CACHE["expanded"] = e
    return e


# ---------------------------------------------------------------------------
# Calibrators (fit price -> empirical win-rate map on a FIT set)
# ---------------------------------------------------------------------------

def _fit_isotonic(p: np.ndarray, y: np.ndarray):
    """Monotone non-decreasing isotonic regression (PAV). Returns f_hat(price)."""
    order = np.argsort(p, kind="mergesort")
    ps, ys = p[order], y[order].astype(float)
    # pool-adjacent-violators
    w = np.ones_like(ys)
    vals = ys.copy()
    # blocks
    block_val = []
    block_w = []
    block_lo = []
    for i in range(len(vals)):
        block_val.append(vals[i]); block_w.append(w[i]); block_lo.append(ps[i])
        while len(block_val) > 1 and block_val[-2] > block_val[-1]:
            v2, w2 = block_val.pop(), block_w.pop()
            block_lo.pop()
            v1, w1 = block_val.pop(), block_w.pop()
            nw = w1 + w2
            block_val.append((v1 * w1 + v2 * w2) / nw)
            block_w.append(nw)
            block_lo.append(block_lo[-1] if block_lo else ps[i])
    # rebuild step function: x breakpoints = block_lo, y = block_val (need x edges)
    # recompute breakpoints by expanding blocks
    fitted = np.empty(len(ps))
    idx = 0
    # re-run PAV cleanly to get per-point fitted values
    return _pav_fit(ps, ys)


def _pav_fit(ps: np.ndarray, ys: np.ndarray):
    """Clean PAV: returns a callable f(price) via interpolation on fitted steps."""
    n = len(ys)
    vals = ys.astype(float).copy()
    wts = np.ones(n)
    # stack of (value, weight, start_index)
    v_stack, w_stack, i_stack = [], [], []
    for i in range(n):
        v, w = vals[i], wts[i]
        while v_stack and v_stack[-1] > v:
            pv, pw = v_stack.pop(), w_stack.pop(); i_stack.pop()
            v = (pv * pw + v * w) / (pw + w)
            w = pw + w
        v_stack.append(v); w_stack.append(w); i_stack.append(i)
    # expand
    fitted = np.empty(n)
    pos = 0
    for v, w, si in zip(v_stack, w_stack, i_stack):
        # block spans from si.. up to next start-1; reconstruct length
        pass
    # simpler: rebuild by walking stack boundaries
    fitted = np.empty(n)
    starts = i_stack + [n]
    for k in range(len(v_stack)):
        fitted[starts[k]:starts[k + 1]] = v_stack[k]
    xs = ps
    ys_f = fitted

    def f(price):
        return np.interp(price, xs, ys_f, left=ys_f[0], right=ys_f[-1])
    return f


def _fit_platt(p: np.ndarray, y: np.ndarray, include_intercept: bool = True):
    """Logistic recalibration: sigmoid(a*logit(p)+b). Newton on (a,b)."""
    eps = 1e-6
    z = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    X = np.column_stack([z, np.ones_like(z)]) if include_intercept else z.reshape(-1, 1)
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        eta = X @ beta
        mu = 1.0 / (1.0 + np.exp(-eta))
        W = np.clip(mu * (1 - mu), 1e-9, None)
        grad = X.T @ (y - mu)
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H + 1e-8 * np.eye(X.shape[1]), grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break

    def f(price):
        zz = np.log(np.clip(price, eps, 1 - eps) / (1 - np.clip(price, eps, 1 - eps)))
        XX = np.column_stack([zz, np.ones_like(zz)]) if include_intercept else zz.reshape(-1, 1)
        return 1.0 / (1.0 + np.exp(-(XX @ beta)))
    return f


def _fit_beta_binom(p: np.ndarray, y: np.ndarray, n_buckets: int = 20,
                    prior_strength: float = 5.0):
    """Beta-binomial shrinkage per price bucket toward the global rate."""
    edges = np.linspace(0, 1, n_buckets + 1)
    g_rate = float(y.mean())
    a0 = prior_strength * g_rate
    b0 = prior_strength * (1 - g_rate)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_buckets - 1)
    post = np.empty(n_buckets)
    for b in range(n_buckets):
        m = idx == b
        k = int(y[m].sum()); nb = int(m.sum())
        post[b] = (a0 + k) / (a0 + b0 + nb) if nb > 0 else g_rate
    centers = 0.5 * (edges[:-1] + edges[1:])

    def f(price):
        bi = np.clip(np.digitize(price, edges) - 1, 0, n_buckets - 1)
        return post[bi]
    return f


CALIBRATORS = {
    "isotonic": lambda p, y, **kw: _pav_fit(*(_sortxy(p, y))),
    "platt": lambda p, y, include_intercept=True, **kw: _fit_platt(p, y, include_intercept),
    "beta_binom": lambda p, y, n_buckets=20, prior_strength=5.0, **kw:
        _fit_beta_binom(p, y, n_buckets, prior_strength),
}


def _sortxy(p, y):
    o = np.argsort(p, kind="mergesort")
    return p[o], y[o].astype(float)


# ---------------------------------------------------------------------------
# Trade generation + scoring for one variant
# ---------------------------------------------------------------------------

def _make_trades(target: pd.DataFrame, edge: np.ndarray, tau: float,
                 price_col: str, label_col: str, cluster_col: str,
                 uid_col: str, venue: str, category: str) -> pd.DataFrame:
    """Vectorized canonical trades frame from a target frame + per-row edge."""
    take = np.abs(edge) > tau
    if not take.any():
        return pd.DataFrame()
    t = target.loc[take].copy()
    e = edge[take]
    side = np.where(e > 0, "YES", "NO")
    out = pd.DataFrame({
        "trade_id": (t[uid_col].astype(str).values + "|" +
                     np.arange(len(t)).astype(str)),
        "market_uid": t[uid_col].astype(str).values,
        "race_cluster": t[cluster_col].astype(str).values,
        "entry_as_of": pd.NaT,
        "entry_price": t[price_col].astype(float).values,
        "side": side,
        "size": 1.0,
        "venue": venue,
        "resolved_outcome": t[label_col].astype(int).values,
        "category": category,
    })
    return out


def _placebo(target: pd.DataFrame, edge: np.ndarray, tau: float, price_col: str,
             label_col: str, cluster_col: str, uid_col: str, venue: str,
             category: str, true_ev: float, cluster_se: float,
             n_perm: int = 200, seed: int = 20260605) -> dict:
    """Relabel target outcomes WITHIN cluster, re-score, apply stats.py leak rules.

    The bias map is frozen on a disjoint fit set, so a true edge must collapse.
    We permute yes-labels at the MARKET level within each cluster (one label per
    market broadcast), exactly mirroring stats._permute_panel_labels semantics.
    """
    take = np.abs(edge) > tau
    if not take.any():
        return {"placebo_null_mean": float("nan"), "placebo_leak": False,
                "placebo_n_perm": 0}
    t = target.loc[take].copy().reset_index(drop=True)
    e = edge[take]
    side = np.where(e > 0, "YES", "NO")
    price = t[price_col].astype(float).to_numpy()
    clusters = t[cluster_col].astype(str).to_numpy()
    labels = t[label_col].astype(int).to_numpy()
    venue_l = str(venue).lower()

    # Pre-compute per-trade net PnL as a function of the (possibly permuted)
    # outcome, reproducing score._price_paid/_settle_value/_round_trip_fee with
    # default slippage=0.005, lag=0 (placebo ignores lag). Vectorized.
    slip = 0.005
    paid = np.where(side == "YES", price + slip, (1 - price) + slip)
    paid = np.clip(paid, 0.0, 0.999999)
    # fee: kalshi/polymarket order-book entry taker fee; use score's fee model
    # per-trade by calling score_trades once on a template is simplest, but for
    # speed under permutation we approximate the fee as fixed (depends only on
    # price_paid, not outcome) -- TRUE for kalshi/polymarket taker entry fee.
    from dartboard import score as _score
    fees = np.array([_score._round_trip_fee(venue_l, float(pp), 1.0, False, 0.0,
                                            category) for pp in paid])
    # NOTE: predictit fee depends on win; family targets are kalshi/pm only.

    rng = np.random.default_rng(seed)
    # group rows by cluster for within-cluster market-label permutation
    uniq_clusters = pd.unique(clusters)
    cluster_rows = {c: np.where(clusters == c)[0] for c in uniq_clusters}
    uids = t[uid_col].astype(str).to_numpy()

    nulls = np.empty(n_perm)
    for b in range(n_perm):
        perm_lab = labels.copy()
        # permute one label per market within each cluster
        for c in uniq_clusters:
            ridx = cluster_rows[c]
            # markets within this cluster
            sub_uids = uids[ridx]
            uu = pd.unique(sub_uids)
            if len(uu) > 1:
                lab_by_mkt = {u: labels[ridx[np.where(sub_uids == u)[0][0]]] for u in uu}
                shuffled = rng.permutation(list(lab_by_mkt.values()))
                remap = dict(zip(uu, shuffled))
                perm_lab[ridx] = np.array([remap[u] for u in sub_uids])
            # single-market cluster: relabel by global coin flip to break info
            else:
                perm_lab[ridx] = rng.integers(0, 2)
        payout = np.where(side == "YES", (perm_lab == 1).astype(float),
                          (perm_lab == 0).astype(float))
        net = (payout - paid) - fees
        nulls[b] = net.mean()

    null_mean = float(np.mean(nulls))
    null_std = float(np.std(nulls, ddof=1)) if n_perm > 1 else float("nan")
    scale = cluster_se if (cluster_se == cluster_se and cluster_se > 0) \
        else (null_std if null_std == null_std else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return {"placebo_null_mean": null_mean, "placebo_null_std": null_std,
            "placebo_leak": bool(rule_a or rule_b), "placebo_n_perm": n_perm}


def run_variant(spec: dict, n_perm: int = 150) -> dict:
    """Execute ONE variant spec end-to-end. Returns a result row dict.

    spec keys:
      id, name, target ('allcat_politics'|'panel_election'),
      fit_filter (callable df->mask) selecting the FIT domain,
      target_filter (callable df->mask) selecting the TARGET universe,
      calibrator ('isotonic'|'platt'|'beta_binom'), cal_kwargs, tau,
      venue, category.
    """
    target_kind = spec["target"]
    cal_name = spec.get("calibrator", "isotonic")
    cal_kwargs = spec.get("cal_kwargs", {})
    tau = float(spec["tau"])
    venue = spec.get("venue", "kalshi")
    category = spec.get("category", "politics")

    if target_kind == "allcat_politics":
        df = _load_allcat()
        price_col, label_col, cluster_col, uid_col = \
            "last_price", "yes_label", "event_ticker", "market_ticker"
        base = df[(df["last_price"] > PRICE_FLOOR) & (df["last_price"] < PRICE_CEIL)]
    elif target_kind == "panel_election":
        df = _load_expanded()
        price_col, label_col, cluster_col, uid_col = \
            "price", "outcome", "race_group_id", "market_uid"
        base = df[(df["price"] > PRICE_FLOOR) & (df["price"] < PRICE_CEIL)]
    else:
        raise ValueError(target_kind)

    # FIT set (must be disjoint from target; never the target's discovery labels)
    fit = base[spec["fit_filter"](base)].copy()
    # TARGET = discovery partition only
    tgt = base[spec["target_filter"](base) & (base["split"] == "discovery")].copy()

    res = {
        "id": spec["id"], "name": spec["name"], "target": target_kind,
        "calibrator": cal_name, "tau": tau, "venue": venue,
        "n_fit_rows": int(len(fit)), "n_fit_clusters": int(fit[cluster_col].nunique()),
        "n_target_rows": int(len(tgt)),
    }
    if len(fit) < 200 or len(tgt) < 30:
        res.update({"status": "insufficient-data", "n_trades": 0, "n_clusters": 0,
                    "net_ev": float("nan"), "ci_lo": float("nan"),
                    "ci_hi": float("nan"), "t": float("nan"), "p": float("nan"),
                    "placebo_leak": False, "placebo_null_mean": float("nan"),
                    "used_intraday": False})
        return res

    # Fit f_hat on the FIT domain
    pf = fit[price_col].to_numpy(dtype=float)
    yf = fit[label_col].to_numpy(dtype=float)
    f_hat = CALIBRATORS[cal_name](pf, yf, **cal_kwargs)

    # Edge on TARGET
    pt = tgt[price_col].to_numpy(dtype=float)
    edge = np.asarray(f_hat(pt), dtype=float) - pt

    trades = _make_trades(tgt, edge, tau, price_col, label_col, cluster_col,
                          uid_col, venue, category)
    if trades.empty:
        res.update({"status": "no-trades", "n_trades": 0, "n_clusters": 0,
                    "net_ev": float("nan"), "ci_lo": float("nan"),
                    "ci_hi": float("nan"), "t": float("nan"), "p": float("nan"),
                    "placebo_leak": False, "placebo_null_mean": float("nan"),
                    "used_intraday": False})
        return res

    sr = score_trades(trades, data=None, slippage=0.005, lag_min=0.0,
                      default_category=category)
    tp = cluster_robust_t_p(sr.ev_per_trade_net, sr.cluster_se, sr.n_clusters)
    pl = _placebo(tgt, edge, tau, price_col, label_col, cluster_col, uid_col,
                  venue, category, sr.ev_per_trade_net, sr.cluster_se,
                  n_perm=n_perm)

    ci_excl0 = (sr.ev_ci95_lo > 0) or (sr.ev_ci95_hi < 0)
    res.update({
        "status": "ok",
        "n_trades": sr.n_trades, "n_clusters": sr.n_clusters,
        "net_ev": sr.ev_per_trade_net, "gross_ev": sr.ev_per_trade_gross,
        "ci_lo": sr.ev_ci95_lo, "ci_hi": sr.ev_ci95_hi,
        "cluster_se": sr.cluster_se, "t": tp["t"], "p": tp["p_two_sided"],
        "df": tp["df"], "win_rate": sr.win_rate, "mean_fee": sr.mean_fee,
        "ci_excludes_zero": bool(ci_excl0),
        "placebo_null_mean": pl["placebo_null_mean"],
        "placebo_leak": bool(pl["placebo_leak"]),
        "placebo_n_perm": pl["placebo_n_perm"],
        "used_intraday": False,
        "n_yes": int((trades["side"] == "YES").sum()),
        "n_no": int((trades["side"] == "NO").sum()),
    })
    return res
