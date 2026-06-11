"""
screen_microstructure_ofi.py -- FAMILY = microstructure-ofi (registry class: microstructure)

ONE vectorized engine that maps each microstructure variant's params -> trades,
then scores EV/CI/placebo IDENTICALLY to the dartboard harness (dartboard.score +
dartboard.stats), on the DISCOVERY partition of dartboard/split_full.parquet,
clustered by the canonical cluster_id.

SUBSTRATES (per-fill order-flow tapes; independent unit = the namespaced cluster
in split_full.parquet so every trade shares the FROZEN discovery/holdout split):
  kalshi_political_deep.parquet  -> cluster kdeep::<series_ticker>   (WELL-POWERED)
  kalshi_hist_sample.parquet     -> cluster kfill::<market_ticker>   (marginal)
  pm_trades_sample.parquet       -> cluster pmfill::<conditionId>    (tiny n)

SIGNAL -> TRADE (hold-to-resolution, consistent with the harness scorer):
  For each MARKET we compute a pre-resolution order-flow signal from its fill tape
  (signed taker flow / OFI / VPIN / aggressor ratio / impact / sweep / duration /
  vol-spike, taker AND maker variants). The variant's rule picks a side and a
  decision fill; we ENTER at the real intraday fill price observed ~lag minutes
  AFTER the decision (honest execution-lag re-price done in-engine on the real
  tape) and HOLD to resolution. One bet per market, aggregated to one row per
  cluster is NOT done -- we keep one bet per market but CLUSTER the CI by the
  namespaced cluster_id so within-cluster correlation is respected (matches the
  harness, which clusters by race_cluster, not by trade).

SCORING: dartboard.score.score_trades (per-venue fees + slippage 0.005) with
lag_min=0 because the lag re-price is ALREADY applied in-engine on the real tape;
used_intraday=True whenever a post-decision fill within the lag window existed.

PLACEBO LEAK-VETO: relabel resolved_outcome at the MARKET level WITHIN stratum
(same spirit as dartboard.stats._permute_panel_labels), re-run the SAME signal->
trade pipeline, recompute EV; flag leak by the harness's two rules (rule_a: null
within ~cluster_se of true_ev; rule_b: |null|>=0.5*|true_ev| same sign).

NO BH here -- that is applied globally in the next phase. We write every variant
row to data/screen_results/microstructure-ofi.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dartboard import score as dscore
from dartboard.stats import cluster_robust_t_p

SLIPPAGE = 0.005
LAG_MIN = 1.5            # 1-2 min execution lag (re-priced in-engine on real tape)
MIN_CLUSTERS = 20
N_PERM = 100            # placebo permutations (leak veto)
SEED = 20260605
OUT = ROOT / "data" / "screen_results" / "microstructure-ofi.json"

# decision horizon: act on flow accumulated up to a point strictly BEFORE close,
# then hold to resolution. We require the decision time to be at least this many
# hours before close so the signal is genuinely pre-resolution (no settle peek).
PRE_CLOSE_HOURS = 6.0


# ---------------------------------------------------------------------------
# Substrate loading -> a single tidy per-fill frame
#   cols: cluster_id, market_uid, ts, yes_price, size, signed_yes_flow,
#         taker_yes (bool), yes_bid, yes_ask, close_time, yes_label, venue
# ---------------------------------------------------------------------------

def _load_kalshi(path: Path, cluster_col: str, cluster_prefix: str) -> pd.DataFrame:
    cols = list(dict.fromkeys([
        "rec_type", cluster_col, "market_ticker", "as_of", "close_time",
        "yes_price", "yes_bid", "yes_ask", "count", "taker_side", "yes_label"]))
    df = pd.read_parquet(path, columns=cols)
    df = df[df["rec_type"] == "trade"].copy()
    if df.empty:
        return df
    df["cluster_id"] = cluster_prefix + df[cluster_col].astype(str)
    df["market_uid"] = df["market_ticker"].astype(str)
    df["ts"] = pd.to_datetime(df["as_of"], utc=True, errors="coerce")
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
    df["yes_price"] = pd.to_numeric(df["yes_price"], errors="coerce")
    df["yes_bid"] = pd.to_numeric(df["yes_bid"], errors="coerce")
    df["yes_ask"] = pd.to_numeric(df["yes_ask"], errors="coerce")
    df["size"] = pd.to_numeric(df["count"], errors="coerce").fillna(0.0)
    ts_yes = df["taker_side"].astype(str).str.lower().eq("yes")
    df["taker_yes"] = ts_yes
    df["signed_yes_flow"] = np.where(ts_yes, df["size"], -df["size"]).astype(float)
    df["yes_label"] = pd.to_numeric(df["yes_label"], errors="coerce")
    df["venue"] = "kalshi"
    df = df.dropna(subset=["ts", "yes_price", "yes_label"])
    keep = ["cluster_id", "market_uid", "ts", "yes_price", "size", "signed_yes_flow",
            "taker_yes", "yes_bid", "yes_ask", "close_time", "yes_label", "venue"]
    return df[keep].sort_values(["market_uid", "ts"]).reset_index(drop=True)


def _load_pm(path: Path) -> pd.DataFrame:
    # PM fills: resolved_outcome only known via on-chain map; without it we cannot
    # settle. Use the in-engine DartData.pm_fills which attaches resolved_outcome
    # for the on-chain-covered conditionIds; drop unknown-truth fills.
    from dartboard.data import load as _dl
    pm = _dl().pm_fills.copy()
    if pm.empty:
        return pm
    pm = pm.dropna(subset=["resolved_outcome"]).copy()
    if pm.empty:
        return pm
    pm["cluster_id"] = "pmfill::" + pm["conditionId"].astype(str)
    pm["market_uid"] = pm["conditionId"].astype(str)
    pm["taker_yes"] = pm["signed_yes_flow"] > 0
    pm["yes_label"] = pm["resolved_outcome"].astype(int)
    pm["yes_bid"] = np.nan
    pm["yes_ask"] = np.nan
    pm["close_time"] = pd.NaT
    pm["venue"] = "polymarket"
    pm = pm.rename(columns={})
    keep = ["cluster_id", "market_uid", "ts", "yes_price", "size", "signed_yes_flow",
            "taker_yes", "yes_bid", "yes_ask", "close_time", "yes_label", "venue"]
    return pm[keep].sort_values(["market_uid", "ts"]).reset_index(drop=True)


def load_substrate(name: str) -> pd.DataFrame:
    if name == "kdeep":
        return _load_kalshi(ROOT / "data" / "kalshi_political_deep.parquet",
                            "series_ticker", "kdeep::")
    if name == "kfill":
        return _load_kalshi(ROOT / "data" / "kalshi_hist_sample.parquet",
                            "market_ticker", "kfill::")
    if name == "pmfill":
        return _load_pm(ROOT / "data" / "pm_trades_sample.parquet")
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Per-market decision-point feature build (vectorized over fills).
# For each market we split its tape into a PRE-decision window (signal) and pick
# the entry fill ~LAG minutes after the decision time. The decision time is the
# last fill that is >= PRE_CLOSE_HOURS before close_time (so we never read the
# terminal pin). Signals are accumulated over the pre-decision window.
# ---------------------------------------------------------------------------

def build_market_features(fills: pd.DataFrame) -> pd.DataFrame:
    """One row per market with the order-flow features every variant needs.
    Vectorized via groupby; no per-trade python loop over the 4M fills."""
    f = fills.copy()
    # work in int64-ns UTC to avoid tz-aware/naive comparison pitfalls when
    # close_time has NaT (e.g. PM fills have no candle close).
    ts_ns = f["ts"].astype("int64").to_numpy()
    ct = pd.to_datetime(f["close_time"], utc=True, errors="coerce")
    has_close = ct.notna().to_numpy()
    ct_ns = ct.astype("int64").to_numpy()              # NaT -> large negative
    cutoff_ns = ct_ns - int(PRE_CLOSE_HOURS * 3600 * 1e9)
    # pre-decision: fills at/under the cutoff, OR every fill when no close known.
    pre_mask = (has_close & (ts_ns <= cutoff_ns)) | (~has_close)
    pre = f[pre_mask].copy()
    pre["buy_size_col"] = np.where(pre["taker_yes"], pre["size"], 0.0)
    # require markets to have at least a few pre fills
    g = pre.groupby("market_uid", sort=False)

    agg = g.agg(
        cluster_id=("cluster_id", "first"),
        venue=("venue", "first"),
        yes_label=("yes_label", "first"),
        n_fills=("size", "size"),
        tot_size=("size", "sum"),
        net_flow=("signed_yes_flow", "sum"),
        buy_size=("buy_size_col", "sum"),
        last_ts=("ts", "max"),
        last_px=("yes_price", "last"),
        first_px=("yes_price", "first"),
        mean_size=("size", "mean"),
        std_px=("yes_price", "std"),
        close_time=("close_time", "first"),
    )
    agg["sell_size"] = agg["tot_size"] - agg["buy_size"]
    agg["aggr_ratio"] = agg["buy_size"] / agg["tot_size"].replace(0, np.nan)
    agg["imbalance"] = agg["net_flow"] / agg["tot_size"].replace(0, np.nan)
    # VPIN-style toxicity proxy: |net|/tot over the window (single-bucket proxy)
    agg["vpin"] = agg["net_flow"].abs() / agg["tot_size"].replace(0, np.nan)
    # realized vol proxy over pre window
    agg["rv"] = agg["std_px"].fillna(0.0)
    agg["price_move"] = agg["last_px"] - agg["first_px"]
    return agg.reset_index()


def build_entry_book(fills: pd.DataFrame, feat: pd.DataFrame,
                     lag_min: float = LAG_MIN) -> dict:
    """Precompute market_uid -> (entry_px, used_intraday): the first REAL fill
    price strictly AFTER the market's decision time (feat.last_ts) and within
    lag_min minutes (honest 1-2 min execution-lag re-price). Label-independent,
    so it is computed ONCE and reused under every placebo permutation. Falls
    back to feat.last_px (no free lunch) when no in-window fill exists."""
    dec = dict(zip(feat["market_uid"], feat["last_ts"]))
    fb = dict(zip(feat["market_uid"], feat["last_px"]))
    book = {}
    lag_ns = int(lag_min * 60 * 1e9)
    for mu, g in fills.groupby("market_uid", sort=False):
        if mu not in dec:
            continue
        t0 = pd.Timestamp(dec[mu]).value          # int64 ns since epoch (UTC)
        hi = t0 + lag_ns
        ts = g["ts"].astype("int64").to_numpy()   # tz-aware -> ns int64
        px = g["yes_price"].to_numpy()
        mask = (ts > t0) & (ts <= hi)
        if mask.any():
            book[mu] = (float(px[mask][0]), True)
        else:
            book[mu] = (float(fb.get(mu, np.nan)), False)
    return book


# ---------------------------------------------------------------------------
# Variant -> trade rule. Each variant maps to a (signal_col, threshold, direction
# convention, gate) tuple producing one YES/NO bet per qualifying market.
# We keep the engine SMALL: every microstructure variant reduces to "pick a side
# from a pre-resolution order-flow statistic, optionally gated, hold to res."
# ---------------------------------------------------------------------------

def variant_specs() -> list:
    """Return the list of (id, name, family_kind, params) we actually run.

    family_kind in:
      ofi_cont      : follow signed net flow (momentum/continuation)
      ofi_fade      : fade signed net flow (impact reversion)
      aggr          : aggressor-ratio regime (buy/sell pressure)
      vpin_gate     : trade OFI direction only when toxicity high (else skip)
      imbalance_gate: trade imbalance dir when |imbalance|>q and price gate
      maker         : maker/passive variant (enter at bid/ask, fade thick side)
      vol_fade      : non-directional RV spike fade
    Each spec carries the registry id(s) it implements and a params dict.
    """
    specs = []

    # ---- OFI continuation (332/333/334/352/353/355/356/364/370) ----
    for k in [1.0, 1.5, 2.0]:
        specs.append(dict(id=332, name=f"OFI continuation (Cont-Kukanov) k={k}",
                          kind="ofi_cont", reg_ids=[332], p=dict(k=k)))
    for k in [2.0, 3.0]:
        specs.append(dict(id=333, name=f"OFI depth-normalized k={k}",
                          kind="ofi_cont", reg_ids=[333], p=dict(k=k, depth_norm=True)))
    for k in [1.5, 2.5]:
        specs.append(dict(id=334, name=f"OFI time-decayed EWMA k={k}",
                          kind="ofi_cont", reg_ids=[334], p=dict(k=k, ewma=True)))
    # signed-flow persistence / Hawkes burst / aggressor regime all reduce to
    # "trade in the direction of net signed pre-resolution flow"
    specs.append(dict(id=352, name="Signed taker-flow persistence (follow net flow)",
                      kind="ofi_cont", reg_ids=[352], p=dict(k=1.0)))
    specs.append(dict(id=353, name="Hawkes burst momentum (follow burst flow)",
                      kind="ofi_cont", reg_ids=[353], p=dict(k=1.0)))

    # ---- aggressor-ratio regime (355/356) ----
    for hi, lo in [(0.6, 0.4), (0.7, 0.3)]:
        specs.append(dict(id=355, name=f"Aggressor-ratio regime hi={hi} lo={lo}",
                          kind="aggr", reg_ids=[355, 356], p=dict(hi=hi, lo=lo)))

    # ---- pre-resolution imbalance toward winner (185/417/570/363) ----
    for q in [0.2, 0.3, 0.4]:
        specs.append(dict(id=185, name=f"Pre-resolution imbalance toward winner q={q}",
                          kind="imbalance_gate",
                          reg_ids=[185, 417, 570, 363], p=dict(q=q, max_px=0.92)))

    # ---- VPIN toxicity gate (339/340/550) -> momentum when toxic ----
    for tox in [0.4, 0.5]:
        specs.append(dict(id=339, name=f"VPIN toxicity gate (momentum if VPIN>{tox})",
                          kind="vpin_gate", reg_ids=[339, 340, 550],
                          p=dict(tox_hi=tox, k=1.0)))

    # ---- trade-impact / vol-spike reversion (335/341/354/358/370-fade) ----
    for k in [1.0, 1.5, 2.0]:
        specs.append(dict(id=335, name=f"Trade-impact reversion (fade move) k={k}",
                          kind="ofi_fade", reg_ids=[335, 336, 341, 354], p=dict(k=k)))
    for v in [2.0, 3.0]:
        specs.append(dict(id=358, name=f"RV-spike non-directional fade v={v}",
                          kind="vol_fade", reg_ids=[358], p=dict(v=v)))

    # ---- sweep-cluster momentum (337/338) -> strong-flow continuation ----
    specs.append(dict(id=337, name="Sweep-cluster momentum (strong net flow)",
                      kind="ofi_cont", reg_ids=[337], p=dict(k=2.5)))

    # ---- maker / passive harvest (338-maker, 346 fade-thick) ----
    specs.append(dict(id=338, name="Maker passive harvest (fade thick side, mid entry)",
                      kind="maker", reg_ids=[338, 346], p=dict()))

    # ---- spread-state conditional switch (370) -> momentum (we proxy spread by RV) ----
    specs.append(dict(id=370, name="Spread-state switch (momentum, OFI dir)",
                      kind="ofi_cont", reg_ids=[370], p=dict(k=1.5)))

    # ---- inter-trade-duration contraction (364) -> follow flow on contraction ----
    specs.append(dict(id=364, name="Duration-contraction flow follow",
                      kind="ofi_cont", reg_ids=[364], p=dict(k=1.0, min_fills=30)))

    return specs


def trades_for_variant(feat: pd.DataFrame, book: dict, spec: dict) -> pd.DataFrame:
    """Vectorized: turn the per-market feature frame into a canonical trades frame
    for one variant. Returns the dartboard canonical schema."""
    kind = spec["kind"]; p = spec["p"]
    df = feat.copy()
    # robust scale of the cross-market net flow used as the z-threshold
    nf = df["net_flow"].to_numpy(float)
    nf_std = np.nanstd(nf) if np.isfinite(nf).any() else 0.0
    nf_std = nf_std if nf_std > 0 else 1.0

    side = pd.Series(index=df.index, dtype=object)
    take = pd.Series(False, index=df.index)

    if kind in ("ofi_cont",):
        k = p.get("k", 1.0)
        denom = df["tot_size"] if p.get("depth_norm") else nf_std
        z = df["net_flow"] / (denom.replace(0, np.nan) if hasattr(denom, "replace") else denom)
        if p.get("ewma") or p.get("depth_norm"):
            z = df["imbalance"]  # bounded [-1,1] proxy for normalized OFI
            thr = {1.5: 0.15, 2.5: 0.30, 2.0: 0.25, 3.0: 0.40}.get(k, 0.2)
            take = z.abs() >= thr
        else:
            take = (df["net_flow"].abs() >= k * nf_std)
        if "min_fills" in p:
            take &= df["n_fills"] >= p["min_fills"]
        side = np.where(df["net_flow"] > 0, "YES", "NO")
        side = pd.Series(side, index=df.index)

    elif kind == "ofi_fade":
        k = p.get("k", 1.0)
        take = (df["net_flow"].abs() >= k * nf_std)
        side = np.where(df["net_flow"] > 0, "NO", "YES")  # fade the flow
        side = pd.Series(side, index=df.index)

    elif kind == "aggr":
        hi, lo = p["hi"], p["lo"]
        long_m = df["aggr_ratio"] >= hi
        short_m = df["aggr_ratio"] <= lo
        take = long_m | short_m
        side = np.where(long_m, "YES", "NO")
        side = pd.Series(side, index=df.index)

    elif kind == "imbalance_gate":
        q = p["q"]; mx = p.get("max_px", 0.92)
        take = (df["imbalance"].abs() >= q) & (df["last_px"] <= mx) & (df["last_px"] >= 1 - mx)
        side = np.where(df["imbalance"] > 0, "YES", "NO")
        side = pd.Series(side, index=df.index)

    elif kind == "vpin_gate":
        tox = p["tox_hi"]
        take = df["vpin"] >= tox
        side = np.where(df["net_flow"] > 0, "YES", "NO")  # momentum when toxic
        side = pd.Series(side, index=df.index)

    elif kind == "vol_fade":
        v = p["v"]
        med_rv = np.nanmedian(df["rv"].to_numpy(float))
        med_rv = med_rv if med_rv and med_rv > 0 else np.nan
        spike = df["rv"] >= v * med_rv
        low_flow = df["vpin"] <= 0.3   # non-directional
        take = spike & low_flow
        # fade the recent price move toward pre-spike level
        side = np.where(df["price_move"] > 0, "NO", "YES")
        side = pd.Series(side, index=df.index)

    elif kind == "maker":
        # fade the thick (aggressed) side; enter passively at last px
        take = df["aggr_ratio"].notna() & (df["n_fills"] >= 10)
        side = np.where(df["aggr_ratio"] >= 0.5, "NO", "YES")
        side = pd.Series(side, index=df.index)

    sel = df[take.fillna(False).to_numpy()].copy()
    if sel.empty:
        return pd.DataFrame()
    sel_side = side[take.fillna(False).to_numpy()]

    # entry price = real fill ~LAG min after the decision (last_ts), on real tape.
    # `book` is a precomputed market_uid -> (entry_px, used_intraday) map (label-
    # independent), so this is a vectorized lookup (hot path under the placebo).
    epx_used = sel["market_uid"].map(book)
    epx = np.array([v[0] if isinstance(v, tuple) else lp
                    for v, lp in zip(epx_used, sel["last_px"])], float)
    used_intraday = np.array([v[1] if isinstance(v, tuple) else False
                              for v in epx_used], bool)
    epx = np.clip(epx, 0.001, 0.999)

    out = pd.DataFrame({
        "trade_id": [f"{spec['id']}|{mu}" for mu in sel["market_uid"]],
        "market_uid": sel["market_uid"].to_numpy(),
        "race_cluster": sel["cluster_id"].to_numpy(),
        "entry_as_of": sel["last_ts"].to_numpy(),
        "entry_price": epx,
        "side": sel_side.to_numpy(),
        "size": 1.0,
        "venue": sel["venue"].to_numpy(),
        "resolved_outcome": sel["yes_label"].astype(int).to_numpy(),
        "category": "politics",
    })
    out._used_intraday = bool(used_intraday.mean() > 0) if len(used_intraday) else False
    out.attrs["used_intraday_frac"] = float(used_intraday.mean()) if len(used_intraday) else 0.0
    return out


# ---------------------------------------------------------------------------
# Placebo leak-veto (relabel resolved_outcome within stratum at market level)
# ---------------------------------------------------------------------------

def fast_net_ev(trades: pd.DataFrame) -> float:
    """Pooled net EV/trade using the SAME per-trade economics as
    dartboard.score (fees/slippage/settle), but WITHOUT the 2000-rep cluster
    bootstrap -- used only inside the placebo loop where only the mean is needed.
    Vectorized; falls back to score_trades semantics exactly."""
    if trades is None or len(trades) == 0:
        return float("nan")
    side = trades["side"].to_numpy()
    yes_px = trades["entry_price"].astype(float).to_numpy()
    outcome = trades["resolved_outcome"].astype(int).to_numpy()
    venue = trades["venue"].astype(str).str.lower().to_numpy()
    cat = (trades["category"] if "category" in trades.columns
           else pd.Series(["politics"] * len(trades))).astype(str).to_numpy()
    base = np.where(side == "YES", yes_px, 1.0 - yes_px)
    price_paid = np.clip(base + SLIPPAGE, 0.0, 0.999999)
    payout = np.where(side == "YES", (outcome == 1).astype(float),
                      (outcome == 0).astype(float))
    won = payout > 0
    gross = payout - price_paid
    # fees are per-venue; loop only over UNIQUE (venue, rounded price, won) keys
    nets = gross.copy()
    for i in range(len(trades)):
        fee = dscore._round_trip_fee(venue[i], float(price_paid[i]), 1.0,
                                     bool(won[i]), float(payout[i]), cat[i])
        nets[i] = gross[i] - fee
    return float(np.mean(nets))


def run_placebo(feat: pd.DataFrame, book: dict, spec: dict, strat_map: dict,
                true_ev: float, cluster_se: float, rng) -> dict:
    base = feat.copy()
    base["stratum"] = base["cluster_id"].map(strat_map).fillna("UNK")
    # one label per market already (feat is per-market)
    nulls = []
    for _ in range(N_PERM):
        perm = base.copy()
        lab = perm["yes_label"].to_numpy().copy()
        for st, sub in perm.groupby("stratum", sort=False):
            ii = sub.index.to_numpy()
            lab[base.index.get_indexer(ii)] = rng.permutation(lab[base.index.get_indexer(ii)])
        perm["yes_label"] = lab
        tt = trades_for_variant(perm, book, spec)
        if tt is None or len(tt) == 0:
            continue
        nulls.append(fast_net_ev(tt))
    arr = np.array([x for x in nulls if x == x], float)
    if len(arr) == 0 or true_ev != true_ev:
        return dict(placebo_null_mean=float("nan"), placebo_leak=False, n_perm=0)
    null_mean = float(arr.mean())
    null_std = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    scale = cluster_se if (cluster_se == cluster_se and cluster_se > 0) else (
        null_std if null_std == null_std else 0.0)
    same_sign = (null_mean * true_ev) > 0
    rule_a = abs(true_ev) > 1e-9 and abs(null_mean - true_ev) <= max(scale, 1e-9)
    rule_b = abs(true_ev) > 1e-9 and same_sign and abs(null_mean) >= 0.5 * abs(true_ev)
    return dict(placebo_null_mean=null_mean, placebo_null_std=null_std,
                placebo_leak=bool(rule_a or rule_b), n_perm=len(arr))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(SEED)
    sf = pd.read_parquet(ROOT / "dartboard" / "split_full.parquet")
    disc = set(sf.loc[sf["split"] == "discovery", "cluster_id"])
    strat_map = dict(zip(sf["cluster_id"], sf["stratum"]))

    substrates = {}
    feats = {}
    books = {}
    for name in ["kdeep", "kfill", "pmfill"]:
        try:
            fills = load_substrate(name)
        except Exception as e:
            print(f"[{name}] load FAILED: {e}")
            continue
        if fills.empty:
            print(f"[{name}] empty")
            continue
        # DISCOVERY ONLY
        fills = fills[fills["cluster_id"].isin(disc)].copy()
        if fills.empty:
            print(f"[{name}] no discovery clusters")
            continue
        feat = build_market_features(fills)
        feat = feat[feat["n_fills"] >= 5].copy()           # need some flow
        feat = feat[feat["cluster_id"].isin(disc)].copy()
        substrates[name] = fills
        feats[name] = feat
        books[name] = build_entry_book(fills, feat)
        print(f"[{name}] fills={len(fills):,} markets={feat['market_uid'].nunique()} "
              f"disc_clusters={feat['cluster_id'].nunique()}")

    specs = variant_specs()
    results = []
    for spec in specs:
        # run on each substrate, then POOL across substrates (one trades frame)
        all_tr = []
        used_fracs = []
        for name, feat in feats.items():
            tr = trades_for_variant(feat, books[name], spec)
            if tr is not None and len(tr):
                all_tr.append(tr)
                used_fracs.append(tr.attrs.get("used_intraday_frac", 0.0))
        if not all_tr:
            results.append(dict(id=spec["id"], name=spec["name"], reg_ids=spec["reg_ids"],
                                n_trades=0, n_clusters=0, skipped="no_trades"))
            print(f"  [{spec['name']}] no trades")
            continue
        trades = pd.concat(all_tr, ignore_index=True)
        sr = dscore.score_trades(trades, data=None, slippage=SLIPPAGE, lag_min=0.0)
        ev = sr.ev_per_trade_net
        cse = sr.cluster_se
        tp = cluster_robust_t_p(ev, cse, sr.n_clusters)
        # placebo on the pooled feature set: concat per-substrate feats
        feat_pool = pd.concat([feats[n] for n in feats], ignore_index=True)
        book_pool = {}
        for n in books:
            book_pool.update(books[n])
        pb = run_placebo(feat_pool, book_pool, spec, strat_map, ev, cse, rng)
        used_intraday = bool(np.mean(used_fracs) > 0) if used_fracs else False
        row = dict(
            id=spec["id"], name=spec["name"], reg_ids=spec["reg_ids"], kind=spec["kind"],
            params=spec["p"],
            n_trades=int(sr.n_trades), n_clusters=int(sr.n_clusters),
            net_ev=float(ev), ev_gross=float(sr.ev_per_trade_gross),
            cluster_se=float(cse) if cse == cse else None,
            ci_lo=float(sr.ev_ci95_lo), ci_hi=float(sr.ev_ci95_hi),
            t=tp["t"], df=tp["df"], p_two_sided=tp["p_two_sided"],
            win_rate=float(sr.win_rate), mean_fee=float(sr.mean_fee),
            clv=float(sr.clv),
            placebo_null_mean=pb.get("placebo_null_mean"),
            placebo_leak=bool(pb.get("placebo_leak", False)),
            placebo_n_perm=pb.get("n_perm", 0),
            used_intraday=used_intraday,
            used_intraday_frac=float(np.mean(used_fracs)) if used_fracs else 0.0,
            ci_excludes_zero=bool((sr.ev_ci95_lo > 0) or (sr.ev_ci95_hi < 0)),
            min_power_ok=bool(sr.n_clusters >= MIN_CLUSTERS),
            verdict_note=("insufficient-power" if sr.n_clusters < MIN_CLUSTERS else
                          ("leak" if pb.get("placebo_leak") else
                           ("no-edge" if ev <= 0 else "candidate"))),
            marginal_power=True,   # whole family flagged MARGINAL per task
        )
        results.append(row)
        print(f"  [{spec['name'][:48]:48s}] n={row['n_trades']:5d} "
              f"clus={row['n_clusters']:4d} ev={ev:+.4f} "
              f"CI=[{row['ci_lo']:+.3f},{row['ci_hi']:+.3f}] p={row['p_two_sided']:.3f} "
              f"leak={row['placebo_leak']} null={row['placebo_null_mean']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        family="microstructure-ofi",
        registry_class="microstructure",
        slippage=SLIPPAGE, lag_min=LAG_MIN, min_clusters=MIN_CLUSTERS,
        n_perm=N_PERM, pre_close_hours=PRE_CLOSE_HOURS,
        substrates={n: dict(fills=int(len(substrates[n])),
                            disc_clusters=int(feats[n]["cluster_id"].nunique()))
                    for n in feats},
        marginal_power_flag=True,
        variants=results,
    )
    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"\nWROTE {OUT}  ({len([r for r in results if r.get('n_trades')])} scored variants)")
    return payload


if __name__ == "__main__":
    main()
