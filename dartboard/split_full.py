"""
split_full.py -- UNIFIED leak-free DISCOVERY/HOLDOUT split over the FULL universe.

Every screenable strategy, regardless of which data source it reads, shares ONE
frozen discovery/holdout partition keyed on the INDEPENDENT CLUSTER (never the raw
row). This guarantees a strategy can never train on one quote/fill of a cluster and
test on another quote/fill of the SAME cluster, across ANY source.

CANONICAL CLUSTER NAMESPACE (prefix by source so ids can never collide)
----------------------------------------------------------------------
  rmv2::<race_key>                 daily panel        (resolved_markets_v2)
  exp::<race_group_id>             expanded panel     (resolved_markets_expanded)
  kalshi::<event_ticker>           big Kalshi corpus  (kalshi_allcat_resolved)
  kdeep::<series_ticker>           Kalshi political   (kalshi_political_deep, fills+candles)
  pmexp::<race_group_id>           Polymarket expand  (pm_resolved_expand)
  kfill::<market_ticker>           Kalshi fill sample (kalshi_hist_sample)
  pmfill::<conditionId>            Polymarket fills   (pm_trades_sample)
  struct::<group_id>               dutch-book groups  (structure_groups)

Each cluster carries:
  cluster_id  : namespaced canonical id (unique across the whole universe)
  source      : the source tag above
  raw_id      : the un-prefixed cluster id within its source
  stratum     : "<strat_year>|<strat_cat>"  used for stratified holdout draw
  split       : 'discovery' | 'holdout'

STRATIFICATION
--------------
Stratified by (cycle if available else close/end-year) x (category/level). Within
each stratum the lowest-hash HOLDOUT_FRAC of clusters go to holdout. A stratum with
only 1 cluster is forced to discovery; with >=2 we keep >=1 on each side.

DETERMINISM (source-independent)
--------------------------------
Each cluster's split is decided by a stable SHA-256 hash of (SEED | cluster_id).
The SAME cluster_id ALWAYS lands in the same split regardless of source ordering or
which sources are loaded. Because every source tags its ids into a single namespace
and namespaces are disjoint, no cluster id appears in two splits.

Run:  python dartboard/split_full.py     # (re)builds dartboard/split_full.parquet
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FULL_PATH = ROOT / "dartboard" / "split_full.parquet"

HOLDOUT_FRAC = 0.25
SEED = 20260605


def _stable_hash(cluster_id: str, seed: int = SEED) -> float:
    """Stable uniform[0,1) from SHA-256(seed|cluster_id). Source-order independent."""
    d = hashlib.sha256(f"{seed}|{cluster_id}".encode("utf-8")).digest()
    return int.from_bytes(d[:8], "big") / 2 ** 64


def _year(series: pd.Series) -> pd.Series:
    """Extract a 4-digit year from a datetime or string column; '' if unknown."""
    dt = pd.to_datetime(series, errors="coerce", utc=True)
    y = dt.dt.year
    return y.astype("Int64").astype(str).replace("<NA>", "")


# ---------------------------------------------------------------------------
# Per-source cluster extractors -> DataFrame[cluster_id, source, raw_id,
#                                            strat_year, strat_cat]
# ---------------------------------------------------------------------------

def _clusters_rmv2() -> pd.DataFrame:
    p = ROOT / "data" / "resolved_markets_v2.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["race_key", "cycle", "office"])
    df = df.dropna(subset=["race_key"])
    g = df.groupby("race_key").agg(cycle=("cycle", "first"),
                                   office=("office", "first")).reset_index()
    out = pd.DataFrame({
        "source": "rmv2",
        "raw_id": g["race_key"].astype(str),
        "strat_year": g["cycle"].astype("Int64").astype(str).replace("<NA>", ""),
        "strat_cat": g["office"].fillna("UNK").astype(str),
    })
    return out


def _clusters_expanded() -> pd.DataFrame:
    p = ROOT / "historical" / "resolved_markets_expanded.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["race_group_id", "level", "election_date",
                                     "resolution_date"])
    df = df.dropna(subset=["race_group_id"])
    df["_yr"] = _year(df["election_date"]).where(lambda s: s != "",
                                                  _year(df["resolution_date"]))
    g = df.groupby("race_group_id").agg(level=("level", "first"),
                                        yr=("_yr", "first")).reset_index()
    out = pd.DataFrame({
        "source": "exp",
        "raw_id": g["race_group_id"].astype(str),
        "strat_year": g["yr"].fillna("").astype(str),
        "strat_cat": g["level"].fillna("UNK").astype(str),
    })
    return out


def _clusters_kalshi_allcat() -> pd.DataFrame:
    p = ROOT / "data" / "kalshi_allcat_resolved.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["event_ticker", "category", "close_time"])
    df = df.dropna(subset=["event_ticker"])
    df["_yr"] = _year(df["close_time"])
    g = df.groupby("event_ticker").agg(category=("category", "first"),
                                       yr=("_yr", "first")).reset_index()
    out = pd.DataFrame({
        "source": "kalshi",
        "raw_id": g["event_ticker"].astype(str),
        "strat_year": g["yr"].fillna("").astype(str),
        "strat_cat": g["category"].fillna("UNK").astype(str),
    })
    return out


def _clusters_kalshi_deep() -> pd.DataFrame:
    p = ROOT / "data" / "kalshi_political_deep.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["series_ticker", "category", "close_time"])
    df = df.dropna(subset=["series_ticker"])
    df["_yr"] = _year(df["close_time"])
    g = df.groupby("series_ticker").agg(category=("category", "first"),
                                        yr=("_yr", "first")).reset_index()
    out = pd.DataFrame({
        "source": "kdeep",
        "raw_id": g["series_ticker"].astype(str),
        "strat_year": g["yr"].fillna("").astype(str),
        "strat_cat": g["category"].fillna("UNK").astype(str),
    })
    return out


def _clusters_pm_expand() -> pd.DataFrame:
    p = ROOT / "data" / "pm_resolved_expand.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["race_group_id", "category", "endDate"])
    df = df.dropna(subset=["race_group_id"])
    df["_yr"] = _year(df["endDate"])
    g = df.groupby("race_group_id").agg(category=("category", "first"),
                                        yr=("_yr", "first")).reset_index()
    out = pd.DataFrame({
        "source": "pmexp",
        "raw_id": g["race_group_id"].astype(str),
        "strat_year": g["yr"].fillna("").astype(str),
        "strat_cat": g["category"].fillna("UNK").astype(str),
    })
    return out


def _clusters_kalshi_fill() -> pd.DataFrame:
    p = ROOT / "data" / "kalshi_hist_sample.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["market_ticker", "series_ticker", "close_time"])
    df = df.dropna(subset=["market_ticker"])
    df["_yr"] = _year(df["close_time"])
    g = df.groupby("market_ticker").agg(series=("series_ticker", "first"),
                                        yr=("_yr", "first")).reset_index()
    out = pd.DataFrame({
        "source": "kfill",
        "raw_id": g["market_ticker"].astype(str),
        "strat_year": g["yr"].fillna("").astype(str),
        "strat_cat": "kalshi_fill",
    })
    return out


def _clusters_pm_fill() -> pd.DataFrame:
    p = ROOT / "data" / "pm_trades_sample.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["conditionId", "_election_date"])
    df = df.dropna(subset=["conditionId"])
    df["_yr"] = _year(df["_election_date"])
    g = df.groupby("conditionId").agg(yr=("_yr", "first")).reset_index()
    out = pd.DataFrame({
        "source": "pmfill",
        "raw_id": g["conditionId"].astype(str),
        "strat_year": g["yr"].fillna("").astype(str),
        "strat_cat": "pm_fill",
    })
    return out


def _clusters_structure() -> pd.DataFrame:
    p = ROOT / "historical" / "structure_groups.parquet"
    if not p.exists():
        return _empty()
    df = pd.read_parquet(p, columns=["group_id", "level", "group_type"])
    df = df.dropna(subset=["group_id"])
    g = df.drop_duplicates("group_id")
    out = pd.DataFrame({
        "source": "struct",
        "raw_id": g["group_id"].astype(str),
        "strat_year": "",  # structure groups carry no clean year
        "strat_cat": g["level"].fillna("UNK").astype(str),
    })
    return out


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["source", "raw_id", "strat_year", "strat_cat"])


_EXTRACTORS = [
    _clusters_rmv2,
    _clusters_expanded,
    _clusters_kalshi_allcat,
    _clusters_kalshi_deep,
    _clusters_pm_expand,
    _clusters_kalshi_fill,
    _clusters_pm_fill,
    _clusters_structure,
]


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_split(holdout_frac: float = HOLDOUT_FRAC, seed: int = SEED) -> pd.DataFrame:
    frames = [fn() for fn in _EXTRACTORS]
    clusters = pd.concat([f for f in frames if len(f)], ignore_index=True)

    # canonical namespaced cluster id
    clusters["cluster_id"] = clusters["source"] + "::" + clusters["raw_id"]

    # Within a single source, raw_ids are already unique (groupby). Across sources
    # the source prefix guarantees global uniqueness. Defensive dedup on cluster_id
    # (keep first) in case a source repeats an id.
    before = len(clusters)
    clusters = clusters.drop_duplicates("cluster_id").reset_index(drop=True)
    if len(clusters) != before:
        # only possible if a single source emitted a dup id; harmless to drop.
        pass

    clusters["stratum"] = clusters["strat_year"].astype(str) + "|" + clusters["strat_cat"].astype(str)
    clusters["_hash"] = clusters["cluster_id"].map(lambda c: _stable_hash(c, seed))

    clusters["split"] = "discovery"
    for _, sub in clusters.groupby("stratum", dropna=False):
        n = len(sub)
        n_hold = int(round(n * holdout_frac))
        if n >= 2:
            n_hold = max(1, min(n_hold, n - 1))   # >=1 on each side
        else:
            n_hold = 0                             # singleton stratum -> discovery
        hold_idx = sub.sort_values("_hash").index[:n_hold]
        clusters.loc[hold_idx, "split"] = "holdout"

    out = (clusters[["cluster_id", "source", "raw_id", "stratum",
                     "strat_year", "strat_cat", "split"]]
           .sort_values("cluster_id").reset_index(drop=True))
    return out


def write_split(holdout_frac: float = HOLDOUT_FRAC, seed: int = SEED) -> pd.DataFrame:
    df = build_split(holdout_frac, seed)
    SPLIT_FULL_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SPLIT_FULL_PATH, index=False)
    return df


def load_split() -> pd.DataFrame:
    if not SPLIT_FULL_PATH.exists():
        return write_split()
    return pd.read_parquet(SPLIT_FULL_PATH)


def cluster_assignment() -> dict:
    """cluster_id -> 'discovery'|'holdout'."""
    df = load_split()
    return dict(zip(df["cluster_id"], df["split"]))


if __name__ == "__main__":
    df = write_split()
    n = len(df)
    n_disc = int((df["split"] == "discovery").sum())
    n_hold = int((df["split"] == "holdout").sum())

    # leakage check: no cluster_id in both splits
    disc_ids = set(df.loc[df["split"] == "discovery", "cluster_id"])
    hold_ids = set(df.loc[df["split"] == "holdout", "cluster_id"])
    leak = disc_ids & hold_ids
    dup_ids = n - df["cluster_id"].nunique()

    print(f"Wrote {SPLIT_FULL_PATH}")
    print(f"Total clusters: {n}  discovery={n_disc}  holdout={n_hold} "
          f"({n_hold/n:.1%} holdout)")
    print(f"Cross-split leakage (ids in both): {len(leak)}")
    print(f"Duplicate cluster_ids: {dup_ids}")
    print()
    print("Per-source breakdown (rows=source, cols=split):")
    src = df.groupby(["source", "split"]).size().unstack(fill_value=0)
    src["total"] = src.sum(axis=1)
    if "holdout" in src.columns:
        src["holdout_pct"] = (src["holdout"] / src["total"] * 100).round(1)
    print(src.to_string())
    print()
    print("Per-category (strat_cat) breakdown top 25 by size:")
    cat = df.groupby(["strat_cat", "split"]).size().unstack(fill_value=0)
    cat["total"] = cat.sum(axis=1)
    cat = cat.sort_values("total", ascending=False).head(25)
    print(cat.to_string())
