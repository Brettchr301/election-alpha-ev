"""
split.py -- Pre-registered DISCOVERY vs HOLDOUT race-CLUSTER split.

The dartboard's single most important leakage guard: a FIXED, SEEDED, stratified
holdout of race CLUSTERS that is NEVER touched during strategy screening or
refinement. Every dart reads the IDENTICAL split from split.parquet so the
leaderboard is comparable and the holdout stays clean.

CLUSTER = race_key (a race, e.g. "RACE|2022|GOVERNOR|AZ"). All daily quotes and
all venues for the same race fall in the same cluster, so a strategy can never
train on one quote of a race and test on another quote of the same race.

HOLDOUT = a fixed 25% of clusters, drawn with a fixed seed, STRATIFIED by cycle
(so each election cycle contributes ~25% of its clusters to the holdout). The
remaining 75% is DISCOVERY -- the only data screening/refinement may see.

Temporal strategies additionally get a WALK-FORWARD-by-cycle helper (train on
cycles < C, test on cycle C) via walk_forward_folds(). Walk-forward is applied
WITHIN discovery for tuning; the holdout clusters are still held out.

Run:  python dartboard/split.py        # (re)builds dartboard/split.parquet
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATH = ROOT / "dartboard" / "split.parquet"

HOLDOUT_FRAC = 0.25
SEED = 20260605
CLUSTER_COL = "race_key"   # canonical cluster key in resolved_markets_v2


def _source_clusters() -> pd.DataFrame:
    """One row per cluster: race_key + its cycle (for stratification)."""
    rm = pd.read_parquet(ROOT / "data" / "resolved_markets_v2.parquet",
                         columns=[CLUSTER_COL, "cycle"])
    g = (rm.dropna(subset=[CLUSTER_COL])
           .groupby(CLUSTER_COL)["cycle"].first()
           .reset_index())
    g["cycle"] = g["cycle"].astype("Int64")
    return g


def build_split(holdout_frac: float = HOLDOUT_FRAC, seed: int = SEED) -> pd.DataFrame:
    """Build the deterministic, cycle-stratified cluster split.

    Determinism does NOT rely on row order: each cluster gets a stable hash of
    (seed, race_key) -> uniform[0,1); within each cycle the lowest-hash 25% of
    clusters go to HOLDOUT. Re-running on a superset/reorder of clusters yields
    the same assignment for any cluster already present (modulo the per-cycle
    rank cutoff shifting only as new clusters enter that cycle).
    """
    clusters = _source_clusters().copy()

    def _h(rk: str) -> float:
        d = hashlib.sha256(f"{seed}|{rk}".encode()).digest()
        return int.from_bytes(d[:8], "big") / 2**64

    clusters["_hash"] = clusters[CLUSTER_COL].map(_h)
    clusters["split"] = "discovery"
    for cyc, sub in clusters.groupby("cycle", dropna=False):
        n = len(sub)
        n_hold = int(round(n * holdout_frac))
        if n >= 2:
            n_hold = max(1, min(n_hold, n - 1))   # keep >=1 in each side
        else:
            n_hold = 0                             # singleton cycle -> discovery
        hold_idx = sub.sort_values("_hash").index[:n_hold]
        clusters.loc[hold_idx, "split"] = "holdout"
    out = clusters[[CLUSTER_COL, "cycle", "split"]].sort_values(CLUSTER_COL).reset_index(drop=True)
    return out


def write_split(holdout_frac: float = HOLDOUT_FRAC, seed: int = SEED) -> pd.DataFrame:
    df = build_split(holdout_frac, seed)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SPLIT_PATH, index=False)
    return df


def load_split() -> pd.DataFrame:
    """Load the persisted split; build+persist it if missing."""
    if not SPLIT_PATH.exists():
        return write_split()
    return pd.read_parquet(SPLIT_PATH)


def cluster_assignment() -> dict:
    """race_key -> 'discovery'|'holdout'."""
    df = load_split()
    return dict(zip(df[CLUSTER_COL], df["split"]))


def walk_forward_folds(cycles: list[int] | None = None) -> list[tuple[list[int], int]]:
    """Expanding-window walk-forward folds by cycle.

    Returns [(train_cycles, test_cycle), ...] where train_cycles = all cycles
    strictly before test_cycle. Only cycles with >=1 cluster are used.
    """
    df = load_split()
    if cycles is None:
        cycles = sorted(int(c) for c in df["cycle"].dropna().unique())
    cycles = sorted(set(int(c) for c in cycles))
    folds = []
    for i, c in enumerate(cycles):
        train = cycles[:i]
        if train:
            folds.append((train, c))
    return folds


if __name__ == "__main__":
    df = write_split()
    summary = df.groupby(["cycle", "split"]).size().unstack(fill_value=0)
    n_disc = int((df["split"] == "discovery").sum())
    n_hold = int((df["split"] == "holdout").sum())
    print(f"Wrote {SPLIT_PATH}")
    print(f"Total clusters: {len(df)}  discovery={n_disc}  holdout={n_hold} "
          f"({n_hold/len(df):.1%})")
    print("\nBy cycle (rows=cycle, cols=split):")
    print(summary.to_string())
