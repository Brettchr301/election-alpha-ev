"""
Self-contained fundamentals signal from raw MIT presidential returns.

Builds a per-(state, cycle) "partisan lean" = most-recent prior presidential
two-party Democratic margin (year strictly < cycle, so no leakage). This is the
classic structural predictor for down-ballot senate/governor outcomes.

Reads ONLY raw files under election_predictor/data. Does NOT import any
election_predictor modules. Skips the corrupted pa_2022_general_REAL.csv.
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path

EP_DATA = Path(r"~/OneDrive/Documents/election_predictor/data")
MIT_PRES = EP_DATA / "mit_president.tab"


def load_state_pres_margins() -> pd.DataFrame:
    """Return tidy frame: year, state_po, dem_margin (two-party-share margin).

    dem_margin = (Dem votes - Rep votes) / total votes, state level, per pres year.
    Source: MIT Election Lab 1976-2020 state presidential returns (raw .tab).
    """
    df = pd.read_csv(MIT_PRES, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    for c in ("state_po", "party_simplified"):
        df[c] = df[c].astype(str).str.strip().str.strip('"')
    sub = df[df.party_simplified.isin(["DEMOCRAT", "REPUBLICAN"])].copy()
    grp = (
        sub.groupby(["year", "state_po", "party_simplified"])["candidatevotes"]
        .sum()
        .unstack("party_simplified")
    )
    tot = df.groupby(["year", "state_po"])["totalvotes"].first()
    grp["tot"] = tot
    grp["dem_margin"] = (grp["DEMOCRAT"] - grp["REPUBLICAN"]) / grp["tot"]
    out = grp.reset_index()[["year", "state_po", "dem_margin"]]
    return out


def lean_for(margins: pd.DataFrame, state: str, cycle: int) -> float | None:
    """Most recent presidential dem_margin with year < cycle (leakage-free)."""
    if state is None or state == "US":
        return None
    cand = margins[(margins.state_po == state) & (margins.year < cycle)]
    if cand.empty:
        return None
    row = cand.sort_values("year").iloc[-1]
    return float(row.dem_margin)


def attach_lean(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'state_lean' (prior-cycle pres dem margin) to a frame with state, cycle."""
    margins = load_state_pres_margins()
    df = df.copy()
    df["state_lean"] = [
        lean_for(margins, s, c) for s, c in zip(df["state"], df["cycle"])
    ]
    return df


if __name__ == "__main__":
    m = load_state_pres_margins()
    print("margins frame:", m.shape, "years", sorted(m.year.unique()))
    for s, c in [("PA", 2022), ("OH", 2024), ("GA", 2020), ("MT", 2018)]:
        print(s, c, "lean=", lean_for(m, s, c))
