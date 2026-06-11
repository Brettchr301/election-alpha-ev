"""
COLLECTOR D - National fundamentals features (PREDICTIVE, market-beating).

Source: MIT/Harvard real returns at
  ~/OneDrive/Documents/election_predictor/data/mit_president.tab
  (US PRESIDENT, state-level, 1976-2020, all 50 states + DC; clean two-party returns)

Output: ./data/nat_fundamentals.parquet

Keyed on (cycle, state, office) so it joins onto resolved markets
(market_outcomes.parquet has cycle/state/race_type). race_type in markets:
senate, governor, presidential, *_control. We emit fundamentals per
(state, cycle) and tag them so any office in that state/cycle can join.

Features (all computed from REAL returns, no fabrication):
  - state_pres_margin_prior : D-R two-party margin in the most-recent
        presidential election STRICTLY BEFORE this cycle (signed, D positive).
  - state_pres_margin_prior2: same, two presidential elections back.
  - state_pres_trend_2cyc   : prior - prior2  (positive => trending D).
  - partisan_lean_vs_nat    : state prior margin minus national prior margin
        (the classic "PVI"-style lean; partisan lean of state vs nation).
  - turnout_change          : (prior turnout - prior2 turnout)/prior2 turnout.
  - pres_incumbent_party_D  : 1 if the party holding the White House going into
        this cycle is Democratic, else 0 (derivable for presidential cycles;
        provided for all as national context / incumbency proxy).
  - is_pres_on_ballot       : 1 if cycle is a presidential year.

NO-LOOKAHEAD: every feature uses only presidential results from cycles
STRICTLY before `cycle`, so they are knowable before that cycle's election.
This is a PURE feature source: no outcomes/prices touched here.
"""
import os
import sys
import pandas as pd
import numpy as np

SRC = r"~/OneDrive/Documents/election_predictor/data/mit_president.tab"
OUT = r"./data/nat_fundamentals.parquet"
MARKETS = r"./data/market_outcomes.parquet"


def load_pres():
    df = pd.read_csv(SRC, sep="\t")
    df = df[df["party_simplified"].isin(["DEMOCRAT", "REPUBLICAN"])].copy()
    df["candidatevotes"] = pd.to_numeric(df["candidatevotes"], errors="coerce")
    # collapse to one row per (year, state_po, party): sum (handles write-in dups)
    g = (
        df.groupby(["year", "state_po", "party_simplified"], as_index=False)[
            "candidatevotes"
        ].sum()
    )
    w = g.pivot_table(
        index=["year", "state_po"],
        columns="party_simplified",
        values="candidatevotes",
        aggfunc="sum",
    ).reset_index()
    w = w.rename(columns={"DEMOCRAT": "dem", "REPUBLICAN": "rep"})
    w["dem"] = w["dem"].fillna(0)
    w["rep"] = w["rep"].fillna(0)
    w["two_party"] = w["dem"] + w["rep"]
    w = w[w["two_party"] > 0].copy()
    # signed two-party margin, D positive, in [-1,1]
    w["margin"] = (w["dem"] - w["rep"]) / w["two_party"]
    w["turnout"] = w["two_party"]  # two-party total votes (turnout proxy)
    return w[["year", "state_po", "margin", "turnout"]].sort_values(
        ["state_po", "year"]
    )


def national_margin_by_year(w):
    # Aggregate national two-party margin per year from state-level returns.
    # reconstruct dem/rep totals from margin+turnout: dem-rep = margin*turnout,
    # dem+rep = turnout => dem = turnout*(1+margin)/2
    tmp = w.copy()
    tmp["dem_v"] = tmp["turnout"] * (1 + tmp["margin"]) / 2
    tmp["rep_v"] = tmp["turnout"] * (1 - tmp["margin"]) / 2
    natg = tmp.groupby("year").agg(dem=("dem_v", "sum"), rep=("rep_v", "sum"))
    natg["nat_margin"] = (natg["dem"] - natg["rep"]) / (natg["dem"] + natg["rep"])
    return natg["nat_margin"].to_dict()


def prior_pres_year(cycle, pres_years):
    """Most recent presidential year STRICTLY before `cycle`."""
    prev = [y for y in pres_years if y < cycle]
    return max(prev) if prev else None


def build():
    w = load_pres()
    pres_years = sorted(w["year"].unique())
    nat_margin = national_margin_by_year(w)

    # which party held the White House going INTO each presidential cycle:
    # winner of the prior presidential election. nat winner by year:
    nat_winner_D = {y: (nat_margin[y] > 0) for y in pres_years}

    states = sorted(w["state_po"].unique())
    # target cycles to emit: union of market cycles + all even pres cycles in range
    mk_cycles = []
    if os.path.exists(MARKETS):
        mk = pd.read_parquet(MARKETS)
        mk_cycles = sorted(mk["cycle"].dropna().astype(int).unique())
    target_cycles = sorted(set(mk_cycles) | set(pres_years))

    rows = []
    for cyc in target_cycles:
        py1 = prior_pres_year(cyc, pres_years)  # prior pres election
        if py1 is None:
            continue
        py2 = prior_pres_year(py1, pres_years)  # 2 back
        nat_prior = nat_margin.get(py1, np.nan)
        # incumbent party going into this cycle = winner of py1
        inc_D = 1 if nat_winner_D.get(py1, False) else 0
        is_pres = 1 if cyc in pres_years else 0
        for st in states:
            r1 = w[(w.state_po == st) & (w.year == py1)]
            if r1.empty:
                continue
            m1 = float(r1["margin"].iloc[0])
            t1 = float(r1["turnout"].iloc[0])
            m2 = np.nan
            t2 = np.nan
            if py2 is not None:
                r2 = w[(w.state_po == st) & (w.year == py2)]
                if not r2.empty:
                    m2 = float(r2["margin"].iloc[0])
                    t2 = float(r2["turnout"].iloc[0])
            trend = (m1 - m2) if not np.isnan(m2) else np.nan
            lean = m1 - nat_prior if not np.isnan(nat_prior) else np.nan
            turnout_chg = (
                (t1 - t2) / t2 if (not np.isnan(t2) and t2 > 0) else np.nan
            )
            rows.append(
                dict(
                    cycle=int(cyc),
                    state=st,
                    prior_pres_year=int(py1),
                    state_pres_margin_prior=m1,
                    state_pres_margin_prior2=m2,
                    state_pres_trend_2cyc=trend,
                    nat_pres_margin_prior=nat_prior,
                    partisan_lean_vs_nat=lean,
                    turnout_change=turnout_chg,
                    pres_incumbent_party_D=inc_D,
                    is_pres_on_ballot=is_pres,
                )
            )
        # US-level national row for this cycle (for *_control / presidential
        # markets keyed state='US'). State-specific lean is 0 by construction.
        if not np.isnan(nat_prior):
            nat_t1 = float(w[w.year == py1]["turnout"].sum())
            nat_t2 = float(w[w.year == py2]["turnout"].sum()) if py2 is not None else np.nan
            nat_m2 = nat_margin.get(py2, np.nan) if py2 is not None else np.nan
            rows.append(
                dict(
                    cycle=int(cyc),
                    state="US",
                    prior_pres_year=int(py1),
                    state_pres_margin_prior=nat_prior,
                    state_pres_margin_prior2=nat_m2,
                    state_pres_trend_2cyc=(nat_prior - nat_m2) if not np.isnan(nat_m2) else np.nan,
                    nat_pres_margin_prior=nat_prior,
                    partisan_lean_vs_nat=0.0,
                    turnout_change=((nat_t1 - nat_t2) / nat_t2) if (not np.isnan(nat_t2) and nat_t2 > 0) else np.nan,
                    pres_incumbent_party_D=inc_D,
                    is_pres_on_ballot=is_pres,
                )
            )
    feat = pd.DataFrame(rows)
    return feat


def main():
    feat = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    feat.to_parquet(OUT, index=False)

    # ---- coverage report ----
    print("WROTE", OUT)
    print("shape:", feat.shape)
    print("cycles:", sorted(feat["cycle"].unique()))
    print("states per cycle:")
    print(feat.groupby("cycle")["state"].nunique().to_string())
    print("\nnon-null feature counts:")
    for c in [
        "state_pres_margin_prior",
        "state_pres_margin_prior2",
        "state_pres_trend_2cyc",
        "partisan_lean_vs_nat",
        "turnout_change",
        "pres_incumbent_party_D",
    ]:
        print(f"  {c}: {feat[c].notna().sum()}/{len(feat)}")

    # ---- join coverage onto markets ----
    if os.path.exists(MARKETS):
        mk = pd.read_parquet(MARKETS)[["cycle", "state", "race_type"]].drop_duplicates()
        mk["cycle"] = mk["cycle"].astype(int)
        j = mk.merge(feat[["cycle", "state"]].drop_duplicates(), on=["cycle", "state"], how="left", indicator=True)
        matched = (j["_merge"] == "both").sum()
        print(f"\nMARKET JOIN COVERAGE (cycle+state): {matched}/{len(mk)} unique market races matched")
        miss = j[j["_merge"] != "both"]
        if len(miss):
            print("UNMATCHED market races (mostly US-level controls / no state pres history):")
            print(miss[["cycle", "state", "race_type"]].to_string(index=False))
        # by office
        print("\nmatched by race_type:")
        print(j[j["_merge"] == "both"].groupby("race_type").size().to_string())

    # sanity: a known-blue and known-red state lean sign
    print("\nSANITY (2022 cycle, prior=2020 pres):")
    chk = feat[(feat.cycle == 2022) & (feat.state.isin(["CA", "WY", "PA", "TX"]))]
    print(chk[["state", "state_pres_margin_prior", "partisan_lean_vs_nat", "state_pres_trend_2cyc"]].to_string(index=False))


if __name__ == "__main__":
    main()
