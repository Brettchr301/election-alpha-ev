"""
MARKET RELATIONSHIP GRAPH builder.

Produces arb2/data/market_groups.parquet: one row per (group_id, member market_uid),
tagging each logically-related election-market set with its consistency constraint:

  (1) MUTEX        - mutually-exclusive multi-candidate set (one nomination/seat),
                     YES prices should sum to ~1. Sourced from Polymarket EVENT
                     groupings with neg_risk=1 (the venue's own "exactly one wins" flag).
  (2) CONDITIONAL  - nomination -> general -> presidency nesting for the SAME
                     candidate/cycle. Logical bound P(pres) <= P(nominee).
  (3) HEAD2HEAD    - "A vs B" matchup markets vs their component standalone markets.
  (4) CROSSVENUE   - same race priced on >=2 REAL-MONEY venues (Polymarket vs PredictIt)
                     at the same time.

Every member is joined to its price time series by market_uid. Manifold (play money)
is EXCLUDED from cross-venue real-money groups.

Sources:
  - arb2/../data/nat_polymarket.parquet      (price series, market_uid='poly:ID', carries question)
  - arb2/../data/nat_arbdb_github.parquet     (price series, real PM, race_id)
  - arb2/../data/nat_other.parquet            (price series, predictit/manifold, race_id)
  - OneDrive polymarket_huggingface_dump/markets.parquet  (EVENT groupings + neg_risk)
  - OneDrive election_arb.db market_contracts (race->platform mapping for cross-venue)

market_uid is the canonical join key into the price series files.
"""
import os, re
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # election-alpha-ev
DATA = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(HERE, "data")
os.makedirs(OUT_DIR, exist_ok=True)
OUT = os.path.join(OUT_DIR, "market_groups.parquet")

HF = r"~\OneDrive\Documents\polymarket_huggingface_dump\markets.parquet"
DB = r"~\OneDrive\Documents\election_arb.db"

REAL_VENUE_FAMILIES = {"polymarket", "predictit", "kalshi"}   # NOT manifold


def venue_family(p):
    p = str(p)
    if p.startswith("polymarket"):
        return "polymarket"
    return p


# ---------------------------------------------------------------------------
# Load price series (the universe we can actually join prices to)
# ---------------------------------------------------------------------------
def load_prices():
    npm = pd.read_parquet(os.path.join(DATA, "nat_polymarket.parquet"))
    arb = pd.read_parquet(os.path.join(DATA, "nat_arbdb_github.parquet"))
    oth = pd.read_parquet(os.path.join(DATA, "nat_other.parquet"))

    npm = npm.rename(columns={})
    npm["market_uid"] = npm["market_uid"].astype(str)
    arb["market_uid"] = arb["platform_market_id"].astype(str)
    oth["market_uid"] = oth["platform_market_id"].astype(str)
    return npm, arb, oth


# ---------------------------------------------------------------------------
# (1) MUTEX + (2) CONDITIONAL + (3) HEAD2HEAD  from Polymarket EVENT groupings
# ---------------------------------------------------------------------------
def build_polymarket_structure(npm):
    q = (npm[["market_uid", "question", "office", "state", "cycle", "election_date"]]
         .drop_duplicates("market_uid").copy())

    hf = pd.read_parquet(HF, columns=["question", "event_id", "event_title",
                                      "neg_risk", "answer1", "answer2", "end_date"])
    # one HF row per question (some questions repeat; take first event)
    hf1 = hf.drop_duplicates("question")
    m = q.merge(hf1, on="question", how="left")
    m = m.dropna(subset=["event_id"]).copy()
    m["event_id"] = m["event_id"].astype("int64")
    m["event_title"] = m["event_title"].fillna("")

    rows = []

    # ---- (1) MUTEX: neg_risk events with >=2 members ----
    ev = m.groupby("event_id").agg(
        event_title=("event_title", "first"),
        neg=("neg_risk", "max"),
        cycle=("cycle", "first"),
        office=("office", "first"),
        state=("state", "first"),
        n=("market_uid", "count"),
    ).reset_index()

    mutex_events = ev[(ev["neg"] == 1) & (ev["n"] >= 2)]
    for _, e in mutex_events.iterrows():
        members = m[m["event_id"] == e.event_id]["market_uid"].tolist()
        gid = f"MUTEX:evt{e.event_id}"
        for u in members:
            rows.append(dict(group_id=gid, group_type="MUTEX", market_uid=u,
                             constraint="sum_to_one", event_id=int(e.event_id),
                             event_title=e.event_title, cycle=e.cycle,
                             office=e.office, state=e.state,
                             role="candidate", group_size=int(e.n)))

    # ---- stage tagging for conditional nesting ----
    ti = ev["event_title"].str.lower()
    ev["stage"] = "other"
    ev.loc[ti.str.contains("nomin|primary", regex=True), "stage"] = "nomination"
    ev.loc[ti.str.contains("general|gubernatorial|senate election|house seat|"
                           "governor|mayoral general|congressional", regex=True), "stage"] = "general"
    ev.loc[ti.str.contains("president", regex=True), "stage"] = "presidency"

    # ---- (2) CONDITIONAL/NESTED: candidate appears across stages, same cycle ----
    # extract a candidate name token from each member question
    def cand_name(qtext):
        s = str(qtext)
        mm = re.match(r"^will\s+([A-Z][a-zA-Z.\-']+(?:\s+[A-Z][a-zA-Z.\-']+){0,2})\s+win",
                      s, flags=re.I)
        if mm:
            return mm.group(1).strip().lower()
        return None

    mm = m.merge(ev[["event_id", "stage", "cycle"]].rename(columns={"cycle": "cyc"}),
                 on="event_id", how="left")
    mm["cand"] = mm["question"].map(cand_name)
    nest_src = mm[mm["stage"].isin(["nomination", "general", "presidency"])
                  & mm["cand"].notna()].copy()

    cond_count = 0
    for (cyc, cand), grp in nest_src.groupby(["cycle", "cand"]):
        stages = set(grp["stage"])
        if len(stages & {"nomination", "general", "presidency"}) >= 2:
            gid = f"COND:{cyc}:{cand.replace(' ','_')}"
            cond_count += 1
            for _, r in grp.iterrows():
                rows.append(dict(group_id=gid, group_type="CONDITIONAL",
                                 market_uid=r.market_uid,
                                 constraint="P(pres)<=P(nominee); chain bound",
                                 event_id=int(r.event_id), event_title=r.event_title,
                                 cycle=cyc, office=r.office, state=r.state,
                                 role=r.stage, group_size=len(grp)))

    # ---- (3) HEAD2HEAD: "A vs B" matchup markets + their component standalones ----
    ql = m["question"].str.lower()
    tl = m["event_title"].str.lower()
    h2h_mask = (ql.str.contains(r"\bvs\.?\b|\bbeat\b|\bdefeat\b|head[- ]to[- ]head", regex=True)
                | tl.str.contains(r"\bvs\.?\b", regex=True))
    h2h = m[h2h_mask].copy()
    h2h_count = 0
    for eid, grp in h2h.groupby("event_id"):
        gid = f"H2H:evt{int(eid)}"
        h2h_count += 1
        for _, r in grp.iterrows():
            rows.append(dict(group_id=gid, group_type="HEAD2HEAD",
                             market_uid=r.market_uid,
                             constraint="matchup vs component standalones",
                             event_id=int(eid), event_title=r.event_title,
                             cycle=r.cycle, office=r.office, state=r.state,
                             role="matchup", group_size=len(grp)))

    return rows, len(mutex_events), cond_count, h2h_count, ev


# ---------------------------------------------------------------------------
# (4) CROSS-VENUE: same race on >=2 real-money venues, joinable to price series
# ---------------------------------------------------------------------------
def build_crossvenue(arb, oth):
    cols = ["race_id", "platform", "market_uid", "race_type", "state", "cycle"]
    a = arb[cols].copy()
    o = oth[cols].copy()
    allp = pd.concat([a, o], ignore_index=True)
    allp["fam"] = allp["platform"].map(venue_family)
    allp_real = allp[allp["fam"].isin(REAL_VENUE_FAMILIES)].copy()

    # race_ids with >=2 distinct real venue families
    fam_by_race = allp_real.groupby("race_id")["fam"].apply(lambda s: set(s))
    xv_races = fam_by_race[fam_by_race.apply(len) >= 2].index.tolist()

    rows = []
    for rid in xv_races:
        sub = allp_real[allp_real["race_id"] == rid]
        fams = sorted(set(sub["fam"]))
        gid = f"XVENUE:race{rid}"
        # one row per market_uid in the race (dedupe uid)
        for u, urow in sub.drop_duplicates("market_uid").iterrows():
            rows.append(dict(group_id=gid, group_type="CROSSVENUE",
                             market_uid=urow.market_uid,
                             constraint="same race, same outcome side, different venue",
                             event_id=-1,
                             event_title=f"race {rid}: {'+'.join(fams)}",
                             cycle=urow.cycle, office=urow.race_type, state=urow.state,
                             role=urow.fam, group_size=len(sub.drop_duplicates("market_uid"))))
    return rows, len(xv_races)


def main():
    npm, arb, oth = load_prices()

    poly_rows, n_mutex, n_cond, n_h2h, ev = build_polymarket_structure(npm)
    xv_rows, n_xv = build_crossvenue(arb, oth)

    all_rows = poly_rows + xv_rows
    g = pd.DataFrame(all_rows)

    # ---- validate every member joins to a price series by market_uid ----
    uids_price = set(npm["market_uid"]) | set(arb["market_uid"]) | set(oth["market_uid"])
    g["price_joinable"] = g["market_uid"].isin(uids_price)
    g.to_parquet(OUT, index=False)

    # ---- price series sizes per uid (for reporting) ----
    def series_len(df, col="market_uid"):
        return df.groupby(col).size()
    plen = pd.concat([series_len(npm), series_len(arb), series_len(oth)])
    plen = plen.groupby(level=0).sum()

    # ===================== REPORT =====================
    print("=" * 70)
    print("MARKET RELATIONSHIP GRAPH  ->  arb2/data/market_groups.parquet")
    print("=" * 70)
    print(f"total (group_id, member) rows : {len(g):,}")
    print(f"distinct groups               : {g['group_id'].nunique():,}")
    print(f"distinct member market_uids   : {g['market_uid'].nunique():,}")
    print(f"members price-joinable        : {g['price_joinable'].sum():,} / {len(g):,}")
    print()

    for gt in ["MUTEX", "CONDITIONAL", "HEAD2HEAD", "CROSSVENUE"]:
        sub = g[g["group_type"] == gt]
        if len(sub) == 0:
            print(f"[{gt}] 0 groups"); continue
        ngroups = sub["group_id"].nunique()
        nmembers = len(sub)
        sizes = sub.groupby("group_id")["market_uid"].nunique()
        cycles = sorted(sub["cycle"].dropna().unique().tolist())
        offices = sorted(set(str(o) for o in sub["office"].dropna().unique()))
        joinable = sub["price_joinable"].sum()
        print(f"[{gt}]")
        print(f"   groups            : {ngroups}")
        print(f"   members           : {nmembers}  (price-joinable {joinable})")
        print(f"   group size min/med/max : {sizes.min()}/{int(sizes.median())}/{sizes.max()}")
        print(f"   cycles            : {cycles}")
        print(f"   offices           : {offices}")
        print()

    print("-" * 70)
    print("STAGE COVERAGE among Polymarket events (for nesting):")
    print(ev["stage"].value_counts().to_string())
    print("-" * 70)
    print(f"raw counts: MUTEX groups={n_mutex}  CONDITIONAL groups={n_cond}  "
          f"HEAD2HEAD groups={n_h2h}  CROSSVENUE races={n_xv}")
    print(f"wrote: {OUT}")
    return g


if __name__ == "__main__":
    main()
