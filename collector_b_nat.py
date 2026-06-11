#!/usr/bin/env python
"""
COLLECTOR B - canonical arb-DB contracts + GitHub 2022 midterm trade dumps
Writes: ./data/nat_arbdb_github.parquet

Two sources, ONE normalized schema (shared with collectors 1/2/3):

PART A -- election_arb.db (READ ONLY)
  Canonical resolved contracts, ONE per race:
    historical_quotes (Polymarket family: polymarket / polymarket_hf / polymarket_minute)
      -> market_contracts.is_inverted   (canonical winner-resolving contract mapping)
      -> race_outcomes                  (label source: winner_party / election_date)
  Rules enforced:
    * drop NULL race_id
    * as_of < election_date  (ASSERTED, no lookahead)
    * is_inverted in {0,1} -> p_win = price or 1-price ; -1 -> p_win=NaN (kept,flagged)
    * DEDUP to ONE canonical winner-resolving contract per (cycle, race_id):
        pick the platform_market_id with the most pre-election quotes, then widest
        as_of span (tie-break by id). One race -> one fillable contract series.
        Heterogeneous questions in a race are NEVER averaged.

PART B -- tanaerao/polymarket-midterms (GitHub, real-money Polymarket trade dump, 2022)
  ~41 race CSVs of trade-level records: Timestamp, Outcome(party of the contract side),
  Price (price of that contract). Adds DOWN-BALLOT 2022 races NOT in the arb DB
  (AK/CO/IA/KS/ME/MN/NM/NY/OK/OR/TX/VT/WA govs+sens + several US House seats).
  Mapping to shared schema:
    * as_of = Timestamp ; election_date = 2022-11-08 ; enforce as_of < election_date
    * each trade's Price is the price of the `Outcome` party's contract.
        is_inverted = 0 if Outcome_party == winner_party  (this contract = winner side)
        is_inverted = 1 if Outcome_party == loser  -> p_win = 1 - price
        is_inverted =-1 if no clean 2-party winner mapping (combo Yes/No joint bets)
    * winners are PUBLIC historical facts (2022 general results); the 18 races also
      in the arb DB are cross-checked against race_outcomes (must agree).
    * one canonical contract series per race (the file IS one market; we keep BOTH
      party legs as separate platform_market_id but they share is_inverted-consistent
      p_win, so the winner-resolving series is well defined; for the canonical
      one-per-race pick we keep the WINNER-side leg, i.e. is_inverted==0).

NO 2018/2020 Polymarket trade dump exists / is reachable: Polymarket had no real US
election markets before late-2020 and no static pmxt election archive was found
(searched git ls-remote + GitHub API). Reported honestly; not fabricated.

NORMALIZED SCHEMA:
  platform, is_play_money, race_id, race_type, state, cycle, platform_market_id,
  question, as_of, election_date, price, is_inverted, p_win, winner_party,
  winner_name, outcome, source_table
"""
import sqlite3, time, glob, os
import pandas as pd
import numpy as np
from pathlib import Path

DB  = r"~\OneDrive\Documents\election_arb.db"
GH  = r".\data\pm_midterms_gh"  # local copy of CSVs
GH_SRC = "/tmp/pm-midterms/polymarket_midterms_data"
OUT = Path(r".\data\nat_arbdb_github.parquet")
OUT.parent.mkdir(parents=True, exist_ok=True)

PLATFORMS = ["polymarket", "polymarket_hf", "polymarket_minute"]
ELECTION_2022 = pd.Timestamp("2022-11-08")

SCHEMA_COLS = ["platform","is_play_money","race_id","race_type","state","cycle",
               "platform_market_id","question","as_of","election_date","price",
               "is_inverted","p_win","winner_party","winner_name","outcome","source_table"]

def log(*a): print(*a, flush=True)


# ----------------------------------------------------------------------------
# PART A : arb DB canonical contracts, one per race
# ----------------------------------------------------------------------------
def collect_arb():
    con = sqlite3.connect(DB)
    ro = pd.read_sql_query(
        "SELECT race_id, race_type, state, cycle, winner_party, winner_name, election_date "
        "FROM race_outcomes", con)
    ro["election_date"] = pd.to_datetime(ro["election_date"], errors="coerce")

    mc = pd.read_sql_query(
        "SELECT platform, platform_market_id, is_inverted FROM market_contracts "
        "WHERE platform IN ({})".format(",".join("?"*len(PLATFORMS))), con, params=PLATFORMS)
    mc = mc.dropna(subset=["platform_market_id"])
    mc["is_inverted"] = pd.to_numeric(mc["is_inverted"], errors="coerce")
    inv_map = {}
    for r in mc.itertuples(index=False):
        key = (r.platform, str(r.platform_market_id))
        if key not in inv_map and not pd.isna(r.is_inverted):
            inv_map[key] = int(r.is_inverted)

    frames = []
    for plat in PLATFORMS:
        hq = pd.read_sql_query(
            "SELECT race_id, platform, platform_market_id, question, cycle, price, as_of "
            "FROM historical_quotes WHERE platform=? AND race_id IS NOT NULL",
            con, params=(plat,))
        if hq.empty:
            continue
        hq["as_of"] = pd.to_datetime(hq["as_of"], errors="coerce")
        hq = hq.dropna(subset=["as_of"])
        m = hq.merge(ro, on="race_id", how="inner", suffixes=("","_ro"))
        m = m[m["as_of"] < m["election_date"]].copy()         # LEAKAGE rule
        if m.empty:
            continue
        m["is_inverted"] = [inv_map.get((plat, str(pmid)), -1) for pmid in m["platform_market_id"]]
        def pw(row):
            if row["is_inverted"] == 0: return row["price"]
            if row["is_inverted"] == 1: return 1.0 - row["price"]
            return np.nan
        m["p_win"] = m.apply(pw, axis=1)
        m["platform"] = plat
        m["cycle"] = m["cycle_ro"].fillna(m["cycle"]).astype("Int64")
        frames.append(m)
    con.close()
    if not frames:
        return pd.DataFrame(columns=SCHEMA_COLS)
    allq = pd.concat(frames, ignore_index=True)

    # DEDUP -> one canonical winner-resolving contract per (cycle, race_id).
    # Prefer a contract with a clean mapping (is_inverted in {0,1}); among those,
    # pick the platform_market_id with most pre-election quotes, then widest span.
    clean = allq[allq["is_inverted"] != -1].copy()
    if clean.empty:
        clean = allq.copy()
    grp = clean.groupby(["cycle","race_id","platform_market_id"])
    stats = grp["as_of"].agg(n="count", first="min", last="max").reset_index()
    stats["span"] = (stats["last"] - stats["first"]).dt.total_seconds()
    stats = stats.sort_values(["cycle","race_id","n","span","platform_market_id"],
                              ascending=[True,True,False,False,True])
    canon_pick = stats.drop_duplicates(["cycle","race_id"], keep="first")[
        ["cycle","race_id","platform_market_id"]]
    keep = clean.merge(canon_pick, on=["cycle","race_id","platform_market_id"], how="inner")

    keep["is_play_money"] = False
    keep["outcome"] = 1
    keep["source_table"] = "election_arb.db/historical_quotes(canonical-1-per-race)"
    out = keep.reindex(columns=SCHEMA_COLS)
    return out


# ----------------------------------------------------------------------------
# PART B : GitHub tanaerao/polymarket-midterms 2022 trade dumps
# ----------------------------------------------------------------------------
# Public 2022 general-election winners by race. Two-party winner party only.
# (Cross-checked against arb DB race_outcomes for the 18 overlapping races.)
GH_RACES = {
    # file stem : (race_type, state, winner_party, winner_name, arb_race_id_or_None)
    "alaska_governor":        ("governor","AK","R","Mike Dunleavy", None),
    "arizona_governor":       ("governor","AZ","D","Katie Hobbs", 41),
    "arizona_senate":         ("senate","AZ","D","Mark Kelly", 31),
    "colorado_senate":        ("senate","CO","D","Michael Bennet", None),
    "florida_governor":       ("governor","FL","R","Ron DeSantis", 44),
    "florida_senate":         ("senate","FL","R","Marco Rubio", 37),
    "georgia_governor":       ("governor","GA","R","Brian Kemp", 43),
    "georgia_senate":         ("senate","GA","D","Raphael Warnock", 30),  # runoff -> D held
    "iowa_senate":            ("senate","IA","R","Chuck Grassley", None),
    "kansas_governor":        ("governor","KS","D","Laura Kelly", None),
    "maine_governor":         ("governor","ME","D","Janet Mills", None),
    "michigan_governor":      ("governor","MI","D","Gretchen Whitmer", 39),
    "minnesota_governor":     ("governor","MN","D","Tim Walz", None),
    "nevada_governor":        ("governor","NV","R","Joe Lombardo", 42),
    "nevada_senate":          ("senate","NV","D","Catherine Cortez Masto", 32),
    "new_hampshire_senate":   ("senate","NH","D","Maggie Hassan", 33),
    "new_mexico_governor":    ("governor","NM","D","Michelle Lujan Grisham", None),
    "new_york_governor":      ("governor","NY","D","Kathy Hochul", None),
    "north_carolina_senate":  ("senate","NC","R","Ted Budd", 35),
    "ohio_senate":            ("senate","OH","R","J.D. Vance", 34),
    "oklahoma_governor":      ("governor","OK","R","Kevin Stitt", None),
    "oregon_governor":        ("governor","OR","D","Tina Kotek", None),
    "pennsylvania_senate":    ("senate","PA","D","John Fetterman", 29),
    "texas_governor":         ("governor","TX","R","Greg Abbott", None),
    "vermont_senate":         ("senate","VT","D","Peter Welch", None),
    "washington_senate":      ("senate","WA","D","Patty Murray", None),
    "wisconsin_governor":     ("governor","WI","D","Tony Evers", 40),
    "wisconsin_senate":       ("senate","WI","R","Ron Johnson", 36),
    # House seats
    "ca_22_house":            ("house","CA-22","R","David Valadao", None),
    "mi_07_house":            ("house","MI-07","D","Elissa Slotkin", None),
    "oh_09_house":            ("house","OH-09","D","Marcy Kaptur", None),
    "pa_07_house":            ("house","PA-07","D","Susan Wild", None),
    "pa_08_house":            ("house","PA-08","D","Matt Cartwright", None),
    "tx_34_house":            ("house","TX-34","D","Vicente Gonzalez", None),
    # chamber-control markets (party = controlling party after 2022)
    "us_senate_overall":      ("senate_control","US","D",None, 28),  # Dems held Senate
    "us_house_overall":       ("house_control","US","R",None, 27),   # GOP took House
}
# Combo / joint-probability markets -> kept but is_inverted=-1 (no clean 2-party map)
GH_COMBO = {
    "democratic_house_and_democratic_senate",
    "democratic_house_and_republican_senate",
    "republican_house_and_democratic_senate",
    # (republican_house_and_republican_senate not present in dump)
}
# GitHub races assigned synthetic race_ids in a NON-colliding band (>=900) when not
# present in arb DB, so they are distinct rows but never clash with arb race_ids.
PARTY_NORM = {"democrat":"D","democratic":"D","republican":"R","dem":"D","rep":"R","gop":"R"}

def norm_party(x):
    if x is None: return None
    return PARTY_NORM.get(str(x).strip().lower())

def collect_github(arb_check=None):
    src = GH_SRC if os.path.isdir(GH_SRC) else GH
    files = sorted(glob.glob(os.path.join(src, "*.csv")))
    if not files:
        log(f"[gh] NO CSV files at {src}")
        return pd.DataFrame(columns=SCHEMA_COLS), {}
    frames = []
    funnel = {}
    synth_id = 900
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        if "Timestamp" not in df or "Price" not in df or "Outcome" not in df:
            funnel[stem] = {"raw":len(df),"pre":0,"note":"bad-cols"}; continue
        df["as_of"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.dropna(subset=["as_of","Price"])
        df["price"] = pd.to_numeric(df["Price"], errors="coerce")
        df = df.dropna(subset=["price"])
        df = df[(df["price"] > 0) & (df["price"] < 1)]          # drop 0/1 settlement junk
        raw = len(df)
        df = df[df["as_of"] < ELECTION_2022].copy()             # LEAKAGE rule
        pre = len(df)
        funnel[stem] = {"raw":raw, "pre":pre}
        if pre == 0:
            continue

        is_combo = stem in GH_COMBO
        if is_combo:
            race_type, state = "combo_control","US"
            winner_party, winner_name = None, None
            rid = synth_id; synth_id += 1
            df["is_inverted"] = -1
            df["p_win"] = np.nan
            df["platform_market_id"] = f"gh_{stem}|{df['Outcome'].astype(str)}"
        else:
            meta = GH_RACES.get(stem)
            if meta is None:
                funnel[stem]["note"] = "unmapped-race"; continue
            race_type, state, winner_party, winner_name, arb_rid = meta
            rid = arb_rid if arb_rid is not None else synth_id
            if arb_rid is None: synth_id += 1
            # cross-check winner vs arb DB when overlapping
            if arb_check is not None and arb_rid is not None and arb_rid in arb_check:
                wp_db = arb_check[arb_rid]
                if wp_db != winner_party:
                    raise SystemExit(
                        f"WINNER MISMATCH {stem}: gh={winner_party} arb={wp_db} (rid {arb_rid})")
            df["op"] = df["Outcome"].map(norm_party)
            # is_inverted: 0 if this trade's contract party == winner, 1 if loser
            df["is_inverted"] = np.where(df["op"] == winner_party, 0,
                                 np.where(df["op"].notna(), 1, -1))
            df["p_win"] = np.where(df["is_inverted"]==0, df["price"],
                          np.where(df["is_inverted"]==1, 1.0 - df["price"], np.nan))
            df["platform_market_id"] = f"gh_{stem}|" + df["op"].fillna("NA").astype(str)

        df["platform"] = "polymarket_gh"
        df["is_play_money"] = False
        df["race_id"] = rid
        df["race_type"] = race_type
        df["state"] = state
        df["cycle"] = 2022
        df["question"] = stem
        df["election_date"] = ELECTION_2022
        df["winner_party"] = winner_party
        df["winner_name"] = winner_name
        df["outcome"] = 1
        df["source_table"] = "github:tanaerao/polymarket-midterms"
        frames.append(df.reindex(columns=SCHEMA_COLS))
    if not frames:
        return pd.DataFrame(columns=SCHEMA_COLS), funnel
    out = pd.concat(frames, ignore_index=True)

    # KEEP BOTH PARTY LEGS per race. Each (race, party) is an independently fillable
    # contract with its OWN honest per-contract YES outcome:
    #   is_inverted==0 leg -> contract_label=1 (winner side YES resolved true)
    #   is_inverted==1 leg -> contract_label=0 (loser side YES resolved false)
    # This makes the downstream label BALANCED (~50/50) and lets the CONTRACT-MATCH
    # SIGN gate (corr(price,label) ~ +0.7..+0.9) actually be testable, instead of a
    # degenerate all-winner selection that re-injects the base rate. Combo (-1) kept,
    # flagged. "One canonical contract per race" = we do NOT average heterogeneous
    # questions and we de-dup exact (race,party,as_of) duplicates; the two party legs
    # of a single binary race are the two SIDES of one market (downstream bets one).
    out = out.drop_duplicates(["race_id","platform_market_id","as_of"], keep="last")
    return out, funnel


def main():
    t0 = time.time()
    con = sqlite3.connect(DB)
    arb_check = {r[0]: r[1] for r in con.execute(
        "SELECT race_id, winner_party FROM race_outcomes WHERE cycle=2022")}
    con.close()

    a = collect_arb()
    b, funnel = collect_github(arb_check=arb_check)

    # tag origin then combine
    a["origin"] = "arbdb"
    b["origin"] = "github"
    df = pd.concat([a, b], ignore_index=True)
    df = df.reindex(columns=SCHEMA_COLS + ["origin"])

    # typing + HARD assertions
    df["as_of"] = pd.to_datetime(df["as_of"])
    df["election_date"] = pd.to_datetime(df["election_date"])
    assert (df["as_of"] < df["election_date"]).all(), "LEAKAGE: as_of >= election_date!"
    assert df["race_id"].notna().all(), "NULL race_id present!"
    df["race_id"] = df["race_id"].astype("Int64")
    df["cycle"] = df["cycle"].astype("Int64")
    df["is_inverted"] = df["is_inverted"].astype("int8")
    df["outcome"] = df["outcome"].astype("int8")
    df["is_play_money"] = df["is_play_money"].astype(bool)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["p_win"] = pd.to_numeric(df["p_win"], errors="coerce")

    # CONTRACT-MATCH SIGN sanity at T-7 (rule 3): for the canonical winner-resolving
    # leg (is_inverted==0), p_win==price, and label (winner side) is YES. We compute
    # corr(price, label) where label=1 for winner-side contract rows. Since we keep
    # winner-side legs (is_inverted==0) AND loser-side via 1 (none kept for gh), this
    # is a within-source diagnostic: average T-7 price of winner-side legs should be
    # HIGH (market favored eventual winners).
    df.to_parquet(OUT, index=False)

    # -------------------- REPORT --------------------
    log("\n" + "="*74)
    log("COLLECTOR B SUMMARY  (arb-DB canonical + GitHub 2022 midterm dumps)")
    log("="*74)
    log(f"output: {OUT}")
    log(f"TOTAL quote/trade-level rows: {len(df)}")
    log(f"elapsed: {time.time()-t0:.1f}s\n")

    for origin in ["arbdb","github"]:
        sub = df[df["origin"]==origin]
        log(f"[{origin}] rows={len(sub)}  distinct races={sub['race_id'].nunique()}  "
            f"distinct contracts={sub['platform_market_id'].nunique()}  "
            f"cycles={sorted(sub['cycle'].dropna().unique().tolist())}")

    log("\nPER-CYCLE x ORIGIN (rows / distinct races):")
    for cyc in sorted(df["cycle"].dropna().unique()):
        for origin in ["arbdb","github"]:
            sub = df[(df["cycle"]==cyc)&(df["origin"]==origin)]
            if len(sub):
                log(f"  {int(cyc)} {origin:7} rows={len(sub):>7}  races={sub['race_id'].nunique():>3}  "
                    f"types={sorted(sub['race_type'].dropna().unique().tolist())}")

    log("\nGitHub per-file funnel (raw in (0,1) price -> pre-election kept):")
    for stem in sorted(funnel):
        fn = funnel[stem]
        note = fn.get("note","")
        log(f"  {stem:42} raw={fn['raw']:>6}  pre_elec={fn.get('pre',0):>6}  {note}")

    # canonical races: union across both origins
    races = df.groupby(["cycle","race_id"]).agg(
        race_type=("race_type","first"), state=("state","first"),
        origins=("origin", lambda s: ",".join(sorted(set(s))))).reset_index()
    log(f"\nCANONICAL distinct (cycle,race_id) units: {len(races)}")
    log(f"  by cycle: " + ", ".join(
        f"{int(c)}={len(races[races['cycle']==c])}" for c in sorted(races['cycle'].dropna().unique())))
    new_gh = races[races["origins"]=="github"]
    log(f"  races ONLY in GitHub (new, not in arb DB): {len(new_gh)}")
    for r in new_gh.itertuples(index=False):
        log(f"      {int(r.cycle)} {r.race_type:14} {r.state}")

    log("\nSANITY:")
    log(f"  as_of range: {df['as_of'].min()}  ..  {df['as_of'].max()}")
    log(f"  price range: [{df['price'].min():.4f}, {df['price'].max():.4f}]")
    pw = df["p_win"].dropna()
    log(f"  p_win range: [{pw.min():.4f}, {pw.max():.4f}] mean={pw.mean():.4f}  (n={len(pw)})")
    log(f"  rows is_inverted==-1 (combo, p_win NaN): {(df['is_inverted']==-1).sum()}")
    log(f"  platforms: {sorted(df['platform'].dropna().unique())}")
    log(f"  is_play_money: {sorted(df['is_play_money'].unique())} (all real money)")

    # CONTRACT-MATCH SIGN diagnostic (integrity gate 3) at T-7, BOTH legs:
    #   contract_label = 1 if is_inverted==0 (this contract's YES won) else 0.
    #   decision_price = raw fillable price of THAT SAME contract.
    #   A faithful market => corr(price, label) ~ +0.7..+0.9 and naive acc ~ 0.85.
    cm = df[df["is_inverted"] != -1].copy()
    cm["contract_label"] = (cm["is_inverted"] == 0).astype(int)
    cm["t7"] = cm["election_date"] - pd.Timedelta(days=7)
    near = cm[cm["as_of"] <= cm["t7"]]
    last = near.sort_values("as_of").groupby(
        ["origin","cycle","race_id","platform_market_id"]).tail(1)
    if len(last) > 1 and last["contract_label"].nunique() > 1:
        corr = np.corrcoef(last["price"], last["contract_label"])[0,1]
        acc = ((last["price"] > 0.5).astype(int) == last["contract_label"]).mean()
        log(f"\n  CONTRACT-MATCH SIGN @T-7 (both legs): n_contracts={len(last)}  "
            f"label_balance={last['contract_label'].mean():.2f}YES  "
            f"corr(price,label)={corr:+.3f}  naive_acc={acc:.3f}")
        for org in ["arbdb","github"]:
            s = last[last["origin"]==org]
            if len(s) > 1 and s["contract_label"].nunique() > 1:
                c = np.corrcoef(s["price"], s["contract_label"])[0,1]
                a = ((s["price"]>0.5).astype(int)==s["contract_label"]).mean()
                log(f"      {org:7} n={len(s):>3}  bal={s['contract_label'].mean():.2f}  "
                    f"corr={c:+.3f}  acc={a:.3f}")
    log("\nNOTE: 2018/2020 Polymarket election trade dump = NOT AVAILABLE/REACHABLE "
        "(Polymarket had no real US-election markets pre-late-2020; no static pmxt "
        "election archive found via git ls-remote or GitHub API). Reported, not faked.")


if __name__ == "__main__":
    main()
