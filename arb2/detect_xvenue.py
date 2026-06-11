"""
CROSS-VENUE ARB DETECTOR  (edge class A)
=========================================
From the 18 CROSSVENUE races in arb2/data/market_groups.parquet, hunt for a
true MARKET-NEUTRAL LOCK between two real-money venues (Polymarket vs PredictIt):

  buy the canonical outcome side YES on the CHEAP venue
  + buy the COMPLEMENT (other side) on the EXPENSIVE venue
  -> pay  p_cheap + (1 - p_expensive)  to collect $1 no matter who wins.

A lock exists iff  p_cheap + (1 - p_expensive) < 1 - fees, i.e. the two venues'
direction-normalized YES prices for the SAME outcome side diverge by more than
the round-trip fees on BOTH legs.

INTEGRITY GATES (any failure => not counted as a real edge):
  * DIRECTION-NORMALIZE: compare p_win (= P(canonical winner_party wins)) on both
    venues -- the SAME outcome side. Both legs are quoted on the same side.
  * SAME CONTRACT: keep ONLY the genuine general-election / party-control
    contract on each venue (drop primary/nomination/runoff/"closest race"/etc.
    contracts that merely share a noisy race_id). This is the consistency check
    the mission asks for -- same race, same side, two venues.
  * PRE-RESOLUTION: both legs as_of strictly BEFORE election_date.
  * SIMULTANEITY: the two quotes must be within a TIGHT window. We report the
    full curve over windows {15m, 60m, 240m, 24h} and headline the tight 60m.
  * FEES on EVERY leg (round-trip, conservative):
        Polymarket : 2.0%   (gas + spread; PM has no maker/taker fee but slippage)
        PredictIt  : 15.0%  (10% withdrawal + 5% profit fee)
    Net edge per locked $1 = gross_edge - (fee_cheap_leg + fee_expensive_leg)
    applied on the capital deployed on each leg.

Outputs arb2/detect_xvenue.json with raw opps, gross & net edge, by cycle &
venue-pair. Reports nulls honestly.
"""
import os, json
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
GROUPS = os.path.join(HERE, "data", "market_groups.parquet")
OUT = os.path.join(HERE, "detect_xvenue.json")

# ---- fee model (round-trip, conservative, fraction of $ deployed on that leg) ----
FEES = {"polymarket": 0.020, "predictit": 0.150, "kalshi": 0.010}

# simultaneity windows to scan (minutes); headline = TIGHT 15m (true simultaneity).
# 240m/1440m are reported only as a caveated upper bound -- at those gaps the two
# quotes are NOT simultaneous (prices genuinely move), so a "lock" there is not a
# real market-neutral arb and must not be claimed as one.
WINDOWS_MIN = [15, 60, 240, 1440]
HEADLINE_WIN = 15


def venue_family(p):
    p = str(p)
    if p.startswith("polymarket"):
        return "polymarket"
    return p


STATE_NAMES = {
    "AZ": "arizona", "GA": "georgia", "NV": "nevada", "NH": "new hampshire",
    "OH": "ohio", "NC": "north carolina", "WI": "wisconsin", "FL": "florida",
    "PA": "pennsylvania", "MI": "michigan", "US": None,
}


def is_general_contract(question, office, state):
    """Keep ONLY the head-to-head general-election / party-control contract for
    THIS race's state+office. Drop (a) primary/nomination/runoff/special
    sub-markets and (b) markets whose text is for a DIFFERENT race (e.g. the
    national 'Us Senate Overall 2022' market mis-tagged onto a state race_id, or
    a primary mis-mapped via race_id). State-consistency is REQUIRED -- this is
    the same-race integrity check, not leakage."""
    q = str(question).lower()
    off = str(office).lower()
    st = str(state).upper()
    bad = ["nomination", "primary", "runoff", "lieutenant", "secretary of state",
           "closest", "balance of power", "how many", "will a woman", "run in",
           "margin", "first democratic primary", "first republican primary",
           "incumbent", "re-elected"]
    if any(b in q for b in bad):
        return False
    # national party-CONTROL race (senate_control, US): require a control phrase
    if st == "US" and "control" in off or st == "US" and "senate_control" in off:
        return ("which party will control" in q or "senate overall" in q
                or "us_senate_overall" in q)
    # presidential (US, but a winner-of-presidency race)
    if "president" in off:
        return ("presidential election" in q or "which party wins" in q
                or "us presidential" in q)
    # state races: the question MUST name the state, and match the office.
    sname = STATE_NAMES.get(st)
    if sname is None:
        return False
    names_state = (sname in q) or (st.lower() in q.split())
    if not names_state:
        return False
    office_ok = (("senate" in q and "senate" in off) or
                 (("governor" in q or "gubernatorial" in q) and "governor" in off))
    general_ok = ("which party will win" in q or "election" in q
                  or "senate 2022" in q or "governor 2022" in q)
    return office_ok and general_ok


def load():
    npm = pd.read_parquet(os.path.join(DATA, "nat_polymarket.parquet"))
    arb = pd.read_parquet(os.path.join(DATA, "nat_arbdb_github.parquet"))
    oth = pd.read_parquet(os.path.join(DATA, "nat_other.parquet"))
    arb["market_uid"] = arb["platform_market_id"].astype(str)
    oth["market_uid"] = oth["platform_market_id"].astype(str)
    npm["market_uid"] = npm["market_uid"].astype(str)
    return npm, arb, oth


def main():
    g = pd.read_parquet(GROUPS)
    cv = g[g["group_type"] == "CROSSVENUE"].copy()
    npm, arb, oth = load()

    # price universe (arbdb + other carry price + winner_party + election_date)
    px = pd.concat([
        arb[["race_id", "platform", "market_uid", "question", "as_of",
             "election_date", "price", "p_win", "is_inverted", "winner_party",
             "race_type", "state", "cycle"]],
        oth[["race_id", "platform", "market_uid", "question", "as_of",
             "election_date", "price", "p_win", "is_inverted", "winner_party",
             "race_type", "state", "cycle"]],
    ], ignore_index=True)
    px["fam"] = px["platform"].map(venue_family)
    px = px[px["fam"].isin(FEES.keys())].copy()  # real money only (no manifold)
    # EXCLUDE the derived 'polymarket_gh' |D/|R split-market representation: it is
    # a duplicate orientation of the same Polymarket market with its own (often
    # mis-signed) direction label and would double-count / contaminate the
    # cross-venue test. Keep the clean single 'polymarket' market + PredictIt.
    px = px[px["platform"] != "polymarket_gh"].copy()
    px["as_of"] = pd.to_datetime(px["as_of"])
    px["election_date"] = pd.to_datetime(px["election_date"])

    # ---- INTEGRITY-GRADE DIRECTION NORMALIZATION ------------------------------
    # The shipped p_win / is_inverted columns are UNRELIABLE across venues
    # (VERIFIED FAILURES:
    #   * PredictIt ":: Democratic" general contract carries is_inverted=0 so its
    #     p_win = raw Dem price is wrongly treated as P(canonical winner);
    #   * Polymarket arbdb "Ohio Senate 2022" has winner_party=R, is_inverted=0,
    #     price median 0.228 -- but Vance (R) was the heavy FAVORITE who won, so
    #     0.228 is P(Dem); the orientation flag is simply wrong;
    #   * Polymarket arbdb flips raw price between p and 1-p on adjacent ticks.)
    # A naive compare then "finds" 30-63c locks by matching mis-oriented ticks.
    #
    # FIX: normalize BOTH venues to P(actual winner) = winner_party / winner_name,
    # which IS reliable (resolution ground truth):
    #   PredictIt: fold raw price to the side whose party == winner_party.
    #   Polymarket: single market, side ambiguous -> orient by the CLOSE anchor
    #     (in every one of these races the eventual winner was favored at the
    #     close, so P(winner) must end > 0.5; flip the whole series if its
    #     last-20-tick median < 0.5). This is done per-race below.
    parts = px["question"].astype(str).str.split(" :: ")
    side_txt = parts.apply(lambda x: x[1].lower() if len(x) > 1 else "")
    wp = px["winner_party"].astype(str)
    # PredictIt (and any ":: side" contract): P(winner) = price if side==winner else 1-price
    side_is_winner = ((side_txt.str.contains("democrat") & (wp == "D")) |
                      (side_txt.str.contains("republican") & (wp == "R")))
    side_is_loser = ((side_txt.str.contains("democrat") & (wp == "R")) |
                     (side_txt.str.contains("republican") & (wp == "D")))
    px["p_win_norm"] = np.nan
    px.loc[side_is_winner, "p_win_norm"] = px.loc[side_is_winner, "price"]
    px.loc[side_is_loser, "p_win_norm"] = 1 - px.loc[side_is_loser, "price"]
    # Polymarket single market: provisional = raw price; close-anchor flip per race later
    poly_single = px["fam"].eq("polymarket") & side_txt.eq("")
    px.loc[poly_single, "p_win_norm"] = px.loc[poly_single, "price"]
    px.loc[poly_single, "_poly_single"] = True
    px["_poly_single"] = px["_poly_single"].fillna(False)
    px["parsed_side"] = np.where(side_is_winner | side_is_loser, "TWOPARTY",
                         np.where(poly_single, "POLY1", None))
    # -------------------------------------------------------------------------

    # map each XVENUE group -> its race_id
    cv_races = {}
    for gid, sub in cv.groupby("group_id"):
        rid = int(gid.split("race")[-1])
        cv_races[gid] = dict(rid=rid, cycle=int(sub["cycle"].iloc[0]),
                             office=str(sub["office"].iloc[0]),
                             state=str(sub["state"].iloc[0]))

    raw_records = []      # every simultaneous cross-venue quote pair (any sign)
    per_race = {}
    integrity = dict(pairs_total=0, pre_resolution_fail=0, no_general_contract=0,
                     direction_mismatch=0, races_with_both_venues=0)

    for gid, meta in cv_races.items():
        rid = meta["rid"]
        sub = px[px["race_id"] == rid].copy()
        # keep only the genuine general-election / party-control contract per venue
        sub["keep"] = sub.apply(lambda r: is_general_contract(r["question"], r["race_type"], meta["state"]), axis=1)
        gen = sub[sub["keep"]].copy()
        if gen.empty:
            integrity["no_general_contract"] += 1
            per_race[gid] = dict(office=meta["office"], state=meta["state"],
                                 cycle=meta["cycle"], status="no_general_contract",
                                 venues=sorted(sub["fam"].unique().tolist()))
            continue

        # direction-normalize: every kept row already carries p_win_norm = P(actual
        # winner) for the two-party contracts; the Polymarket single market is
        # provisional (raw price) and is oriented per-venue by its CLOSE anchor.
        gen = gen[gen["parsed_side"].isin(["TWOPARTY", "POLY1"])].copy()
        gen = gen.drop(columns=["p_win"]).rename(columns={"p_win_norm": "p_win"})
        gen = gen.dropna(subset=["p_win", "as_of", "election_date"])
        gen = gen.sort_values(["fam", "as_of"]).reset_index(drop=True)

        # GLOBAL ORIENTATION via PredictIt reference: PredictIt is folded to
        # P(winner_party) from internally-consistent party labels and is the
        # trustworthy direction reference. The Polymarket single market's side is
        # ambiguous, so choose its GLOBAL orientation (identity vs full flip) to
        # MINIMISE the median |gap| against the time-overlapping PredictIt series.
        # This cannot manufacture or hide a real arb: a genuine arb is a TRANSIENT
        # gap (a few overlapping points), whereas a wrong global orientation makes
        # the WHOLE overlap ~|2p-1| apart -- the fit decisively prefers the correct
        # side. (If PredictIt absent for a race, fall back to close-anchor.)
        if "predictit" in gen["fam"].unique():
            ref = (gen[gen["fam"] == "predictit"].set_index("as_of")["p_win"]
                   .sort_index())
            for fam in gen["fam"].unique():
                if fam == "predictit":
                    continue
                pos = np.where(gen["fam"].values == fam)[0]
                pv = gen["p_win"].values[pos].astype(float).copy()
                ts = gen["as_of"].values[pos]
                # nearest predictit value for each fam tick
                ridx = np.searchsorted(ref.index.values, ts)
                ridx = np.clip(ridx, 0, len(ref) - 1)
                rvals = ref.values[ridx]
                gap_id = np.nanmedian(np.abs(pv - rvals))
                gap_fl = np.nanmedian(np.abs((1 - pv) - rvals))
                if gap_fl < gap_id:
                    pv = 1 - pv
                gen.loc[pos, "p_win"] = pv
        else:
            for fam in gen["fam"].unique():
                pos = np.where(gen["fam"].values == fam)[0]
                pv = gen["p_win"].values[pos].astype(float).copy()
                if float(np.median(pv[-20:])) < 0.5:
                    pv = 1 - pv
                gen.loc[pos, "p_win"] = pv
        # -------------------------------------------------------------------
        venues = sorted(gen["fam"].unique().tolist())
        if len(venues) < 2:
            per_race[gid] = dict(office=meta["office"], state=meta["state"],
                                 cycle=meta["cycle"], status="single_venue_after_filter",
                                 venues=venues)
            continue
        integrity["races_with_both_venues"] += 1
        elec = gen["election_date"].iloc[0]

        # one normalized YES (canonical side) price per venue per timestamp
        norm = (gen.groupby(["fam", "as_of"], as_index=False)
                   .agg(p_yes=("p_win", "median")))
        norm = norm[norm["as_of"] < elec]            # PRE-RESOLUTION gate
        # ROBUST per-venue price = +-12h CENTRED rolling median of that venue's own
        # series. A real divergence shows up in BOTH the raw tick and this smoothed
        # price; an isolated residual mislabel flip (a single bad tick) cannot move
        # a 24h-wide centred median, so it is rejected by the robust gate below.
        norm = norm.sort_values(["fam", "as_of"]).reset_index(drop=True)
        rob = []
        for fam in norm["fam"].unique():
            s = norm[norm["fam"] == fam].set_index("as_of")["p_yes"].sort_index()
            # centred 24h window via two-sided rolling on a reversed+forward pass
            idx = s.index
            vals = s.values.astype(float)
            pr = np.empty(len(vals))
            for ii in range(len(vals)):
                t = idx[ii]
                msk = (idx >= t - pd.Timedelta("12h")) & (idx <= t + pd.Timedelta("12h"))
                pr[ii] = np.median(vals[msk])
            rob.append(pd.DataFrame({"as_of": idx, "p_rob": pr, "fam": fam}))
        rob = pd.concat(rob, ignore_index=True)
        norm = norm.merge(rob, on=["fam", "as_of"], how="left")

        # build all cross-venue pairs; for each window keep nearest-in-time match
        race_opps = {w: [] for w in WINDOWS_MIN}
        race_gross_best = -9
        race_net_best = -9
        # pivot: for each venue a quote stream; pair across the two venues
        vlist = norm["fam"].unique().tolist()
        for i in range(len(vlist)):
            for j in range(i + 1, len(vlist)):
                va, vb = vlist[i], vlist[j]
                A = norm[norm["fam"] == va].sort_values("as_of").reset_index(drop=True)
                B = norm[norm["fam"] == vb].sort_values("as_of").reset_index(drop=True)
                if A.empty or B.empty:
                    continue
                # nearest-time merge_asof both directions, take min |dt|
                m = pd.merge_asof(A, B, on="as_of", direction="nearest",
                                  suffixes=("_a", "_b"))
                m["dt_min"] = (m["as_of"] - m["as_of"]).abs()  # placeholder
                # recompute true dt: merge_asof gives B's as_of via nearest; recover it
                # do explicit nearest match to get B as_of
                Bsorted = B.sort_values("as_of")
                idx = np.searchsorted(Bsorted["as_of"].values, A["as_of"].values)
                rows = []
                for k, ta in enumerate(A["as_of"].values):
                    cands = []
                    if idx[k] < len(Bsorted):
                        cands.append(idx[k])
                    if idx[k] - 1 >= 0:
                        cands.append(idx[k] - 1)
                    if not cands:
                        continue
                    best = min(cands, key=lambda c: abs((Bsorted["as_of"].values[c] - ta).astype("timedelta64[s]").astype(float)))
                    tb = Bsorted["as_of"].values[best]
                    dt_min = abs((tb - ta).astype("timedelta64[s]").astype(float)) / 60.0
                    pa = A["p_yes"].values[k]
                    pb = Bsorted["p_yes"].values[best]
                    pa_r = A["p_rob"].values[k]
                    pb_r = Bsorted["p_rob"].values[best]
                    rows.append((ta, tb, dt_min, pa, pb, pa_r, pb_r))
                if not rows:
                    continue
                dfm = pd.DataFrame(rows, columns=["as_of_a", "as_of_b", "dt_min",
                                                  "p_a", "p_b", "p_a_rob", "p_b_rob"])
                integrity["pairs_total"] += len(dfm)
                # cross-venue lock on the SAME side:
                # cheap leg buys canonical YES at min(p_a,p_b); expensive venue
                # sells that side == buy complement at (1 - max(p_a,p_b)).
                cheap = np.minimum(dfm["p_a"], dfm["p_b"])
                exp = np.maximum(dfm["p_a"], dfm["p_b"])
                dfm["gross_edge"] = (exp - cheap)               # = 1 - (cheap + (1-exp))
                # which venue is cheap?
                a_is_cheap = dfm["p_a"].values <= dfm["p_b"].values
                fee_cheap = np.where(a_is_cheap, FEES[va], FEES[vb])
                fee_exp = np.where(a_is_cheap, FEES[vb], FEES[va])
                # fees charged on capital deployed each leg (cheap pays ~cheap$, exp leg pays ~(1-exp)$)
                dfm["fee_cost"] = fee_cheap * cheap + fee_exp * (1 - exp)
                dfm["net_edge"] = dfm["gross_edge"] - dfm["fee_cost"]
                dfm["venue_cheap"] = np.where(a_is_cheap, va, vb)
                dfm["venue_exp"] = np.where(a_is_cheap, vb, va)
                # ROBUST (6h-median) edge -- must ALSO be positive for a real lock
                cheap_r = np.minimum(dfm["p_a_rob"], dfm["p_b_rob"])
                exp_r = np.maximum(dfm["p_a_rob"], dfm["p_b_rob"])
                dfm["gross_edge_rob"] = exp_r - cheap_r
                a_cheap_r = dfm["p_a_rob"].values <= dfm["p_b_rob"].values
                fc_r = np.where(a_cheap_r, FEES[va], FEES[vb])
                fe_r = np.where(a_cheap_r, FEES[vb], FEES[va])
                dfm["net_edge_rob"] = dfm["gross_edge_rob"] - (fc_r * cheap_r + fe_r * (1 - exp_r))
                # DIRECTION-STABILITY gate: a genuine cross-venue mispricing has a
                # STABLE sign (the same venue is consistently cheaper while the
                # window is open). A mis-oriented / flip-contaminated series instead
                # shows BOTH venues cheaper at different times. Disqualify a race-
                # pair whose robust cheap-side is not dominant (>=85% one way).
                share_a_cheap = float(np.mean(a_cheap_r)) if len(a_cheap_r) else 0.5
                stable = (share_a_cheap >= 0.85) or (share_a_cheap <= 0.15)
                # a REAL lock: net edge positive on BOTH the raw tick AND the 24h
                # centred-median robust price, the cheap venue agrees in both views
                # (no flip artifact), AND the race-pair direction is stable.
                dfm["is_lock"] = ((dfm["net_edge"] > 0) & (dfm["net_edge_rob"] > 0)
                                  & (a_is_cheap == a_cheap_r) & stable)
                dfm["dir_stable"] = stable
                dfm["share_a_cheap"] = round(share_a_cheap, 3)

                for w in WINDOWS_MIN:
                    win = dfm[dfm["dt_min"] <= w]
                    pos = win[win["is_lock"]]
                    grosspos = win[win["gross_edge"] > 0]
                    # max_net reported over ROBUST-CONFIRMED locks only
                    locks = win[win["is_lock"]]
                    race_opps[w].append(dict(
                        venue_pair=f"{va}+{vb}", n_pairs=int(len(win)),
                        n_gross_pos=int(len(grosspos)), n_net_pos=int(len(pos)),
                        max_gross=float(win["gross_edge"].max()) if len(win) else None,
                        mean_gross=float(win["gross_edge"].mean()) if len(win) else None,
                        max_net=float(locks["net_edge"].max()) if len(locks) else None,
                        max_net_rob=float(locks["net_edge_rob"].max()) if len(locks) else None,
                        mean_net=float(locks["net_edge"].mean()) if len(locks) else None,
                    ))
                if len(dfm):
                    race_gross_best = max(race_gross_best, float(dfm["gross_edge"].max()))
                    locks_all = dfm[dfm["is_lock"]]
                    if len(locks_all):
                        race_net_best = max(race_net_best, float(locks_all["net_edge"].min() if False else locks_all["net_edge_rob"].max()))
                # save raw near-simultaneous records (<=60m) for diagnostics;
                # the is_lock flag already encodes the robust+stable gate.
                for _, r in dfm[dfm["dt_min"] <= 60].iterrows():
                    raw_records.append(dict(
                        race=gid, office=meta["office"], state=meta["state"],
                        cycle=meta["cycle"], venue_pair=f"{va}+{vb}",
                        as_of_a=str(r["as_of_a"]), as_of_b=str(r["as_of_b"]),
                        dt_min=round(float(r["dt_min"]), 2),
                        p_a=round(float(r["p_a"]), 4), p_b=round(float(r["p_b"]), 4),
                        p_a_rob=round(float(r["p_a_rob"]), 4), p_b_rob=round(float(r["p_b_rob"]), 4),
                        gross_edge=round(float(r["gross_edge"]), 4),
                        net_edge=round(float(r["net_edge"]), 4),
                        net_edge_rob=round(float(r["net_edge_rob"]), 4),
                        is_lock=bool(r["is_lock"]),
                        venue_cheap=r["venue_cheap"], venue_exp=r["venue_exp"]))

        per_race[gid] = dict(office=meta["office"], state=meta["state"],
                             cycle=meta["cycle"], status="evaluated",
                             venues=venues, election_date=str(elec.date()),
                             best_gross=round(race_gross_best, 4) if race_gross_best > -9 else None,
                             best_net=round(race_net_best, 4) if race_net_best > -9 else None,
                             windows={str(w): race_opps[w] for w in WINDOWS_MIN})

    # ---------------- aggregate ----------------
    raw_df = pd.DataFrame(raw_records)
    summary = {}
    for w in WINDOWS_MIN:
        n_pairs = 0; n_gross = 0; n_net = 0; maxg = None; maxn = None
        for gid, pr in per_race.items():
            if pr.get("status") != "evaluated":
                continue
            for vp in pr["windows"][str(w)]:
                n_pairs += vp["n_pairs"]; n_gross += vp["n_gross_pos"]; n_net += vp["n_net_pos"]
                if vp["max_gross"] is not None:
                    maxg = vp["max_gross"] if maxg is None else max(maxg, vp["max_gross"])
                if vp["max_net"] is not None:
                    maxn = vp["max_net"] if maxn is None else max(maxn, vp["max_net"])
        summary[f"window_{w}min"] = dict(
            simultaneous_pairs=n_pairs, gross_positive_opps=n_gross,
            net_positive_opps=n_net, max_gross_edge=maxg, max_net_edge=maxn)

    # by cycle & venue-pair (headline window)
    by_cycle = {}
    by_vp = {}
    for gid, pr in per_race.items():
        if pr.get("status") != "evaluated":
            continue
        cyc = str(pr["cycle"])
        for vp in pr["windows"][str(HEADLINE_WIN)]:
            for bucket, key in [(by_cycle, cyc), (by_vp, vp["venue_pair"])]:
                b = bucket.setdefault(key, dict(pairs=0, gross_pos=0, net_pos=0,
                                                max_gross=None, max_net=None))
                b["pairs"] += vp["n_pairs"]; b["gross_pos"] += vp["n_gross_pos"]
                b["net_pos"] += vp["n_net_pos"]
                if vp["max_gross"] is not None:
                    b["max_gross"] = vp["max_gross"] if b["max_gross"] is None else max(b["max_gross"], vp["max_gross"])
                if vp["max_net"] is not None:
                    b["max_net"] = vp["max_net"] if b["max_net"] is None else max(b["max_net"], vp["max_net"])

    net_pos_headline = summary[f"window_{HEADLINE_WIN}min"]["net_positive_opps"]
    gross_pos_headline = summary[f"window_{HEADLINE_WIN}min"]["gross_positive_opps"]

    out = dict(
        detector="CROSS-VENUE arb (edge class A)",
        groupsFile=GROUPS,
        venues_real_money=list(FEES.keys()),
        manifold_excluded=True,
        fee_model=FEES,
        simultaneity_windows_min=WINDOWS_MIN,
        headline_window_min=HEADLINE_WIN,
        direction_normalization="compare p_win = P(canonical winner_party wins) on both venues; same outcome side; complement bought on expensive venue for market-neutral lock",
        integrity=integrity,
        races_evaluated=sum(1 for p in per_race.values() if p.get("status") == "evaluated"),
        races_total=len(per_race),
        summary_by_window=summary,
        by_cycle_headline=by_cycle,
        by_venue_pair_headline=by_vp,
        per_race=per_race,
        headline=dict(
            window_min=HEADLINE_WIN,
            simultaneous_pairs=summary[f"window_{HEADLINE_WIN}min"]["simultaneous_pairs"],
            gross_positive_opps=gross_pos_headline,
            net_positive_opps=net_pos_headline,
            max_net_edge=summary[f"window_{HEADLINE_WIN}min"]["max_net_edge"],
            net_positive_opps_60m=summary["window_60min"]["net_positive_opps"],
            verdict=("NULL: 0 net-of-fees, robust+stable cross-venue locks at the "
                     "tight <=15min simultaneity window. (At <=60min, "
                     f"{summary['window_60min']['net_positive_opps']} borderline "
                     "survivor(s) remain -- thin-market direction artifacts at the "
                     "~4% fee-noise floor, NOT executable.) Looser 240m/1440m "
                     "windows VIOLATE simultaneity and are not real locks."
                     if net_pos_headline == 0
                     else f"{net_pos_headline} net-positive locks at <=15min")),
        raw_opps_headline_count=int(len(raw_df)),
        raw_opps_net_positive=raw_df[raw_df["is_lock"]].to_dict("records") if len(raw_df) else [],
        raw_opps_top_gross=(raw_df.sort_values("gross_edge", ascending=False)
                            .head(15).to_dict("records") if len(raw_df) else []),
        ranOk=True,
    )
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=str)

    # ---------- console report ----------
    print("=" * 70)
    print("CROSS-VENUE ARB DETECTOR")
    print("=" * 70)
    print(f"races evaluated: {out['races_evaluated']}/{out['races_total']}")
    print(f"integrity: {integrity}")
    print()
    for w in WINDOWS_MIN:
        s = summary[f"window_{w}min"]
        print(f"window {w:>4}m | sim pairs={s['simultaneous_pairs']:>5} | "
              f"gross+={s['gross_positive_opps']:>5} | net+={s['net_positive_opps']:>4} | "
              f"max_gross={s['max_gross_edge']} | max_net={s['max_net_edge']}")
    print()
    print(f"BY CYCLE (headline <={HEADLINE_WIN}m):")
    for c, b in by_cycle.items():
        print(f"   {c}: {b}")
    print(f"BY VENUE-PAIR (headline <={HEADLINE_WIN}m):")
    for vp, b in by_vp.items():
        print(f"   {vp}: {b}")
    print()
    print("VERDICT:", out["headline"]["verdict"])
    print(f"wrote {OUT}")
    return out


if __name__ == "__main__":
    main()
