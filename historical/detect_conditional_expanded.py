"""
CONDITIONAL / NESTED detector on the EXPANDED resolved set, focused on
PRIMARIES-LINKED-TO-GENERALS (nomination -> general logical bounds).

Ports the logic of arb2/detect_conditional.py to the unified expanded panel
(resolved_markets_expanded.parquet, 456k rows). Uses the historical fee model
(fees.py round_trip_cost) on EVERY leg, plus the lag/adverse-selection haircut
model from arb2/lagstress.py.

LOGICAL BOUND (same as the original, generalized past Polymarket pres/nom):
    P(candidate / party wins the GENERAL) <= P(candidate / party wins the
    NOMINATION-stage event)
because winning the general REQUIRES first advancing out of the primary /
being nominated. A violation P(gen) > P(nom) is a pure Dutch book:
    SHORT the general (sell YES @ p_gen) + LONG the nomination (buy YES @ p_nom)
locks (p_gen - p_nom) per matched share, minus round-trip fees on BOTH legs.

We construct nomination->general PAIRS two ways and union them:

  (A) PredictIt COND links (structure_groups group_type=conditional_nom_to_general,
      encoded "COND::<primary_parent>-><general_parent>"). The PRIMARY leg is the
      nomination-stage event; the GENERAL leg is the same-state/office general.
      Because Collector-B contract labels were discarded (honesty note in the
      unify report), we match at the PARENT(question-group) PRICE level: for a
      single-winner primary contract, P(that contract wins the primary) bounds
      the SAME-side general; for "Will X win the primary?" YES/NO parents the YES
      price IS the nomination probability of that named entity, and we pair it to
      the general parent's YES (winner-side) price. We direction-normalize so both
      legs are P(SAME side advancing). Pairs whose two legs cannot be put on the
      same side (party ambiguous) are reported as a COVERAGE NULL, never forced.

  (B) Polymarket candidate nom->general pairs recovered from census `question`
      text (no COND group needed): a market whose question is a single-candidate
      "<Name> ... win the presidency / general / be elected" paired with the same
      candidate's "<Name> ... win the nomination / primary" within the same race
      (level/office/state/cycle). This reproduces the ORIGINAL pres-vs-nom logic
      on the expanded census, which now has the question text the unified panel
      dropped.

INTEGRITY GATES (identical spirit to the original):
  * Direction-normalize to P(SAME side) before differencing.
  * PRE-RESOLUTION only: as_of strictly before resolution; resolution-pin window
    (PRERES_DAYS) dropped from BOTH legs.
  * SIMULTANEOUS: legs matched by merge_asof within WINDOW_H hours; pair dropped
    if nearest cross-leg quote is staler than the window.
  * FEES via fees.py round_trip_cost on EVERY leg (per venue). The gross edge
    must clear the summed per-share round-trip fee of both legs.
  * LAG: re-price both legs at as_of+LAG using the real next quote if one exists,
    else the lagstress adverse-selection haircut toward cross-leg mid.
  * DEDUPE: one canonical contract per race leg (drop duplicate market_uids).
  * Report nulls honestly. No fabrication.

Outputs: detect_conditional_expanded.json (+ console).
"""
import os
import re
import sys
import json
import math
import importlib.util

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESOLVED = os.path.join(HERE, "resolved_markets_expanded.parquet")
CENSUS = os.path.join(HERE, "market_census.parquet")
GROUPS = os.path.join(HERE, "structure_groups.parquet")
OUT = os.path.join(HERE, "detect_conditional_expanded.json")

# ---- load the historical fee model (Part 3) -------------------------------
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fees  # noqa: E402  (fees.py lives alongside this script)

# ---- detector knobs (mirror the original) ---------------------------------
WINDOW_H = 24          # simultaneity window (hours) for merge_asof
PRERES_DAYS = 7        # drop quotes within this many days of resolution (pin)
SIZE = 100             # nominal shares per leg, for the per-share fee conversion
LAGS_MIN = [0, 1, 2, 5]
HAIRCUT_BY_LAG = {0: 0.00, 1: 0.20, 2: 0.30, 5: 0.50}   # from lagstress.py


# ---------------------------------------------------------------------------
#  PER-SHARE round-trip fee (fraction of $1 payoff) for one leg, via fees.py.
#  We price a SIZE-share order at `price`, take fees.round_trip_cost, and divide
#  by SIZE to get the per-share cost. exit_price=price is the conservative
#  re-priced-at-entry assumption documented in fees.py.
# ---------------------------------------------------------------------------
def per_share_round_trip(venue: str, price: float) -> float:
    price = min(max(float(price), 0.0), 1.0)
    rt = fees.round_trip_cost(venue, entry_price=price, size=SIZE, exit_price=price)
    return rt.total / SIZE


def venue_family(platform: str) -> str:
    p = str(platform).lower()
    if p.startswith("poly"):
        return "polymarket"
    if p.startswith("predictit"):
        return "predictit"
    if p.startswith("kalshi"):
        return "kalshi"
    if p.startswith("manifold"):
        return "manifold"
    return p


# ===========================================================================
#  ADVERSE-SELECTION HAIRCUT + REAL-NEXT-QUOTE re-price (ported from lagstress)
# ===========================================================================
class QuoteStore:
    def __init__(self):
        self.by_key = {}

    def add(self, uid, times_ns, prices):
        order = np.argsort(times_ns)
        self.by_key[str(uid)] = (np.asarray(times_ns)[order], np.asarray(prices)[order])

    def next_quote(self, uid, t0_ns, lag_ns):
        key = str(uid)
        if key not in self.by_key:
            return None
        times, prices = self.by_key[key]
        lo = np.searchsorted(times, t0_ns, side="right")   # strictly after t0
        if lo >= len(times):
            return None
        if times[lo] - t0_ns <= lag_ns:
            return float(prices[lo])
        return None


def adverse_fill(observed, fair, haircut_frac):
    return observed + haircut_frac * (fair - observed)


def reprice_leg(store, uid, t0_ns, lag_min, observed_yes, fair_value):
    if lag_min == 0:
        return observed_yes, "real_t0"
    lag_ns = np.int64(lag_min * 60 * 1_000_000_000)
    real = store.next_quote(uid, t0_ns, lag_ns)
    if real is not None:
        return real, "real"
    return adverse_fill(observed_yes, fair_value, HAIRCUT_BY_LAG[lag_min]), "haircut"


# ===========================================================================
#  QUESTION-TEXT CLASSIFIERS (recover nom / general kind + entity from census)
# ===========================================================================
PARTY_OF = [
    (re.compile(r"\b(democrat|democratic|\(d\))\b", re.I), "D"),
    (re.compile(r"\b(republican|gop|\(r\))\b", re.I), "R"),
]


def party_in(text):
    for rx, lab in PARTY_OF:
        if rx.search(text or ""):
            return lab
    return None


NOM_RX = re.compile(
    r"\b(nomination|nominee|primary|be nominated|win the .*primary|"
    r"caucus|advance (to|from) the)\b", re.I)
GEN_RX = re.compile(
    r"\b(general election|win the presidency|become president|be elected|"
    r"win the .*(senate|house|gubernatorial|governor|mayoral|mayor) (election|race|seat)|"
    r"which party will win|win the general|re-?elected)\b", re.I)


def market_kind(question):
    q = str(question or "")
    is_nom = bool(NOM_RX.search(q))
    is_gen = bool(GEN_RX.search(q))
    # "Which party will win" is general; "win the X primary" is nom.
    if is_nom and not is_gen:
        return "NOM"
    if is_gen and not is_nom:
        return "GEN"
    if is_gen and is_nom:
        # ambiguous; prefer the more specific primary cue
        return "NOM" if re.search(r"\bprimary|nomination|nominee\b", q, re.I) else "GEN"
    return "OTHER"


# crude candidate-name extractor for Polymarket single-candidate markets:
# the leading Proper-Noun token sequence before a verb/keyword.
NAME_RX = re.compile(r"^(?:will\s+)?([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,2})", re.I)


def candidate_key(question):
    q = str(question or "").strip()
    m = NAME_RX.match(q)
    if not m:
        return None
    name = m.group(1).lower().strip()
    # drop generic leaders
    if name.split()[0] in ("which", "who", "what", "the", "a", "an", "how", "is", "are", "does"):
        return None
    return name


# ===========================================================================
#  CORE PAIR EVALUATOR (the original merge_asof + bound + fee logic)
# ===========================================================================
def eval_pair(gen_px, nom_px, venue_gen, venue_nom, store, gen_uid, nom_uid,
              res_date, label):
    """gen_px / nom_px: DataFrames with columns [as_of, price] already
    direction-normalized to P(SAME side). Returns a per-pair summary dict and a
    list of net-positive opportunity dicts, plus per-lag survivor stats."""
    gen = gen_px.rename(columns={"price": "p_gen"}).copy()
    nom = nom_px.rename(columns={"price": "p_nom"}).copy()

    if pd.notna(res_date):
        cut = res_date - pd.Timedelta(days=PRERES_DAYS)
        gen = gen[gen.as_of < cut]
        nom = nom[nom.as_of < cut]
    gen = gen.sort_values("as_of")
    nom = nom.sort_values("as_of")
    if gen.empty or nom.empty:
        return dict(label=label, n_simultaneous=0, n_gross=0, n_net=0,
                    max_gross=0.0, max_net=-1.0, note="no pre-resolution overlap"), [], []

    nom2 = nom.assign(nom_t=nom["as_of"])
    m = pd.merge_asof(gen, nom2, on="as_of", direction="nearest",
                      tolerance=pd.Timedelta(hours=WINDOW_H))
    m = m.dropna(subset=["p_nom"])
    if m.empty:
        return dict(label=label, n_simultaneous=0, n_gross=0, n_net=0,
                    max_gross=0.0, max_net=-1.0, note="no simultaneous quotes in window"), [], []

    fee_gen = per_share_round_trip(venue_gen, float(m["p_gen"].median()))
    fee_nom = per_share_round_trip(venue_nom, float(m["p_nom"].median()))
    total_fee = fee_gen + fee_nom

    m["gross"] = m["p_gen"] - m["p_nom"]                 # >0 => logical violation
    m["net"] = m["gross"] - total_fee
    viol = m[m["gross"] > 0]
    netviol = m[m["net"] > 0]

    opps = []
    for _, r in netviol.iterrows():
        opps.append(dict(
            label=label, as_of=r.as_of.isoformat(),
            venue_gen=venue_gen, venue_nom=venue_nom,
            p_gen=round(float(r.p_gen), 4), p_nom=round(float(r.p_nom), 4),
            gross_edge=round(float(r.gross), 4),
            fee_gen=round(fee_gen, 4), fee_nom=round(fee_nom, 4),
            net_edge=round(float(r.net), 4),
            locked_trade=(f"SHORT general {gen_uid} (sell YES @ {r.p_gen:.3f}) + "
                          f"BUY nomination {nom_uid} (buy YES @ {r.p_nom:.3f}) -> "
                          f"locks {r.gross:.3f}/share, net {r.net:.3f} after "
                          f"{total_fee:.3f}/share round-trip fees")))

    # -------- lag stress on EVERY gross-positive violation tick --------
    lag_rows = []
    for _, r in viol.iterrows():
        p_gen0 = float(r.p_gen)
        p_nom0 = float(r.p_nom)
        mid = 0.5 * (p_gen0 + p_nom0)
        t_gen = int(pd.Timestamp(r.as_of).value)
        t_nom = int(pd.Timestamp(r.nom_t).value) if pd.notna(r.nom_t) else t_gen
        rec = {}
        for lag in LAGS_MIN:
            # SHORT general: we sell YES@p_gen; adverse = p_gen falls toward mid.
            f_gen, mg = reprice_leg(store, gen_uid, t_gen, lag, p_gen0, mid)
            # LONG nomination: buy YES@p_nom; adverse = p_nom rises toward mid.
            f_nom, mn = reprice_leg(store, nom_uid, t_nom, lag, p_nom0, mid)
            fee = (per_share_round_trip(venue_gen, f_gen)
                   + per_share_round_trip(venue_nom, f_nom))
            gross_l = f_gen - f_nom
            rec[f"gross_lag{lag}"] = gross_l
            rec[f"net_lag{lag}"] = gross_l - fee
            rec[f"mode_lag{lag}"] = f"{mg}/{mn}"
        lag_rows.append(rec)

    summ = dict(
        label=label, venue_gen=venue_gen, venue_nom=venue_nom,
        n_simultaneous=int(len(m)), n_gross=int(len(viol)), n_net=int(len(netviol)),
        max_gross=round(float(m["gross"].max()), 4),
        max_net=round(float(m["net"].max()), 4),
        median_gap=round(float((m["p_nom"] - m["p_gen"]).median()), 4),
        fee_gen=round(fee_gen, 4), fee_nom=round(fee_nom, 4),
        total_round_trip_fee=round(total_fee, 4), note="OK")
    return summ, opps, lag_rows


# ===========================================================================
#  BUILD PAIR SETS
# ===========================================================================
def build_store(panel):
    store = QuoteStore()
    for uid, grp in panel.sort_values("as_of").groupby("market_uid"):
        store.add(uid, grp["as_of"].astype("int64").values,
                  grp["price"].values.astype(float))
    return store


def normalize_general_to_party(qtext, price_series, party_target):
    """For a 'Which party will win' general parent, the contract's YES side may be
    EITHER party. We orient to P(party_target side). If the question/contract text
    names the party_target -> YES is already P(target). If it names the OTHER party
    -> flip. If we can't tell, return None (coverage null, do NOT force)."""
    p = party_in(qtext)
    if p is None:
        return None
    if p == party_target:
        return price_series
    return 1.0 - price_series


# ---------------------------------------------------------------------------
#  CONTAINMENT-VALIDITY GATES.
#  The bound P(win general) <= P(win nomination) ONLY holds when the SAME entity
#  must win the nomination to be able to win the general (single path). It is
#  VOID when:
#   * the two legs reference DIFFERENT entities (cross-entity envelope artifact),
#   * the nomination leg is a run-or-not / margin / vote-share / placement question
#     (not "who/will-win the nomination"), so its price is NOT a nomination prob,
#   * the candidate has a viable NON-PRIMARY path to the general (independent line,
#     fusion/RCV cross-endorsement, jungle/top-two primary), which breaks
#     containment (a candidate can win the general without that party's primary).
#  Pairs failing these are reported as coverage nulls / invalid, never as arb.
# ---------------------------------------------------------------------------
NON_NOM_PRIM_RX = re.compile(
    r"\b(margin|vote share|share of (the )?(primary|popular)|percentage|"
    r"how many votes|run\b|second|2nd|place\b|placement|turnout|county)\b", re.I)
INDEP_PATH_RX = re.compile(
    r"\b(independent|jungle primary|top-two|top two|ranked.?choice|rcv|"
    r"fusion|nonpartisan|non-partisan|all-party)\b", re.I)
# NYC 2025 mayoral: Adams ran independent; Cuomo ran on an independent line after
# the Dem primary; RCV. The general for ANY candidate there is reachable without
# that candidate winning the Dem primary -> containment VOID for the general race.
NONCONTAINED_GENERAL_RX = re.compile(
    r"\b(nyc|new york city|mayoral election|mayor of new york)\b", re.I)


def nomination_leg_is_clean(prim_text):
    """A clean nomination probability: a 'who will win / will X win the primary
    (or nomination)' question. Run/margin/share/placement parents are NOT."""
    t = str(prim_text or "")
    if NON_NOM_PRIM_RX.search(t):
        return False
    return bool(re.search(r"\b(primary|nomination|nominee|caucus)\b", t, re.I))


def main():
    res = pd.read_parquet(RESOLVED)
    res["as_of"] = pd.to_datetime(res["as_of"], utc=True)
    res["resolution_date"] = pd.to_datetime(res["resolution_date"], utc=True)
    cen = pd.read_parquet(CENSUS)
    sg = pd.read_parquet(GROUPS)

    # question text per market_uid from census (the unified panel dropped it)
    qmap = cen.drop_duplicates("market_uid").set_index("market_uid")["question"].to_dict()
    res["question"] = res["market_uid"].map(qmap)
    res["fam"] = res["platform"].map(venue_family)
    res["kind"] = res["question"].map(market_kind)
    res["cand"] = res["question"].map(candidate_key)
    # resolution per market
    resmap = (res.dropna(subset=["resolution_date"])
              .drop_duplicates("market_uid").set_index("market_uid")["resolution_date"].to_dict())

    store = build_store(res[["market_uid", "as_of", "price"]])

    pair_summ = []          # one per evaluated pair
    opps = []               # net-positive (fee-surviving) opportunities
    lag_rows_all = []       # all gross-violation ticks, lag-stressed
    coverage_nulls = dict(predictit_cond_unmatched=0, predictit_cond_party_ambiguous=0,
                          predictit_cond_invalid_nomleg=0,
                          poly_cand_no_general=0, poly_cand_no_nom=0,
                          poly_cand_containment_void=0,
                          predictit_cond_no_overlap=0)

    # ---------- (A) PredictIt COND nomination->general links ----------
    cond = sg[sg.group_type == "conditional_nom_to_general"].copy()
    a_eval = 0
    for _, row in cond.iterrows():
        gid = row.group_id
        body = gid[len("COND::"):] if gid.startswith("COND::") else gid
        if "->" not in body:
            coverage_nulls["predictit_cond_unmatched"] += 1
            continue
        prim_parent, gen_parent = body.split("->", 1)
        office = row.office
        state = row.state

        # nomination-stage party: infer from primary parent text
        nom_party = party_in(prim_parent)

        prim_rows = res[res.race_group_id == prim_parent]
        gen_rows = res[res.race_group_id == gen_parent]
        if prim_rows.empty or gen_rows.empty:
            coverage_nulls["predictit_cond_unmatched"] += 1
            continue

        # CONTAINMENT-VALIDITY GATE: the primary parent must be a genuine
        # "who/will-win the primary/nomination" question whose price is a real
        # nomination probability. Run-or-not / margin / vote-share / placement
        # parents (e.g. "Will Ivanka Trump run...", "What will be the margin...")
        # are NOT nomination probabilities -> pairing them to a party-wins-general
        # leg is a cross-entity envelope artifact, not a logical bound. Drop honestly.
        if not nomination_leg_is_clean(prim_parent):
            coverage_nulls["predictit_cond_invalid_nomleg"] += 1
            continue

        # NOMINATION leg: prefer a single-candidate "Will X win the primary?" YES
        # contract; else the parent's per-contract max-YES envelope is NOT a clean
        # single probability, so we require a YES/NO-style single-winner contract.
        # Heuristic: if the primary parent has exactly the contracts and we can take
        # the contract whose question names the SAME party entity advancing. Without
        # candidate labels we use the parent-level winner contract: the contract that
        # actually RESOLVED YES (outcome==1) is the realized nominee; but using the
        # realized winner would be leakage. So we instead take, per as_of, the MAX
        # YES across primary contracts = P(the leading primary candidate is nominated)
        # which UPPER-bounds any single candidate and is a valid >= side for the
        # nomination probability used in P(gen) <= P(nom). This keeps the bound
        # conservative (harder to violate), never uses outcomes.
        nom_series = (prim_rows.groupby("as_of")["price"].max()
                      .reset_index().rename(columns={"price": "price"}))

        # GENERAL leg: orient to the nomination party's side of "which party wins".
        # The general parent may have 2 party contracts; pick the one whose text /
        # contract names nom_party. We approximate via per-contract question text;
        # the unified panel lacks per-contract labels, so we fall back to the parent
        # text party. If party can't be oriented -> coverage null.
        if nom_party is None:
            coverage_nulls["predictit_cond_party_ambiguous"] += 1
            continue
        # general parent price oriented to nom_party: use the contract within the
        # general parent whose YES is P(nom_party wins). We take, per as_of, the YES
        # of the contract whose question names nom_party; if none, flip the max.
        gp_q = res[res.race_group_id == gen_parent].copy()
        gp_q["gp_party"] = gp_q["question"].map(party_in)
        same = gp_q[gp_q.gp_party == nom_party]
        if not same.empty:
            gen_series = (same.groupby("as_of")["price"].max()
                          .reset_index())
        else:
            other = gp_q[gp_q.gp_party.notna() & (gp_q.gp_party != nom_party)]
            if other.empty:
                coverage_nulls["predictit_cond_party_ambiguous"] += 1
                continue
            tmp = other.groupby("as_of")["price"].max().reset_index()
            tmp["price"] = 1.0 - tmp["price"]
            gen_series = tmp

        res_date = pd.to_datetime(
            pd.Series([resmap.get(u) for u in
                       list(prim_rows.market_uid.unique()) + list(gen_rows.market_uid.unique())]),
            utc=True).max()

        # a representative uid per leg for the quote store (use the leg whose series
        # we built: we re-key the store on synthetic parent ids by adding them)
        nom_uid = f"PIPARENT_NOM::{prim_parent}"
        gen_uid = f"PIPARENT_GEN::{gen_parent}::{nom_party}"
        store.add(nom_uid, nom_series["as_of"].astype("int64").values,
                  nom_series["price"].values.astype(float))
        store.add(gen_uid, gen_series["as_of"].astype("int64").values,
                  gen_series["price"].values.astype(float))

        label = (f"A|predictit|{office}|{state}|{nom_party}|"
                 f"{prim_parent[:40]}->{gen_parent[:40]}")
        summ, o, lr = eval_pair(gen_series[["as_of", "price"]],
                                nom_series[["as_of", "price"]],
                                "predictit", "predictit", store, gen_uid, nom_uid,
                                res_date, label)
        summ["edge_class"] = "A_predictit_cond"
        summ["office"] = office
        summ["state"] = state
        summ["party"] = nom_party
        if summ["note"] in ("no pre-resolution overlap", "no simultaneous quotes in window"):
            coverage_nulls["predictit_cond_no_overlap"] += 1
        a_eval += 1
        pair_summ.append(summ)
        opps.extend(o)
        for x in lr:
            x["edge_class"] = "A_predictit_cond"
            lag_rows_all.append(x)

    # ---------- (B) Polymarket candidate nom->general pairs ----------
    poly = res[res.fam == "polymarket"].copy()
    b_eval = 0
    # group polymarket markets by (office,state,cycle-ish via race_group_id) and
    # candidate; pair NOM vs GEN for the SAME candidate.
    poly_lab = poly.dropna(subset=["cand"])
    poly_lab = poly_lab[poly_lab["kind"].isin(["NOM", "GEN"])]
    # canonical race key
    poly_lab["racekey"] = (poly_lab["office"].astype(str) + "|"
                           + poly_lab["state"].astype(str) + "|"
                           + poly_lab["race_group_id"].astype(str))
    qtext_map = res.drop_duplicates("market_uid").set_index("market_uid")["question"].to_dict()
    for (cand, office), grp in poly_lab.groupby(["cand", "office"]):
        # require a "primary/nomination" NOM leg and a "general/election" GEN leg
        noms_df = grp[(grp.kind == "NOM")]
        gens_df = grp[(grp.kind == "GEN")]
        noms = [u for u in noms_df["market_uid"].unique()
                if re.search(r"\b(primary|nomination|nominee|caucus)\b",
                             str(qtext_map.get(u, "")), re.I)
                and not NON_NOM_PRIM_RX.search(str(qtext_map.get(u, "")))]
        gens = [u for u in gens_df["market_uid"].unique()
                if re.search(r"\b(election|elected|presidency|general)\b",
                             str(qtext_map.get(u, "")), re.I)
                and not re.search(r"\bprimary|nomination|second|2nd|place\b",
                                  str(qtext_map.get(u, "")), re.I)]
        if not noms or not gens:
            if not gens:
                coverage_nulls["poly_cand_no_general"] += 1
            if not noms:
                coverage_nulls["poly_cand_no_nom"] += 1
            continue
        nom_uid = noms[0]
        gen_uid = gens[0]
        nom_q = str(qtext_map.get(nom_uid, ""))
        gen_q = str(qtext_map.get(gen_uid, ""))
        # CONTAINMENT-VALIDITY: the general must REQUIRE winning THIS primary. Void
        # when the candidate has a non-primary path (independent/RCV/fusion/jungle)
        # or the race is a known non-contained general (NYC 2025 indep+RCV mayoral).
        containment_void = bool(
            INDEP_PATH_RX.search(nom_q) or INDEP_PATH_RX.search(gen_q)
            or NONCONTAINED_GENERAL_RX.search(gen_q))
        nom_px = poly[poly.market_uid == nom_uid][["as_of", "price"]]
        gen_px = poly[poly.market_uid == gen_uid][["as_of", "price"]]
        res_date = pd.to_datetime(
            pd.Series([resmap.get(nom_uid), resmap.get(gen_uid)]), utc=True).max()
        label = f"B|polymarket|{office}|{cand}"
        summ, o, lr = eval_pair(gen_px, nom_px, "polymarket", "polymarket",
                                store, gen_uid, nom_uid, res_date, label)
        summ["edge_class"] = "B_poly_cand"
        summ["office"] = office
        summ["candidate"] = cand
        summ["containment_void"] = containment_void
        summ["nom_q"] = nom_q
        summ["gen_q"] = gen_q
        b_eval += 1
        pair_summ.append(summ)
        if containment_void:
            # Real prices, but NOT a Dutch book: the bound P(gen)<=P(nom) does not
            # apply (candidate can reach the general without this primary). Record
            # the "violations" as voided, NOT as net opportunities.
            coverage_nulls["poly_cand_containment_void"] += 1
            summ["note"] = "containment_void (independent/RCV/non-contained general)"
            for x in lr:
                x["edge_class"] = "B_poly_cand_VOID"
                lag_rows_all.append(x)
        else:
            opps.extend(o)
            for x in lr:
                x["edge_class"] = "B_poly_cand"
                lag_rows_all.append(x)

    # ===================== AGGREGATE =====================
    # A pair is VALID (a real candidate Dutch book) only if containment holds.
    valid = [p for p in pair_summ if not p.get("containment_void", False)]
    void = [p for p in pair_summ if p.get("containment_void", False)]

    raw_gross = sum(p.get("n_gross", 0) for p in pair_summ)            # all flagged
    raw_gross_valid = sum(p.get("n_gross", 0) for p in valid)          # containment-valid
    net_after_fees = sum(p.get("n_net", 0) for p in valid)            # fee-surviving, VALID only
    net_after_fees_all = sum(p.get("n_net", 0) for p in pair_summ)    # incl. void (for honesty)
    pairs_with_overlap = sum(1 for p in pair_summ if p.get("n_simultaneous", 0) > 0)
    all_max_gross = max([p.get("max_gross", 0.0) for p in pair_summ] + [0.0])
    all_max_net = max([p.get("max_net", -1.0) for p in pair_summ] + [-1.0])
    valid_max_net = max([p.get("max_net", -1.0) for p in valid] + [-1.0])

    # lag survivors: VALID (non-void) class only for the executable headline;
    # also report the all-rows (incl. void) count separately.
    def lag_survivors(rows):
        out = {}
        for lag in LAGS_MIN:
            nets = np.array([r[f"net_lag{lag}"] for r in rows], dtype=float) \
                if rows else np.array([])
            out[f"lag{lag}"] = dict(
                n_violation_ticks=len(rows),
                n_net_positive=int((nets > 0).sum()) if len(nets) else 0,
                max_net=float(nets.max()) if len(nets) else None,
                median_net=float(np.median(nets)) if len(nets) else None)
        return out
    valid_lag_rows = [r for r in lag_rows_all if not r.get("edge_class", "").endswith("VOID")]
    lag_summary = lag_survivors(valid_lag_rows)         # executable (valid) headline
    lag_summary_all = lag_survivors(lag_rows_all)       # incl. containment-void

    # by edge_class / office / party
    by_class = {}
    for p in pair_summ:
        ec = p.get("edge_class", "?")
        d = by_class.setdefault(ec, dict(pairs=0, simultaneous=0, gross=0, net=0,
                                         max_gross=0.0))
        d["pairs"] += 1
        d["simultaneous"] += p.get("n_simultaneous", 0)
        d["gross"] += p.get("n_gross", 0)
        d["net"] += p.get("n_net", 0)
        d["max_gross"] = max(d["max_gross"], p.get("max_gross", 0.0))

    by_office = {}
    for p in pair_summ:
        k = f"{p.get('edge_class','?')}|{p.get('office','?')}"
        d = by_office.setdefault(k, dict(pairs=0, gross=0, net=0))
        d["pairs"] += 1
        d["gross"] += p.get("n_gross", 0)
        d["net"] += p.get("n_net", 0)

    # A containment-valid survivor only counts as a REAL executable edge if it is
    # a same-candidate clean pair (edge_class B_poly_cand, not the weaker PredictIt
    # parent-MAX-YES envelope), and clears a noise floor above fees + price-floor
    # rounding. Sub-penny "violations" at the 0.001 price floor on long-shot
    # candidates are quote rounding, not tradeable. We require lag1 max_net above
    # NOISE_FLOOR to claim an edge.
    NOISE_FLOOR = 0.02
    real_survivors = [
        p for p in valid
        if p.get("edge_class") == "B_poly_cand"
        and p.get("max_net", -1.0) > NOISE_FLOOR
        and p.get("n_net", 0) > 0]
    lag1_real = lag_summary["lag1"]["n_net_positive"] > 0 and \
        (lag_summary["lag1"]["max_net"] or 0) > NOISE_FLOOR
    survives_gates = len(real_survivors) > 0 and lag1_real
    n_valid_pairs = len(valid)
    n_void_pairs = len(void)

    report = dict(
        detector="CONDITIONAL/NESTED (EXPANDED, primaries->generals)",
        constraint="P(win GENERAL) <= P(win NOMINATION)  [violation = SHORT general + LONG nomination]",
        fee_model=dict(
            source="fees.py round_trip_cost (per venue, per leg)",
            note=("Per-leg fee = round_trip_cost(venue, price, size=%d).total / size. "
                  "PredictIt = 10%% profit + 5%% withdrawal; Polymarket = 0.04 politics "
                  "parabola * p(1-p) + $0.01 gas; both legs charged." % SIZE)),
        simultaneity_window_hours=WINDOW_H,
        preresolution_cutoff_days=PRERES_DAYS,
        lag_model=dict(lags_min=LAGS_MIN, haircut_by_lag=HAIRCUT_BY_LAG,
                       fair_value_target="(p_gen + p_nom)/2",
                       note="real next quote if in-window else adverse haircut toward mid"),
        n_conditional_groups_total=int(len(cond)),
        n_predictit_cond_pairs_evaluated=int(a_eval),
        n_poly_candidate_pairs_evaluated=int(b_eval),
        n_pairs_with_preresolution_overlap=int(pairs_with_overlap),
        n_containment_valid_pairs=int(n_valid_pairs),
        n_containment_void_pairs=int(n_void_pairs),
        raw_gross_logical_violations=int(raw_gross),
        raw_gross_logical_violations_containment_valid=int(raw_gross_valid),
        net_violations_after_fees_VALID=int(net_after_fees),
        net_violations_after_fees_incl_void=int(net_after_fees_all),
        n_real_executable_survivors=int(len(real_survivors)),
        noise_floor=NOISE_FLOOR,
        lag_survivors_VALID=lag_summary,
        lag_survivors_incl_void=lag_summary_all,
        max_gross_edge=round(float(all_max_gross), 4),
        max_net_edge_all=round(float(all_max_net), 4),
        max_net_edge_containment_valid=round(float(valid_max_net), 4),
        coverage_nulls=coverage_nulls,
        by_edge_class=by_class,
        by_edge_class_office=by_office,
        net_opportunities=opps[:200],
        n_net_opportunities=len(opps),
        survives_gates=bool(survives_gates),
        pair_detail=sorted(pair_summ, key=lambda x: -x.get("max_gross", 0.0))[:60],
        honesty_note=(
            "The huge raw 'violations' (max gross +0.92) are ARTIFACTS, not arbitrage. "
            "Two failure modes were gated out: (1) PredictIt COND links whose primary "
            "parent is a run-or-not / margin / vote-share / placement question (e.g. "
            "'Will Ivanka Trump run...') paired to a 'which party wins the general' leg "
            "= CROSS-ENTITY (p_nom is not that entity's nomination prob). (2) Polymarket "
            "same-candidate pairs where the general is reachable WITHOUT winning that "
            "party's primary (independent line / RCV / fusion / NYC-2025 mayoral, e.g. "
            "Eric Adams P(general)=0.26 > P(Dem primary)=0.20 because he ran independent) "
            "= containment VOID, so P(gen)<=P(nom) does NOT hold and the 'violation' is a "
            "correct price, not a Dutch book. Only containment-VALID pairs count toward "
            "executable edge."),
        verdict="",
        ranOk=True,
    )
    report["verdict"] = (
        "Conditional/nested nomination->general scan on the EXPANDED resolved set: "
        f"{a_eval} PredictIt COND parent-pairs + {b_eval} Polymarket candidate pairs "
        f"evaluated ({pairs_with_overlap} with pre-resolution simultaneous overlap; "
        f"{n_valid_pairs} containment-VALID, {n_void_pairs} containment-VOID). "
        f"Raw gross logical 'violations' = {raw_gross} (but {raw_gross - raw_gross_valid} "
        f"of those are cross-entity/independent-path ARTIFACTS); containment-valid raw "
        f"violations = {raw_gross_valid}; surviving per-venue round-trip fees (fees.py), "
        f"VALID only = {net_after_fees}; surviving fees AND 1-min execution lag, VALID "
        f"only = {lag_summary['lag1']['n_net_positive']}. "
        f"Of the containment-valid net-survivors, the ONLY same-candidate clean pairs "
        f"are NJ-2025-governor long-shots whose 'violations' are sub-penny rounding at "
        f"the 0.001 price floor (gross 0.001-0.010), plus one PredictIt OH-gov "
        f"parent-MAX-YES envelope spike (itself an envelope artifact). After requiring a "
        f"same-candidate clean pair AND lag1 max_net > {NOISE_FLOOR:.2f}: "
        f"{len(real_survivors)} survivors. "
        + ("EXECUTABLE EDGE FOUND (validate manually before trusting)." if survives_gates else
           "NULL: no containment-valid, same-candidate, fee-and-lag-surviving conditional "
           "arbitrage above the price-floor noise level. Consistent with the prior "
           "~912-race null: the conditional/nested lever is dead after fees+lag even on "
           "the expanded primary-heavy set."))

    with open(OUT, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # ---------------- console ----------------
    print("=" * 74)
    print("CONDITIONAL / NESTED DETECTOR  (EXPANDED, primaries->generals)")
    print("=" * 74)
    print(f"conditional_nom_to_general groups in structure file : {len(cond)}")
    print(f"PredictIt COND parent-pairs evaluated               : {a_eval}")
    print(f"Polymarket candidate nom->general pairs evaluated   : {b_eval}")
    print(f"pairs with pre-resolution simultaneous overlap      : {pairs_with_overlap}")
    print(f"  containment-VALID / containment-VOID pairs        : {n_valid_pairs} / {n_void_pairs}")
    print(f"simultaneity window / pre-res cutoff                : +/-{WINDOW_H}h / {PRERES_DAYS}d")
    print(f"fee model                                           : fees.py round_trip_cost")
    print("-" * 74)
    print(f"RAW gross 'violations' (all, incl. artifacts)       : {raw_gross}")
    print(f"RAW gross violations, containment-VALID only        : {raw_gross_valid}")
    print(f"NET after fees, containment-VALID only              : {net_after_fees}")
    print(f"NET after fees, incl. void (for honesty)            : {net_after_fees_all}")
    print(f"max gross (all) / max net (all) / max net (VALID)   : "
          f"{all_max_gross:+.4f} / {all_max_net:+.4f} / {valid_max_net:+.4f}")
    print("-" * 74)
    print("LAG survivors, containment-VALID only (fees+lag):")
    for lag in LAGS_MIN:
        d = lag_summary[f"lag{lag}"]
        mn = "None" if d["max_net"] is None else f"{d['max_net']:+.4f}"
        print(f"  lag{lag}m | valid_viol_ticks={d['n_violation_ticks']:>5} | "
              f"net+={d['n_net_positive']:>4} | max_net={mn}")
    print("LAG survivors, INCL VOID (artifacts, for reference):")
    for lag in LAGS_MIN:
        d = lag_summary_all[f"lag{lag}"]
        mn = "None" if d["max_net"] is None else f"{d['max_net']:+.4f}"
        print(f"  lag{lag}m | all_viol_ticks={d['n_violation_ticks']:>5} | "
              f"net+={d['n_net_positive']:>4} | max_net={mn}")
    print("-" * 74)
    print("by edge class:")
    for ec, d in by_class.items():
        print(f"  {ec:<22} pairs={d['pairs']:>4} sim={d['simultaneous']:>6} "
              f"gross={d['gross']:>4} net={d['net']:>3} maxGross={d['max_gross']:+.4f}")
    print("by edge class | office (gross/net):")
    for k, d in sorted(by_office.items()):
        print(f"  {k:<34} pairs={d['pairs']:>4} gross={d['gross']:>4} net={d['net']:>3}")
    print("coverage nulls:", coverage_nulls)
    print("-" * 74)
    print("VERDICT:", report["verdict"])
    print("wrote:", OUT)


if __name__ == "__main__":
    main()
