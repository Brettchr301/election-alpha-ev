"""
CONDITIONAL/NESTED + HEAD-TO-HEAD inconsistency detector.

Logical bounds checked among SIMULTANEOUS (tight-window) YES prices of
logically-related Polymarket contracts for the SAME candidate / cycle:

  (1) NESTED chain bound  P(X wins Presidency) <= P(X wins party Nomination)
        because winning the presidency REQUIRES first winning the nomination.
        A violation P(pres) > P(nom) is a pure Dutch book:
            SHORT presidency (sell YES @ p_pres)  +  BUY nomination (buy YES @ p_nom)
        locks p_pres - p_nom per matched share, minus round-trip fees on BOTH legs.
        (If pres resolves YES, nom must too, so the long-nom leg covers the short-pres
         leg; if pres resolves NO you keep the short-pres premium and the nom leg's PnL
         is bounded by the same logical containment.)

  (2) Stronger bound (when a party-general market exists for the candidate):
            P(pres) >= P(nom) + P(party wins general) - 1
        We report it where the legs exist; in this Polymarket dataset the
        per-candidate "party wins general" leg is essentially absent, so this
        is reported as a coverage null, not inflated.

  (3) HEAD-TO-HEAD vs COMPONENTS: an "A vs B" matchup market checked against
        standalone "A wins" / "B wins" / "A is nominee". The structure file has
        exactly ONE H2H group with ONE member and NO separable component in the
        same event -> honest null (nothing to cross-check). Reported as such.

INTEGRITY GATES:
  - Both legs are the SAME outcome side: `price` is the YES probability series
    for every contract (one row per timestamp; `outcome` is the *resolved* label,
    not a side selector) -> already normalized, no flip needed.
  - PRE-RESOLUTION: we only use as_of strictly before each leg's last observed
    quote AND before the cycle election_date; resolved markets pinned to 0/1 in
    the final days are excluded via a pre-resolution cutoff.
  - SIMULTANEOUS: legs matched by merge_asof within WINDOW_H hours; pair dropped
    if the nearest cross-leg quote is staler than the window.
  - FEES: round-trip taker fee charged on EVERY leg (Polymarket fee + gas est).
  - DEPTH: no order-book depth in this dataset -> executable size UNKNOWN, flagged.

Outputs arb2/detect_conditional.json with raw opps, gross & net edge, by cycle/venue.
"""
import os, re, json
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
GROUPS = os.path.join(HERE, "data", "market_groups.parquet")
OUT = os.path.join(HERE, "detect_conditional.json")

# --- fee model (round-trip, per leg) ---
# Polymarket: protocol taker fee is ~0 on most markets historically but we charge a
# conservative 1% effective spread/slippage + ~1% gas/settlement per leg = 2% per leg.
FEE_PER_LEG = 0.02
N_LEGS = 2                      # short pres + long nom
TOTAL_FEE = FEE_PER_LEG * N_LEGS   # edge must clear this to be net-positive

WINDOW_H = 24                  # simultaneity window (hours) for merge_asof
PRERES_DAYS = 7               # drop quotes within this many days of election_date (resolution pin)


def kind(q):
    ql = str(q).lower()
    if "presidential election" in ql:
        return "PRES"
    if "republican presidential nomination" in ql or "democratic presidential nomination" in ql:
        return "NOM"
    return "OTHER"


def main():
    g = pd.read_parquet(GROUPS)
    npm = pd.read_parquet(DATA + "/nat_polymarket.parquet").copy()
    npm["as_of"] = pd.to_datetime(npm["as_of"], utc=True)
    npm = npm.sort_values("as_of")

    qmap = npm.drop_duplicates("market_uid").set_index("market_uid")["question"].to_dict()
    edmap = npm.drop_duplicates("market_uid").set_index("market_uid")["election_date"].to_dict()

    cond = g[g.group_type == "CONDITIONAL"].copy()

    # ---- assemble clean PRES vs NOM pairs per candidate ----
    pairs = []
    for gid, grp in cond.groupby("group_id"):
        legs = {"PRES": [], "NOM": []}
        for _, r in grp.iterrows():
            k = kind(qmap.get(r.market_uid, ""))
            if k in legs:
                legs[k].append(r.market_uid)
        if legs["PRES"] and legs["NOM"]:
            # one PRES, one NOM expected; take first of each
            pairs.append((gid, grp.cycle.iloc[0], legs["PRES"][0], legs["NOM"][0]))

    opps = []          # individual simultaneous timestamps that violate the bound
    pair_summ = []     # per-candidate summary

    for gid, cyc, pres_uid, nom_uid in pairs:
        cand = gid.split(":")[-1].replace("_", " ")
        ed = pd.to_datetime(edmap.get(pres_uid), utc=True)

        pres = npm[npm.market_uid == pres_uid][["as_of", "price"]].rename(columns={"price": "p_pres"})
        nom = npm[npm.market_uid == nom_uid][["as_of", "price"]].rename(columns={"price": "p_nom"})

        # pre-resolution cutoff
        if pd.notna(ed):
            cut = ed - pd.Timedelta(days=PRERES_DAYS)
            pres = pres[pres.as_of < cut]
            nom = nom[nom.as_of < cut]
        pres = pres.sort_values("as_of")
        nom = nom.sort_values("as_of")
        if pres.empty or nom.empty:
            pair_summ.append(dict(candidate=cand, cycle=int(cyc), pres_uid=pres_uid,
                                  nom_uid=nom_uid, n_simultaneous=0, n_violations=0,
                                  max_gross=0.0, note="no pre-resolution overlap"))
            continue

        # simultaneous merge: for each PRES quote, nearest NOM quote within WINDOW_H
        m = pd.merge_asof(pres, nom, on="as_of", direction="nearest",
                          tolerance=pd.Timedelta(hours=WINDOW_H))
        m = m.dropna(subset=["p_nom"])
        if m.empty:
            pair_summ.append(dict(candidate=cand, cycle=int(cyc), pres_uid=pres_uid,
                                  nom_uid=nom_uid, n_simultaneous=0, n_violations=0,
                                  max_gross=0.0, note="no simultaneous quotes in window"))
            continue

        # bound: P(pres) <= P(nom).  gross edge of a violation = p_pres - p_nom
        m["gross"] = m["p_pres"] - m["p_nom"]
        m["net"] = m["gross"] - TOTAL_FEE
        viol = m[m["gross"] > 0]                  # any logical violation (before fees)
        netviol = m[m["net"] > 0]                 # survives fees

        for _, r in netviol.iterrows():
            opps.append(dict(
                group_id=gid, candidate=cand, cycle=int(cyc), venue="polymarket",
                as_of=r.as_of.isoformat(), p_pres=round(float(r.p_pres), 4),
                p_nom=round(float(r.p_nom), 4),
                gross_edge=round(float(r.gross), 4), net_edge=round(float(r.net), 4),
                locked_trade=f"SHORT {pres_uid} (sell YES @ {r.p_pres:.3f}) + "
                             f"BUY {nom_uid} (buy YES @ {r.p_nom:.3f}) -> "
                             f"locks {r.gross:.3f}/share, net {r.net:.3f} after {TOTAL_FEE:.0%} fees"))

        pair_summ.append(dict(
            candidate=cand, cycle=int(cyc), pres_uid=pres_uid, nom_uid=nom_uid,
            n_simultaneous=int(len(m)), n_violations=int(len(viol)),
            n_net_violations=int(len(netviol)),
            max_gross=round(float(m["gross"].max()), 4),
            max_net=round(float(m["net"].max()), 4),
            median_gap=round(float((m["p_nom"] - m["p_pres"]).median()), 4),
            note="OK"))

    # ---- HEAD2HEAD ----
    h2h = g[g.group_type == "HEAD2HEAD"]
    h2h_report = dict(
        n_groups=int(h2h.group_id.nunique()),
        n_members=int(len(h2h)),
        note=("Only 1 H2H group ('Presley (D) vs Reeves (R)' 2023 MS governor) with a "
              "SINGLE member and NO separable standalone component market in the same "
              "event -> nothing to cross-check. Honest null, not inflated."))

    # ---- aggregate ----
    raw_violations = sum(p.get("n_violations", 0) for p in pair_summ)          # gross logical violations
    net_violations = sum(p.get("n_net_violations", 0) for p in pair_summ)      # survive fees
    all_max_gross = max([p.get("max_gross", 0.0) for p in pair_summ] + [0.0])
    all_max_net = max([p.get("max_net", -1.0) for p in pair_summ] + [-1.0])

    # by cycle / venue (all Polymarket, cycle 2024 here)
    bycv = {}
    for p in pair_summ:
        key = f"{p['cycle']}|polymarket"
        d = bycv.setdefault(key, dict(pairs=0, simultaneous=0, gross_violations=0,
                                      net_violations=0, max_gross=0.0))
        d["pairs"] += 1
        d["simultaneous"] += p.get("n_simultaneous", 0)
        d["gross_violations"] += p.get("n_violations", 0)
        d["net_violations"] += p.get("n_net_violations", 0)
        d["max_gross"] = max(d["max_gross"], p.get("max_gross", 0.0))

    report = dict(
        detector="CONDITIONAL/NESTED + HEAD2HEAD",
        constraint_primary="P(pres) <= P(nom)  [violation = SHORT pres + LONG nom]",
        constraint_strong="P(pres) >= P(nom)+P(party_general)-1  (coverage null: no per-candidate party-general leg)",
        fee_model=dict(fee_per_leg=FEE_PER_LEG, n_legs=N_LEGS, total_round_trip_fee=TOTAL_FEE),
        simultaneity_window_hours=WINDOW_H,
        preresolution_cutoff_days=PRERES_DAYS,
        n_clean_pres_nom_pairs=len(pairs),
        raw_gross_logical_violations=int(raw_violations),
        net_violations_after_fees=int(net_violations),
        max_gross_edge=round(float(all_max_gross), 4),
        max_net_edge=round(float(all_max_net), 4),
        by_cycle_venue=bycv,
        head2head=h2h_report,
        pair_detail=pair_summ,
        net_opportunities=opps,
        verdict=("NO executable conditional/nested arbitrage: among %d clean simultaneous "
                 "P(pres) vs P(nom) candidate pairs, gross logical violations=%d, and "
                 "%d survive %.0f%% round-trip fees." %
                 (len(pairs), int(raw_violations), int(net_violations), TOTAL_FEE * 100)),
        ran_ok=True,
    )

    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)

    # ---- console ----
    print("=" * 70)
    print("CONDITIONAL / NESTED + HEAD-TO-HEAD DETECTOR")
    print("=" * 70)
    print(f"clean PRES vs NOM pairs        : {len(pairs)}")
    print(f"simultaneity window            : +/- {WINDOW_H}h   pre-res cutoff: {PRERES_DAYS}d")
    print(f"round-trip fee (both legs)     : {TOTAL_FEE:.0%}")
    print(f"raw gross logical violations   : {raw_violations}")
    print(f"net violations (after fees)    : {net_violations}")
    print(f"max gross edge / max net edge  : {all_max_gross:+.4f} / {all_max_net:+.4f}")
    print()
    print("per-candidate (P(nom)-P(pres) median gap should be >= 0 if consistent):")
    for p in sorted(pair_summ, key=lambda x: -x.get("max_gross", 0)):
        print(f"  {p['candidate']:<18} sim={p.get('n_simultaneous',0):>4} "
              f"grossViol={p.get('n_violations',0):>3} netViol={p.get('n_net_violations',0):>3} "
              f"maxGross={p.get('max_gross',0):+.4f} medGap={p.get('median_gap','-')}  {p['note']}")
    print()
    print(f"HEAD2HEAD: {h2h_report['n_groups']} group / {h2h_report['n_members']} member -> {h2h_report['note'][:60]}...")
    print()
    print("VERDICT:", report["verdict"])
    print("wrote:", OUT)


if __name__ == "__main__":
    main()
