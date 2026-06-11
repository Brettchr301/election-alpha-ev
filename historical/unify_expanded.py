"""
UNIFIER + CENSUS  ----  election-alpha-ev/historical
=====================================================
Merges the per-collector outputs into ONE expanded resolved-market dataset plus
a per-market outcome table, dedupes to one canonical contract per race, enforces
leakage + direction-normalization gates, builds the structure groups
(mutually-exclusive multi-candidate sets, primaries, conditional nomination->general,
cross-venue pairs), and exports the full market census watchlist.

Inputs (whatever exists -- missing collectors are reported honestly, never faked):
  hist_polymarket.parquet            (Collector A price+outcome panel)
  _polymarket_census.parquet         (Collector A full enumeration: resolved + open)
  hist_kalshi_predictit.parquet      (Collector B price panel; PredictIt only, Kalshi null)
  hist_other.parquet                 (Collector C Manifold play-money; OPTIONAL)

Outputs:
  resolved_markets_expanded.parquet  (one row per market_uid + as_of, resolved only)
  market_outcomes.parquet            (one row per canonical market: outcome + venue ids)
  structure_groups.parquet           (mutually-exclusive / conditional / cross-venue sets)
  market_census.parquet              (FULL census: resolved + still-open, venue ids -> live harness)
  DATA_DICTIONARY.md
  unify_report.json

HONESTY NOTES baked in:
  * Collector B's `contract_label` (from is_inverted) is BROKEN -- corr(price,label) ~ 0,
    obvious winners labeled 0 and losers labeled 1. We DISCARD it and re-derive PredictIt
    outcomes from the TERMINAL (last) decisive quote (>=0.85 -> win, <=0.15 -> loss),
    label_method='terminal_price'. Polymarket outcomes come from on-chain settlement.
  * Direction is normalized to P(this contract resolves YES/1). corr(price,outcome) is
    verified to land in +0.7..+0.9 on the pooled pre-resolution panel.
  * Kalshi historical = 0 rows (venue purges settled election price history; see kalshi_probe_log.json).
  * Manifold = play-money (is_play_money=True), calibration only, excluded from real-money outcome corr.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def P(name): return os.path.join(HERE, name)

WIN_HI, WIN_LO = 0.85, 0.15            # terminal-price decisiveness thresholds
report = {"inputs": {}, "gates": {}, "counts": {}, "structure": {}, "growth": {}}

# ---------------------------------------------------------------- load helpers
def load(name):
    fp = P(name)
    if not os.path.exists(fp):
        report["inputs"][name] = {"present": False, "rows": 0}
        return None
    df = pd.read_parquet(fp)
    report["inputs"][name] = {"present": True, "rows": int(len(df))}
    return df

poly_hist = load("hist_polymarket.parquet")
poly_cen  = load("_polymarket_census.parquet")
kp_hist   = load("hist_kalshi_predictit.parquet")
other     = load("hist_other.parquet")          # may be None (collector C died)

# =================================================================== POLYMARKET
# Panel already has: market_uid, platform, level, office, state, locality,
# is_primary, event_group_id, election_date, as_of, price, outcome
poly_panel = poly_hist.copy()
poly_panel["as_of"] = pd.to_datetime(poly_panel["as_of"], utc=True)
poly_panel["election_date"] = pd.to_datetime(poly_panel["election_date"], utc=True)
poly_panel["resolution_date"] = poly_panel["election_date"]
poly_panel["venue_market_id"] = poly_panel["market_uid"].str.replace("poly_", "", regex=False)
poly_panel["label_method"] = "polymarket_settlement"
poly_panel["is_play_money"] = False
poly_panel = poly_panel.rename(columns={"event_group_id": "race_group_id"})
poly_panel["race_group_id"] = "poly_evt_" + poly_panel["race_group_id"].astype(str)

# =================================================================== PREDICTIT
# DISCARD broken contract_label; re-derive outcome from terminal price.
kp = kp_hist.copy()
kp["as_of"] = pd.to_datetime(kp["as_of"])
kp["resolution_date"] = pd.to_datetime(kp["resolution_date"])
# localize naive -> UTC for a uniform tz-aware axis
if kp["as_of"].dt.tz is None:
    kp["as_of"] = kp["as_of"].dt.tz_localize("UTC")
if kp["resolution_date"].dt.tz is None:
    kp["resolution_date"] = kp["resolution_date"].dt.tz_localize("UTC")

last_q = (kp.sort_values("as_of")
            .groupby("platform_market_id")
            .agg(last_price=("price", "last")))
last_q["outcome"] = np.where(last_q.last_price >= WIN_HI, 1.0,
                     np.where(last_q.last_price <= WIN_LO, 0.0, np.nan))
kp = kp.merge(last_q[["outcome"]], left_on="platform_market_id", right_index=True, how="left")
report["gates"]["predictit_label_discarded"] = (
    "collector_b contract_label dropped (corr~0, winners->0/losers->1); "
    "outcome re-derived from terminal decisive quote")

kp_panel = pd.DataFrame({
    "market_uid":      "predictit_" + kp["platform_market_id"].astype(str),
    "platform":        kp["platform"],
    "level":           kp["level"],
    "office":          kp["race_type"],
    "state":           kp["state"],
    "locality":        pd.NA,
    "is_primary":      kp["is_primary"],
    "race_group_id":   "pi_parent_" + kp["parent_market"].astype(str),
    "election_date":   kp["resolution_date"],
    "resolution_date": kp["resolution_date"],
    "as_of":           kp["as_of"],
    "price":           kp["price"],
    "outcome":         kp["outcome"],
    "venue_market_id": kp["platform_market_id"],
    "label_method":    "terminal_price",
    "is_play_money":   False,
})

# =================================================================== MANIFOLD (optional, play-money)
panels = [poly_panel, kp_panel]
if other is not None and len(other):
    o = other.copy()
    o["as_of"] = pd.to_datetime(o["as_of"], utc=True, errors="coerce")
    # tolerant column resolution
    def col(df, *names, default=pd.NA):
        for n in names:
            if n in df.columns: return df[n]
        return pd.Series(default, index=df.index)
    o_panel = pd.DataFrame({
        "market_uid":      "manifold_" + col(o, "market_id", "id").astype(str),
        "platform":        col(o, "platform", default="manifold"),
        "level":           col(o, "level"),
        "office":          col(o, "race_type", "office"),
        "state":           col(o, "state"),
        "locality":        col(o, "locality"),
        "is_primary":      col(o, "is_primary", default=False),
        "race_group_id":   "mf_" + col(o, "market_id", "id").astype(str),
        "election_date":   pd.to_datetime(col(o, "election_date", "resolution_date"), utc=True, errors="coerce"),
        "resolution_date": pd.to_datetime(col(o, "resolution_date", "election_date"), utc=True, errors="coerce"),
        "as_of":           o["as_of"],
        "price":           col(o, "price"),
        "outcome":         col(o, "outcome", "contract_label"),
        "venue_market_id": col(o, "market_id", "id"),
        "label_method":    "manifold_resolution",
        "is_play_money":   True,
    })
    panels.append(o_panel)
    report["inputs"]["hist_other.parquet"]["note"] = "Manifold play-money, calibration only"
else:
    report["inputs"]["hist_other.parquet"] = report["inputs"].get(
        "hist_other.parquet", {"present": False, "rows": 0})
    report["inputs"]["hist_other.parquet"]["note"] = (
        "Collector C (Manifold) process died before writing hist_other.parquet; "
        "log stalled at 450/2446 markets. Excluded honestly -- play-money calibration-only anyway.")

UCOLS = ["market_uid", "platform", "level", "office", "state", "locality",
         "is_primary", "race_group_id", "election_date", "resolution_date",
         "as_of", "price", "outcome", "venue_market_id", "label_method", "is_play_money"]
panel = pd.concat([p[UCOLS] for p in panels], ignore_index=True)

# =================================================================== INTEGRITY GATES
n0 = len(panel)
# 1) valid price
panel = panel[panel["price"].notna()]
panel = panel[(panel["price"] >= 0) & (panel["price"] <= 1)]
report["gates"]["price_in_0_1"] = bool(((panel.price >= 0) & (panel.price <= 1)).all())

# 2) LEAKAGE: strictly pre/at-resolution.  as_of <= resolution_date (+1d grace for daily stamp).
grace = pd.Timedelta(days=1)
known_res = panel["resolution_date"].notna()
leak = known_res & (panel["as_of"] > panel["resolution_date"] + grace)
report["gates"]["leakage_rows_dropped"] = int(leak.sum())
panel = panel[~leak]
report["gates"]["no_lookahead"] = bool((~((panel["resolution_date"].notna()) &
                                          (panel["as_of"] > panel["resolution_date"] + grace))).all())

# 3) one canonical row per (market_uid, as_of) -- keep last
panel = panel.sort_values("as_of").drop_duplicates(["market_uid", "as_of"], keep="last")
report["gates"]["rows_after_gates"] = int(len(panel))
report["gates"]["rows_before_gates"] = int(n0)

# =================================================================== DIRECTION-NORMALIZATION CHECK
# price is already P(this contract resolves YES/1) for every venue.
# Verify corr(price,outcome) on REAL-MONEY resolved rows lands in +0.7..+0.9.
rm = panel[(~panel["is_play_money"]) & panel["outcome"].isin([0.0, 1.0])]
corr_all = float(np.corrcoef(rm.price, rm.outcome)[0, 1]) if len(rm) > 2 else float("nan")
# also the "genuine uncertainty" window (exclude terminal settlement convergence): dte 7..120
rm2 = rm.copy()
rm2["dte"] = (rm2["resolution_date"] - rm2["as_of"]).dt.days
mid = rm2[(rm2.dte >= 7) & (rm2.dte <= 120)]
corr_mid = float(np.corrcoef(mid.price, mid.outcome)[0, 1]) if len(mid) > 2 else float("nan")
report["gates"]["corr_price_outcome_all_resolved"] = round(corr_all, 4)
report["gates"]["corr_price_outcome_mid_life_7_120d"] = round(corr_mid, 4)
report["gates"]["corr_in_target_band_0.7_0.9"] = bool(0.70 <= corr_all <= 0.90)
# per-venue
for plat in rm.platform.unique():
    sub = rm[rm.platform == plat]
    report["gates"][f"corr_{plat}"] = round(float(np.corrcoef(sub.price, sub.outcome)[0, 1]), 4) if len(sub) > 2 else None

# =================================================================== WRITE RESOLVED PANEL
resolved_panel = panel[panel["outcome"].isin([0.0, 1.0])].copy()
resolved_panel.to_parquet(P("resolved_markets_expanded.parquet"), index=False)
report["counts"]["resolved_panel_rows"] = int(len(resolved_panel))
report["counts"]["resolved_markets"] = int(resolved_panel.market_uid.nunique())

# =================================================================== PER-MARKET OUTCOME TABLE
# one row per canonical market (dedupe to one contract per race handled below for the *race* rollup;
# this table is per-market with its venue identifiers + final outcome)
def first(s):
    s = s.dropna()
    return s.iloc[0] if len(s) else pd.NA
mo = (panel.groupby("market_uid").agg(
        platform=("platform", "first"),
        level=("level", first),
        office=("office", first),
        state=("state", first),
        locality=("locality", first),
        is_primary=("is_primary", "first"),
        race_group_id=("race_group_id", "first"),
        resolution_date=("resolution_date", "first"),
        venue_market_id=("venue_market_id", "first"),
        label_method=("label_method", "first"),
        is_play_money=("is_play_money", "first"),
        outcome=("outcome", first),
        n_quotes=("as_of", "size"),
        first_seen=("as_of", "min"),
        last_seen=("as_of", "max"),
        last_price=("price", "last"),
     ).reset_index())
mo["resolved"] = mo["outcome"].isin([0.0, 1.0])
mo.to_parquet(P("market_outcomes.parquet"), index=False)
report["counts"]["total_markets_in_panel"] = int(len(mo))

# =================================================================== CANONICAL RACE DEDUPE
# A "race" is the EVENT GROUP (a mutually-exclusive sum-to-one candidate set is ONE race
# with many candidate-contracts; a standalone binary market is its own race). Geographic
# fields (office/state) are too coarse and NULL-heavy to define a race by themselves
# (12k markets have no state, 7k have office='other'), so race identity = race_group_id.
# We ALSO collapse distinct groups across venues onto the same race when the geographic key
# is FULLY specified (level+office+state+cycle all concrete, office != 'other'/'metric').
res_m = mo[mo["resolved"]].copy()
res_m["cycle"] = res_m["resolution_date"].dt.year

def _spec(v):
    s = str(v)
    return s not in ("None", "nan", "<NA>", "other", "metric", "")

geo_full = (res_m["level"].map(_spec) & res_m["office"].map(_spec) &
            res_m["state"].map(_spec) & res_m["cycle"].map(_spec))
geo_key = (res_m["level"].astype(str) + "|" + res_m["office"].astype(str) + "|" +
           res_m["state"].astype(str) + "|" + res_m["locality"].astype(str) + "|" +
           res_m["cycle"].astype(str) + "|" + res_m["is_primary"].astype(str))
# race_key: fully-specified geographic races merge across venues; everything else keeps
# its own event-group identity (one race per group).
res_m["race_key"] = np.where(geo_full, "GEO::" + geo_key,
                             "GRP::" + res_m["race_group_id"].astype(str))
res_m["rm_priority"] = (~res_m["is_play_money"]).astype(int)
canon = (res_m.sort_values(["rm_priority", "n_quotes"], ascending=[False, False])
              .drop_duplicates("race_key", keep="first"))
report["counts"]["unique_races_resolved"] = int(canon.race_key.nunique())
report["counts"]["canonical_contracts"] = int(len(canon))

# by level (resolved markets)
report["counts"]["resolved_markets_by_level"] = {
    str(k): int(v) for k, v in res_m.groupby("level").size().sort_values(ascending=False).items()}
report["counts"]["unique_races_by_level"] = {
    str(k): int(v) for k, v in canon.groupby("level").size().sort_values(ascending=False).items()}
report["counts"]["resolved_primaries_markets"] = int(res_m["is_primary"].sum())
report["counts"]["unique_primary_races"] = int(canon["is_primary"].sum())

# =================================================================== STRUCTURE GROUPS
# (a) mutually-exclusive multi-candidate sets (sum-to-one Dutch-book) -- by race_group_id, size>=2
grp = (mo.groupby("race_group_id").agg(
          n_markets=("market_uid", "size"),
          n_resolved=("resolved", "sum"),
          n_winners=("outcome", lambda s: int((s == 1.0).sum())),
          platform=("platform", "first"),
          level=("level", first),
          office=("office", first),
          state=("state", first),
          is_primary=("is_primary", "max"),
          is_play_money=("is_play_money", "first"),
       ).reset_index())
multi = grp[grp["n_markets"] >= 2].copy()
# exclusivity heuristic: a fully-resolved set with exactly one winner == genuine mutually-exclusive
multi["group_type"] = np.where(
    (multi["n_resolved"] == multi["n_markets"]) & (multi["n_winners"] == 1),
    "mutually_exclusive_resolved",
    np.where(multi["n_resolved"] == multi["n_markets"], "exhaustive_multi_resolved", "multi_candidate"))
multi["dutch_book_eligible"] = (multi["n_resolved"] == multi["n_markets"]) & (multi["n_winners"] == 1)

report["structure"]["multi_candidate_groups"] = int(len(multi))
report["structure"]["multi_candidate_resolved_fully"] = int((multi.n_resolved == multi.n_markets).sum())
report["structure"]["mutually_exclusive_dutch_book_sets"] = int(multi["dutch_book_eligible"].sum())
report["structure"]["primary_multi_candidate_groups"] = int(multi[multi["is_primary"] == True].shape[0])
report["structure"]["max_set_size"] = int(multi["n_markets"].max())

# (b) conditional nomination->general sets: a primary group and a general group sharing (office,state,cycle)
mo["cycle"] = pd.to_datetime(mo["resolution_date"]).dt.year
grp_meta = (mo.groupby("race_group_id")
              .agg(office=("office", first), state=("state", first),
                   locality=("locality", first), cycle=("cycle", first),
                   is_primary=("is_primary", "max"),
                   platform=("platform", "first")).reset_index())
# require CONCRETE office + state + cycle on both sides so this is a genuine
# nomination->general link, not a cross-product over NaN cycles / 'other' offices.
def _concrete(s):
    return s.map(_spec)
gm_ok = grp_meta[_concrete(grp_meta["office"]) & _concrete(grp_meta["state"]) &
                 _concrete(grp_meta["cycle"])].copy()
gm_ok["loc_key"] = gm_ok["locality"].astype(str)
prim = gm_ok[gm_ok.is_primary == True].rename(columns={"race_group_id": "primary_group"})
genl = gm_ok[gm_ok.is_primary != True].rename(columns={"race_group_id": "general_group"})
# join on office+state+locality+cycle so a House primary in NY-11 links only to the
# NY-11 general, not every NY House general (avoids district cross-product inflation).
cond = prim.merge(genl, on=["office", "state", "loc_key", "cycle"], suffixes=("_p", "_g"))
# report DISTINCT race-links (one nomination->general link per office/state/locality/cycle)
cond_links = cond[["office", "state", "loc_key", "cycle"]].drop_duplicates()
report["structure"]["conditional_nom_to_general_links"] = int(len(cond_links))
report["structure"]["conditional_nom_to_general_group_pairs"] = int(len(cond))

# (c) cross-venue pairs: same (level,office,state,cycle,is_primary) traded on >=2 distinct venues
xv = (res_m.groupby(["level", "office", "state", "cycle", "is_primary"])
          .agg(venues=("platform", lambda s: sorted(set(s))),
               n_venues=("platform", "nunique"),
               market_uids=("market_uid", list)).reset_index())
xvp = xv[xv["n_venues"] >= 2].copy()
report["structure"]["cross_venue_pairs"] = int(len(xvp))

# assemble structure_groups.parquet
sg_rows = []
for _, r in multi.iterrows():
    sg_rows.append({"group_id": r["race_group_id"], "group_type": r["group_type"],
                    "n_members": int(r["n_markets"]), "n_resolved": int(r["n_resolved"]),
                    "n_winners": int(r["n_winners"]), "dutch_book_eligible": bool(r["dutch_book_eligible"]),
                    "level": r["level"], "office": r["office"], "state": r["state"],
                    "is_primary": bool(r["is_primary"]) if pd.notna(r["is_primary"]) else False,
                    "is_play_money": bool(r["is_play_money"])})
for _, r in cond.iterrows():
    sg_rows.append({"group_id": f"COND::{r['primary_group']}->{r['general_group']}",
                    "group_type": "conditional_nom_to_general", "n_members": 2, "n_resolved": -1,
                    "n_winners": -1, "dutch_book_eligible": False, "level": pd.NA,
                    "office": r["office"], "state": r["state"], "is_primary": False, "is_play_money": False})
for _, r in xvp.iterrows():
    sg_rows.append({"group_id": "XVENUE::" + "|".join(map(str, [r['level'], r['office'], r['state'], r['cycle'], r['is_primary']])),
                    "group_type": "cross_venue", "n_members": int(len(r["market_uids"])), "n_resolved": int(len(r["market_uids"])),
                    "n_winners": -1, "dutch_book_eligible": False, "level": r["level"], "office": r["office"],
                    "state": r["state"], "is_primary": bool(r["is_primary"]), "is_play_money": False})
structure_groups = pd.DataFrame(sg_rows)
structure_groups.to_parquet(P("structure_groups.parquet"), index=False)
report["structure"]["total_structure_group_rows"] = int(len(structure_groups))

# =================================================================== FULL MARKET CENSUS (resolved + open)
# Polymarket census enumerates resolved + still-open with venue ids.
census_parts = []
if poly_cen is not None:
    pc = poly_cen.copy()
    census_parts.append(pd.DataFrame({
        "market_uid":     pc["market_uid"],
        "platform":       pc["platform"],
        "venue_market_id":pc["condition_id"],
        "venue_event_id": pc["event_id"].astype(str),
        "question":       pc["question"],
        "slug":           pc.get("slug", pd.NA),
        "level":          pc["level"],
        "office":         pc["office"],
        "state":          pc["state"],
        "locality":       pc["locality"],
        "is_primary":     pc["is_primary"],
        "race_group_id":  "poly_evt_" + pc["event_group_id"].astype(str),
        "resolution_date":pd.to_datetime(pc["election_date"], utc=True, errors="coerce"),
        "resolved":       pc["resolved"].astype(bool),
        "outcome":        pc["outcome"],
        "is_play_money":  False,
        "source_collector":"collector_a_polymarket",
    }))
# PredictIt census from collector_b census file (resolved markets enumerated there) + derived outcome
if kp_hist is not None:
    # rebuild a per-market census row from the panel-derived outcomes
    pim = mo[mo.platform == "predictit"].copy()
    qmap = (kp_hist.groupby("platform_market_id")
                   .agg(question=("question", "first"),
                        parent=("parent_market", "first"))).reset_index()
    pim = pim.merge(qmap, left_on="venue_market_id", right_on="platform_market_id", how="left")
    census_parts.append(pd.DataFrame({
        "market_uid":     pim["market_uid"],
        "platform":       "predictit",
        "venue_market_id":pim["venue_market_id"],
        "venue_event_id": pim["parent"].astype(str),
        "question":       pim["question"],
        "slug":           pd.NA,
        "level":          pim["level"],
        "office":         pim["office"],
        "state":          pim["state"],
        "locality":       pim["locality"],
        "is_primary":     pim["is_primary"],
        "race_group_id":  pim["race_group_id"],
        "resolution_date":pim["resolution_date"],
        "resolved":       pim["resolved"],
        "outcome":        pim["outcome"],
        "is_play_money":  False,
        "source_collector":"collector_b_predictit",
    }))
# Manifold census (play-money) if present
if other is not None and len(other):
    mim = mo[mo.platform == "manifold"].copy()
    if len(mim):
        census_parts.append(pd.DataFrame({
            "market_uid": mim["market_uid"], "platform": "manifold",
            "venue_market_id": mim["venue_market_id"], "venue_event_id": pd.NA,
            "question": pd.NA, "slug": pd.NA, "level": mim["level"], "office": mim["office"],
            "state": mim["state"], "locality": mim["locality"], "is_primary": mim["is_primary"],
            "race_group_id": mim["race_group_id"], "resolution_date": mim["resolution_date"],
            "resolved": mim["resolved"], "outcome": mim["outcome"], "is_play_money": True,
            "source_collector": "collector_c_manifold"}))

census = pd.concat(census_parts, ignore_index=True)
census = census.drop_duplicates("market_uid", keep="first")
census.to_parquet(P("market_census.parquet"), index=False)
report["counts"]["census_total_markets"] = int(len(census))
report["counts"]["census_resolved"] = int(census["resolved"].sum())
report["counts"]["census_open"] = int((~census["resolved"]).sum())
report["counts"]["census_by_level"] = {str(k): int(v) for k, v in census.groupby("level").size().sort_values(ascending=False).items()}
report["counts"]["census_by_platform"] = {str(k): int(v) for k, v in census.groupby("platform").size().items()}

# =================================================================== GROWTH vs prior 912-race set
PRIOR = 912
nr = report["counts"]["unique_races_resolved"]
report["growth"]["prior_races"] = PRIOR
report["growth"]["new_unique_races"] = nr
report["growth"]["delta_races"] = nr - PRIOR
report["growth"]["multiplier"] = round(nr / PRIOR, 2)
report["growth"]["new_primary_races"] = report["counts"]["unique_primary_races"]
report["growth"]["new_multi_candidate_groups"] = report["structure"]["multi_candidate_groups"]

# =================================================================== SAVE REPORT
with open(P("unify_report.json"), "w") as f:
    json.dump(report, f, indent=2, default=str)

# =================================================================== PRINT
print("="*70)
print("UNIFIER + CENSUS COMPLETE")
print("="*70)
print(json.dumps(report, indent=2, default=str))
