"""
detect_sumtoone_expanded.py

Re-run of the SUM-TO-ONE (Dutch-book) detector on the EXPANDED resolved set,
using the REAL per-venue fee model in fees.py (not the old flat 0.01/leg) and a
realistic execution-lag treatment.

Ports the logic of arb2/detect_sumtoone.json:
  - For each mutually-exclusive single-winner group (Σ P(member YES) should = 1),
    on each simultaneous snapshot compute the implied book sum S.
      * BUY-ALL Dutch book  : if S < 1, buy every YES leg for S, collect $1 -> gross = 1 - S
      * SELL-ALL Dutch book : if S > 1, sell every YES leg for S, pay $1     -> gross = S - 1
  - Net = gross - Σ per-leg fees (from fees.py, on EVERY leg).
  - "Survives gates" = fee-surviving AND persists to the next available snapshot
    (lag proxy; see LAG NOTE) AND not a thin-open / unbid-leg artifact.

FOCUS: primaries + down-ballot multi-candidate groups (the new fertile ground).

LAG NOTE (honest, load-bearing):
  The expanded panel is DAILY granularity. 96.2% of as_of stamps in the eligible
  set are 00:00:00 midnight daily snapshots; ~1.00 quote per market per day; and
  there are ZERO consecutive same-market quotes within 120 seconds anywhere in the
  eligible set. A literal 1-2 minute execution lag therefore CANNOT be simulated:
  after a 1-2min delay there is no second intraday quote to fill against. We flag
  this DAILY-GRANULARITY LIMIT and substitute the strongest available proxy:
  the dislocation must PERSIST to the next available daily snapshot of the same
  group (next-tick persistence). A one-snapshot blip that is gone the next day is
  treated as non-fillable noise, exactly as a 1-2min adverse move would erase it.
"""
from __future__ import annotations
import json
import math
import pandas as pd
import numpy as np
import fees

PANEL = "resolved_markets_expanded.parquet"
GROUPS = "structure_groups.parquet"

# Standard backtest trade size (per leg). Fees are largely size-proportional on
# the order-book venues, so per-$1-collected economics are size-robust; we use a
# round 100 contracts/shares to mirror the original detector's per-leg framing.
SIZE = 100.0
BURN_IN_DAYS = 7   # price discovery on thin new markets is not tradeable

def per_leg_fee(platform: str, price: float, size: float) -> float:
    """Per-leg ENTRY fee via fees.py, normalized to per-contract then x size.
    PredictIt entry fee is 0 (its cost is realized as profit/withdrawal); for a
    Dutch book we approximate PredictIt's realized cost conservatively with the
    round-trip profit+withdrawal fee on a $1-settling winning book leg."""
    p = min(max(price, 0.0), 1.0)
    if platform == "predictit":
        # Realized PredictIt cost on a leg that settles to $1: 10% of profit
        # (1-p) per share + 5% withdrawal on the $1 proceeds per share.
        rt = fees.round_trip_cost("predictit", entry_price=p, size=size)
        return rt.total
    if platform == "polymarket":
        return fees.per_trade_cost("polymarket", p, size, category="politics")
    if platform == "kalshi":
        return fees.per_trade_cost("kalshi", p, size)
    return fees.per_trade_cost(platform, p, size)


def main():
    df = pd.read_parquet(PANEL)
    sg = pd.read_parquet(GROUPS)
    df["as_of"] = pd.to_datetime(df["as_of"])

    elig = sg[sg["dutch_book_eligible"] == True].copy()
    elig_ids = set(elig["group_id"])
    meta = elig.set_index("group_id")[
        ["n_members", "level", "office", "state", "is_primary"]
    ].to_dict("index")

    panel = df[df["race_group_id"].isin(elig_ids)].copy()

    # ---- granularity audit (lag limit evidence) ----
    tod_midnight = (panel["as_of"].dt.time.astype(str) == "00:00:00").mean()
    pan_sorted = panel.sort_values(["market_uid", "as_of"])
    dts = pan_sorted.groupby("market_uid")["as_of"].diff().dt.total_seconds()
    intraday_pairs_le120s = int(((dts > 0) & (dts <= 120)).sum())

    # cycle from election_date year
    panel["cycle"] = pd.to_datetime(panel["election_date"]).dt.year.astype("Int64")

    raw_buy = raw_sell = 0
    net_buy = net_sell = 0
    gross_edges = []
    net_edges = []
    persistent_net = []          # survives next-tick persistence (lag proxy)
    artifact_dropped = 0
    by_lvl_cycle = {}            # (level,cycle) -> dict of counters
    per_group = {}               # group_id -> stats
    primary_detail = {}

    for gid, g in panel.groupby("race_group_id"):
        m = meta[gid]
        size_n = int(m["n_members"])
        # market open day for burn-in
        open_day = g["as_of"].min()
        # snapshots: group rows by as_of timestamp
        snaps = []
        for ts, gg in g.groupby("as_of"):
            # one price per member at this snapshot
            members = gg.drop_duplicates("market_uid")
            S = float(members["price"].sum())
            nlegs = len(members)
            platforms = members["platform"].tolist()
            prices = members["price"].tolist()
            # FULL coverage = all members simultaneously quoted
            full = (nlegs == size_n)
            snaps.append(dict(ts=ts, S=S, nlegs=nlegs, full=full,
                              platforms=platforms, prices=prices))
        snaps.sort(key=lambda x: x["ts"])

        gbuy = gsell = gnet_best = 0
        gbest_net = 0.0
        gbest_gross = 0.0
        for i, sn in enumerate(snaps):
            if not sn["full"]:
                continue  # full-coverage Dutch book only (matches original)
            # burn-in
            if (sn["ts"] - open_day).days < BURN_IN_DAYS:
                continue
            S = sn["S"]
            # fees on EVERY leg
            fee_sum = sum(per_leg_fee(p, px, SIZE)
                          for p, px in zip(sn["platforms"], sn["prices"]))
            fee_per_dollar = fee_sum / SIZE  # cost per $1 of book collected
            if S < 1.0:
                gross = 1.0 - S
                net = gross - fee_per_dollar
                side = "buy"
            elif S > 1.0:
                gross = S - 1.0
                net = gross - fee_per_dollar
                side = "sell"
            else:
                continue
            gross_edges.append(gross)
            if side == "buy":
                raw_buy += 1
            else:
                raw_sell += 1
            if net > 0:
                net_edges.append(net)
                if side == "buy":
                    net_buy += 1
                else:
                    net_sell += 1
                gbest_net = max(gbest_net, net)
                gbest_gross = max(gbest_gross, gross)
                # ---- artifact check: any leg unbid/at extreme (mass unpriced) ----
                pmin = min(sn["prices"])
                pmax = max(sn["prices"])
                is_artifact = (pmin <= 0.01) or (pmax >= 0.99) or (S < 0.5)
                # ---- lag proxy: persists to NEXT full snapshot with net>0 same side ----
                persists = False
                for j in range(i + 1, len(snaps)):
                    nx = snaps[j]
                    if not nx["full"]:
                        continue
                    nS = nx["S"]
                    nfee = sum(per_leg_fee(p, px, SIZE)
                               for p, px in zip(nx["platforms"], nx["prices"])) / SIZE
                    if side == "buy" and nS < 1.0 and (1.0 - nS - nfee) > 0:
                        persists = True
                    elif side == "sell" and nS > 1.0 and (nS - 1.0 - nfee) > 0:
                        persists = True
                    break  # only the immediately next full snapshot
                if is_artifact:
                    artifact_dropped += 1
                elif persists:
                    persistent_net.append(dict(group_id=gid, side=side, net=net,
                                               gross=gross, S=S, size=size_n,
                                               level=m["level"],
                                               is_primary=bool(m["is_primary"]),
                                               cycle=None))
                # tally by level/cycle
                cyc = g["cycle"].dropna()
                cyc = int(cyc.iloc[0]) if len(cyc) else None
                key = (m["level"], cyc)
                d = by_lvl_cycle.setdefault(key, dict(net_opps=0, groups=set(),
                                                       net_max=0.0, primary=0))
                d["net_opps"] += 1
                d["groups"].add(gid)
                d["net_max"] = max(d["net_max"], net)
                if m["is_primary"]:
                    d["primary"] += 1

        if gbest_net > 0:
            per_group[gid] = dict(best_net=gbest_net, best_gross=gbest_gross,
                                  size=size_n, level=m["level"],
                                  is_primary=bool(m["is_primary"]),
                                  office=m["office"], state=m["state"])

    # ---- assemble primary-specific view ----
    prim_groups = {gid: s for gid, s in per_group.items() if s["is_primary"]}
    prim_persistent = [p for p in persistent_net if p["is_primary"]]

    def stat(arr):
        if not arr:
            return dict(n=0, mean=None, median=None, p90=None, max=None)
        a = np.array(arr)
        return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                    p90=float(np.percentile(a, 90)), max=float(a.max()))

    by_lc_out = {}
    for (lvl, cyc), d in sorted(by_lvl_cycle.items(),
                                key=lambda kv: (kv[0][0] or "", kv[0][1] or 0)):
        by_lc_out[f"{lvl}|{cyc}"] = dict(net_opps=d["net_opps"],
                                         groups=len(d["groups"]),
                                         net_max=round(d["net_max"], 4),
                                         primary_opps=d["primary"])

    top_groups = sorted(per_group.items(), key=lambda kv: -kv[1]["best_net"])[:20]
    top_out = [dict(group_id=gid[:70], best_net=round(s["best_net"], 4),
                    best_gross=round(s["best_gross"], 4), size=s["size"],
                    level=s["level"], is_primary=s["is_primary"])
               for gid, s in top_groups]

    top_prim = sorted(prim_groups.items(), key=lambda kv: -kv[1]["best_net"])[:15]
    top_prim_out = [dict(group_id=gid[:70], best_net=round(s["best_net"], 4),
                         best_gross=round(s["best_gross"], 4), size=s["size"],
                         level=s["level"]) for gid, s in top_prim]

    report = {
        "config": {
            "fee_model": "fees.py (real per-venue: Kalshi 7% parabola, "
                         "Polymarket 4% politics+gas, PredictIt 10% profit+5% "
                         "withdrawal round-trip)",
            "size_per_leg": SIZE,
            "burn_in_days": BURN_IN_DAYS,
            "coverage": "FULL only (all members simultaneously quoted)",
        },
        "lag_treatment": {
            "DAILY_GRANULARITY_LIMIT": True,
            "eligible_rows_midnight_stamped_frac": round(float(tod_midnight), 4),
            "intraday_pairs_within_120s": intraday_pairs_le120s,
            "note": "No usable intraday data: 0 consecutive same-market quotes "
                    "within 120s in the eligible set. Literal 1-2min lag cannot "
                    "be simulated. Proxy = dislocation must persist to the NEXT "
                    "daily full snapshot (next-tick persistence).",
        },
        "universe": {
            "dutch_book_eligible_groups": int(len(elig_ids)),
            "of_which_primary_groups": int(elig["is_primary"].sum()),
            "eligible_panel_rows": int(len(panel)),
        },
        "raw_opps_full_coverage": {
            "buy": raw_buy, "sell": raw_sell, "total": raw_buy + raw_sell,
            "gross_edge_stats": stat(gross_edges),
        },
        "net_after_fees": {
            "buy": net_buy, "sell": net_sell, "total": net_buy + net_sell,
            "groups_with_net_opps": len(per_group),
            "net_edge_stats": stat(net_edges),
        },
        "survives_gates": {
            "definition": "fee-surviving AND persists to next full snapshot "
                          "AND not artifact (no unbid<=0.01 / >=0.99 leg, S>=0.5)",
            "artifact_dropped": artifact_dropped,
            "persistent_fillable_net_opps": len(persistent_net),
            "any_survive": len(persistent_net) > 0,
        },
        "PRIMARIES_FOCUS": {
            "primary_groups_with_any_net_opp": len(prim_groups),
            "primary_persistent_fillable_net_opps": len(prim_persistent),
            "primary_any_survive": len(prim_persistent) > 0,
            "top_primary_groups_by_best_net": top_prim_out,
        },
        "by_level_cycle": by_lc_out,
        "top_net_groups_overall": top_out,
    }
    with open("detect_sumtoone_expanded.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
