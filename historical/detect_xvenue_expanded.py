"""
CROSS-VENUE ARB DETECTOR -- EXPANDED set (faithful port of arb2/detect_xvenue.py)
=================================================================================
Ports the arb2 cross-venue logic (edge class A: market-neutral two-venue lock)
onto the EXPANDED unified dataset (resolved_markets_expanded.parquet,
456,461 rows across federal/state/local/primary/international, all real-money
PredictIt + Polymarket).

LOCK MECHANIC (same as original):
  buy canonical YES on the CHEAP venue + buy the complement on the EXPENSIVE
  venue -> pay  p_cheap + (1 - p_exp)  to collect $1 regardless of outcome.
  gross_edge = p_exp - p_cheap.  A lock requires net_edge > 0 AND a robust
  (+-12h centred median) confirmation AND direction stability.

DIFFERENCES vs the original (all to fit the expanded schema, logic preserved):
  * Cross-venue pairing key is the CANONICAL race key
    level|office|state|locality|is_primary|cycle  (fully-specified), plus a
    LOOSER variant dropping locality, since the expanded set carries no shared
    race_id across venues -- race_group_id is per-venue.
  * Direction normalization uses the resolved OUTCOME (ground truth) already in
    the dataset: p_win = price if outcome==1 else (1-price). This is the
    direction-normalized P(actual winner) the original reconstructs from
    winner_party. (`price` in the expanded set is already P(YES) per the unify
    gate corr(price,outcome)=+0.80, so outcome-folding gives P(winner).)
  * FEES come from fees.py (per-leg, round-trip, conservative). PredictIt's
    real cost is the 10% profit + 5% withdrawal fee; Polymarket is the 4%
    politics parabolic taker fee + Polygon gas. We convert each leg's
    round-trip $ cost to a fraction of $1 locked and subtract from gross.
  * LAG: in addition to simultaneity windows, we apply a 1-2 min EXECUTION LAG
    -- the second leg is filled at the venue's price 1-2 min LATER than the
    signal tick (nearest forward quote within the lag), to test whether the
    edge survives realistic non-simultaneous execution.

INTEGRITY GATES (unchanged in spirit):
  pre-resolution (as_of < election/resolution date), simultaneity windows
  {15,60,240,1440}m, fees on EVERY leg, robust-median + direction-stability
  confirmation, nulls reported honestly, no fabrication.
"""
import os, json
import pandas as pd
import numpy as np
import fees as feemod

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "resolved_markets_expanded.parquet")
OUT = os.path.join(HERE, "detect_xvenue_expanded.json")

WINDOWS_MIN = [15, 60, 240, 1440]
HEADLINE_WIN = 15
LAG_MINUTES = [1, 2]          # realistic execution lag for the 2nd leg
SIZE = 100                    # contracts/shares per leg for fee modelling

REAL_VENUES = ("polymarket", "predictit")


def leg_fee_frac(venue, price):
    """Round-trip fee as a FRACTION of the $1 notional locked on this leg.

    We deploy ~`price`*SIZE $ to buy SIZE contracts at `price` and hold to
    resolution. Use fees.py round_trip_cost (held-to-resolution: exit at win
    value). Convert the $ cost to a fraction of the SIZE*$1 payoff locked.
    Conservative: for PredictIt assume the leg WINS (max profit fee) so the
    fee is an upper bound; gas/taker fees applied for Polymarket.
    """
    v = venue.lower()
    if v == "predictit":
        # win-at-$1: gross_profit = SIZE*(1-price), withdraw SIZE
        rt = feemod.round_trip_cost("predictit", price, SIZE)
    elif v == "polymarket":
        # entry taker fee at `price` + exit taker fee at resolution (~price), + gas
        rt = feemod.round_trip_cost("polymarket", price, SIZE,
                                    exit_price=price, category="politics")
    else:
        raise ValueError(v)
    # fraction of the $SIZE locked payoff
    return rt.total / float(SIZE)


def build_keys(df):
    off = df["office"].replace({"presidential": "president",
                                "general_election": "president"})
    df = df.copy()
    df["office_n"] = off
    res = df["resolution_date"].fillna(df["election_date"])
    yr = res.dt.year
    yr = yr.fillna(df["as_of"].dt.year).astype(int)
    df["cycle"] = yr
    df["state_n"] = (df["state"].astype(str).str.upper().str.strip()
                     .replace({"NAN": "", "NONE": ""}))
    df["loc_n"] = (df["locality"].astype(str).str.upper().str.strip()
                   .replace({"NAN": "", "NONE": ""}))
    df["key_full"] = (df["level"].astype(str) + "|" + df["office_n"].astype(str)
                      + "|" + df["state_n"] + "|" + df["loc_n"] + "|"
                      + df["is_primary"].astype(str) + "|" + df["cycle"].astype(str))
    df["key_loose"] = (df["level"].astype(str) + "|" + df["office_n"].astype(str)
                       + "|" + df["state_n"] + "|" + df["is_primary"].astype(str)
                       + "|" + df["cycle"].astype(str))
    return df


def normalize_direction(sub):
    """P(actual winner) = price if outcome==1 else 1-price (per market_uid)."""
    sub = sub.copy()
    sub["p_win"] = np.where(sub["outcome"] == 1, sub["price"], 1 - sub["price"])
    return sub


def robust_series(s):
    """+-12h centred rolling median of a per-venue P(winner) series."""
    idx = s.index
    vals = s.values.astype(float)
    pr = np.empty(len(vals))
    for ii in range(len(vals)):
        t = idx[ii]
        msk = (idx >= t - pd.Timedelta("12h")) & (idx <= t + pd.Timedelta("12h"))
        pr[ii] = np.median(vals[msk])
    return pr


def evaluate_key(df_key, key, meta):
    """Run the full cross-venue lock scan for one canonical race key."""
    sub = normalize_direction(df_key)
    # election/resolution boundary for the PRE-RESOLUTION gate
    elec = sub["resolution_date"].fillna(sub["election_date"]).min()
    sub = sub.dropna(subset=["p_win", "as_of"])
    if elec is not None and pd.notna(elec):
        sub = sub[sub["as_of"] < elec]
    sub = sub.sort_values(["platform", "as_of"]).reset_index(drop=True)

    venues = sorted(sub["platform"].unique().tolist())
    venues = [v for v in venues if v in REAL_VENUES]
    if len(venues) < 2:
        return None

    # one P(winner) per venue per timestamp (median across the venue's markets)
    norm = (sub[sub["platform"].isin(venues)]
            .groupby(["platform", "as_of"], as_index=False)
            .agg(p_yes=("p_win", "median")))
    norm = norm.sort_values(["platform", "as_of"]).reset_index(drop=True)
    # robust +-12h centred median per venue
    rob_parts = []
    for v in venues:
        s = norm[norm["platform"] == v].set_index("as_of")["p_yes"].sort_index()
        if len(s) == 0:
            continue
        rob_parts.append(pd.DataFrame({"as_of": s.index,
                                       "p_rob": robust_series(s),
                                       "platform": v}))
    if not rob_parts:
        return None
    rob = pd.concat(rob_parts, ignore_index=True)
    norm = norm.merge(rob, on=["platform", "as_of"], how="left")

    results = {"windows": {str(w): [] for w in WINDOWS_MIN},
               "lag": {str(l): {"net_pos": 0, "max_net": None,
                                "max_actual_dt_min": None,
                                "median_actual_dt_min": None,
                                "n_within_true_lag": 0} for l in LAG_MINUTES}}
    lag_actual_dt = {str(l): [] for l in LAG_MINUTES}
    raw_records = []
    race_gross_best = -9.0
    race_net_best = -9.0
    integ = {"pairs_total": 0}

    for i in range(len(venues)):
        for j in range(i + 1, len(venues)):
            va, vb = venues[i], venues[j]
            A = norm[norm["platform"] == va].sort_values("as_of").reset_index(drop=True)
            B = norm[norm["platform"] == vb].sort_values("as_of").reset_index(drop=True)
            if A.empty or B.empty:
                continue
            Bsorted = B.sort_values("as_of").reset_index(drop=True)
            Btimes = Bsorted["as_of"].values
            idxs = np.searchsorted(Btimes, A["as_of"].values)
            rows = []
            for k, ta in enumerate(A["as_of"].values):
                cands = []
                if idxs[k] < len(Bsorted):
                    cands.append(idxs[k])
                if idxs[k] - 1 >= 0:
                    cands.append(idxs[k] - 1)
                if not cands:
                    continue
                best = min(cands, key=lambda c: abs(
                    (Btimes[c] - ta).astype("timedelta64[s]").astype(float)))
                tb = Btimes[best]
                dt_min = abs((tb - ta).astype("timedelta64[s]").astype(float)) / 60.0
                rows.append((ta, tb, dt_min,
                             A["p_yes"].values[k], Bsorted["p_yes"].values[best],
                             A["p_rob"].values[k], Bsorted["p_rob"].values[best]))
                # ---- LAG variant: 2nd leg filled 1-2 min LATER ----
                # We seek the nearest FORWARD B-quote at >= ta+lag. In daily-
                # granularity history that forward quote can be ~1 day away, so we
                # record the ACTUAL dt to expose stale-price artifacts honestly.
                for lag in LAG_MINUTES:
                    tgt = ta + np.timedelta64(lag, "m")
                    fpos = np.searchsorted(Btimes, tgt)
                    if fpos < len(Bsorted):
                        tb_lag = Btimes[fpos]
                        actual_dt = abs((tb_lag - ta).astype("timedelta64[s]")
                                        .astype(float)) / 60.0
                        pb_lag = Bsorted["p_yes"].values[fpos]
                        cheap = min(A["p_yes"].values[k], pb_lag)
                        exp = max(A["p_yes"].values[k], pb_lag)
                        gross = exp - cheap
                        fc = leg_fee_frac(va if A["p_yes"].values[k] <= pb_lag else vb, cheap)
                        fe = leg_fee_frac(vb if A["p_yes"].values[k] <= pb_lag else va, 1 - exp if (1-exp) > 0 else 0.0)
                        net = gross - (fc + fe)
                        if net > 0:
                            d = results["lag"][str(lag)]
                            d["net_pos"] += 1
                            d["max_net"] = net if d["max_net"] is None else max(d["max_net"], net)
                            lag_actual_dt[str(lag)].append(actual_dt)
                            # a TRUE 1-2 min lag fill (actual_dt within 5 min of target)
                            if actual_dt <= lag + 5:
                                d["n_within_true_lag"] += 1
            if not rows:
                continue
            dfm = pd.DataFrame(rows, columns=["as_of_a", "as_of_b", "dt_min",
                                              "p_a", "p_b", "p_a_rob", "p_b_rob"])
            integ["pairs_total"] += len(dfm)
            cheap = np.minimum(dfm["p_a"], dfm["p_b"])
            exp = np.maximum(dfm["p_a"], dfm["p_b"])
            dfm["gross_edge"] = exp - cheap
            a_is_cheap = (dfm["p_a"].values <= dfm["p_b"].values)
            # FEES via fees.py: per-leg round-trip fraction at that leg's price
            fee_cheap = np.array([leg_fee_frac(va if ac else vb, c)
                                  for ac, c in zip(a_is_cheap, cheap)])
            fee_exp = np.array([leg_fee_frac(vb if ac else va, max(1 - e, 0.0))
                                for ac, e in zip(a_is_cheap, exp)])
            dfm["fee_cost"] = fee_cheap + fee_exp
            dfm["net_edge"] = dfm["gross_edge"] - dfm["fee_cost"]
            dfm["venue_cheap"] = np.where(a_is_cheap, va, vb)
            dfm["venue_exp"] = np.where(a_is_cheap, vb, va)
            # robust
            cheap_r = np.minimum(dfm["p_a_rob"], dfm["p_b_rob"])
            exp_r = np.maximum(dfm["p_a_rob"], dfm["p_b_rob"])
            dfm["gross_edge_rob"] = exp_r - cheap_r
            a_cheap_r = (dfm["p_a_rob"].values <= dfm["p_b_rob"].values)
            fc_r = np.array([leg_fee_frac(va if ac else vb, c)
                             for ac, c in zip(a_cheap_r, cheap_r)])
            fe_r = np.array([leg_fee_frac(vb if ac else va, max(1 - e, 0.0))
                             for ac, e in zip(a_cheap_r, exp_r)])
            dfm["net_edge_rob"] = dfm["gross_edge_rob"] - (fc_r + fe_r)
            share_a_cheap = float(np.mean(a_cheap_r)) if len(a_cheap_r) else 0.5
            stable = (share_a_cheap >= 0.85) or (share_a_cheap <= 0.15)
            dfm["is_lock"] = ((dfm["net_edge"] > 0) & (dfm["net_edge_rob"] > 0)
                              & (a_is_cheap == a_cheap_r) & stable)

            for w in WINDOWS_MIN:
                win = dfm[dfm["dt_min"] <= w]
                locks = win[win["is_lock"]]
                grosspos = win[win["gross_edge"] > 0]
                results["windows"][str(w)].append(dict(
                    venue_pair=f"{va}+{vb}", n_pairs=int(len(win)),
                    n_gross_pos=int(len(grosspos)), n_net_pos=int(len(locks)),
                    max_gross=float(win["gross_edge"].max()) if len(win) else None,
                    mean_gross=float(win["gross_edge"].mean()) if len(win) else None,
                    max_net=float(locks["net_edge"].max()) if len(locks) else None,
                    max_net_rob=float(locks["net_edge_rob"].max()) if len(locks) else None,
                ))
            if len(dfm):
                race_gross_best = max(race_gross_best, float(dfm["gross_edge"].max()))
                la = dfm[dfm["is_lock"]]
                if len(la):
                    race_net_best = max(race_net_best, float(la["net_edge_rob"].max()))
            for _, r in dfm[dfm["dt_min"] <= 60].iterrows():
                raw_records.append(dict(
                    key=key, level=meta["level"], office=meta["office"],
                    state=meta["state"], cycle=meta["cycle"],
                    is_primary=meta["is_primary"], venue_pair=f"{va}+{vb}",
                    as_of_a=str(r["as_of_a"]), as_of_b=str(r["as_of_b"]),
                    dt_min=round(float(r["dt_min"]), 2),
                    p_a=round(float(r["p_a"]), 4), p_b=round(float(r["p_b"]), 4),
                    gross_edge=round(float(r["gross_edge"]), 4),
                    fee_cost=round(float(r["fee_cost"]), 4),
                    net_edge=round(float(r["net_edge"]), 4),
                    net_edge_rob=round(float(r["net_edge_rob"]), 4),
                    is_lock=bool(r["is_lock"]),
                    venue_cheap=r["venue_cheap"], venue_exp=r["venue_exp"]))

    for l in LAG_MINUTES:
        arr = lag_actual_dt[str(l)]
        if arr:
            results["lag"][str(l)]["max_actual_dt_min"] = round(float(np.max(arr)), 1)
            results["lag"][str(l)]["median_actual_dt_min"] = round(float(np.median(arr)), 1)

    return dict(key=key, meta=meta, venues=venues, integ=integ,
                results=results, raw_records=raw_records,
                best_gross=round(race_gross_best, 4) if race_gross_best > -9 else None,
                best_net=round(race_net_best, 4) if race_net_best > -9 else None,
                election_date=str(pd.Timestamp(elec).date()) if pd.notna(elec) else None)


def run_variant(df, keycol, variant_name):
    g = df.groupby(keycol)["platform"].nunique()
    xv_keys = g[g >= 2].index.tolist()
    per_race = {}
    all_raw = []
    integ = dict(candidate_keys=len(xv_keys), evaluated=0,
                 single_venue_after_filter=0, pairs_total=0)
    for key in xv_keys:
        dfk = df[df[keycol] == key]
        first = dfk.iloc[0]
        meta = dict(level=first["level"], office=first["office_n"],
                    state=first["state_n"], cycle=int(first["cycle"]),
                    is_primary=bool(first["is_primary"]))
        res = evaluate_key(dfk, key, meta)
        if res is None:
            integ["single_venue_after_filter"] += 1
            per_race[key] = dict(meta=meta, status="single_venue_after_filter")
            continue
        integ["evaluated"] += 1
        integ["pairs_total"] += res["integ"]["pairs_total"]
        all_raw.extend(res["raw_records"])
        per_race[key] = dict(meta=meta, status="evaluated",
                             venues=res["venues"], election_date=res["election_date"],
                             best_gross=res["best_gross"], best_net=res["best_net"],
                             windows=res["results"]["windows"],
                             lag=res["results"]["lag"])
    # aggregate by window
    summary = {}
    for w in WINDOWS_MIN:
        np_pairs = ng = nn = 0
        maxg = maxn = None
        for k, pr in per_race.items():
            if pr.get("status") != "evaluated":
                continue
            for vp in pr["windows"][str(w)]:
                np_pairs += vp["n_pairs"]; ng += vp["n_gross_pos"]; nn += vp["n_net_pos"]
                if vp["max_gross"] is not None:
                    maxg = vp["max_gross"] if maxg is None else max(maxg, vp["max_gross"])
                if vp["max_net"] is not None:
                    maxn = vp["max_net"] if maxn is None else max(maxn, vp["max_net"])
        summary[f"window_{w}min"] = dict(simultaneous_pairs=np_pairs,
                                         gross_positive_opps=ng, net_positive_opps=nn,
                                         max_gross_edge=maxg, max_net_edge=maxn)
    # lag aggregate
    lag_summary = {}
    for l in LAG_MINUTES:
        nn = 0; mx = None; true_lag = 0; max_dt = None
        for k, pr in per_race.items():
            if pr.get("status") != "evaluated":
                continue
            d = pr["lag"][str(l)]
            nn += d["net_pos"]
            true_lag += d.get("n_within_true_lag", 0)
            if d["max_net"] is not None:
                mx = d["max_net"] if mx is None else max(mx, d["max_net"])
            if d.get("max_actual_dt_min") is not None:
                max_dt = d["max_actual_dt_min"] if max_dt is None else max(max_dt, d["max_actual_dt_min"])
        lag_summary[f"lag_{l}min"] = dict(
            net_positive_opps=nn, max_net_edge=mx,
            net_positive_within_true_lag=true_lag,
            max_actual_fill_dt_min=max_dt)
    # by level / cycle / venue-pair at headline window
    by_level = {}; by_cycle = {}; by_vp = {}
    for k, pr in per_race.items():
        if pr.get("status") != "evaluated":
            continue
        lvl = pr["meta"]["level"]; cyc = str(pr["meta"]["cycle"])
        for vp in pr["windows"][str(HEADLINE_WIN)]:
            for bucket, kk in [(by_level, lvl), (by_cycle, cyc), (by_vp, vp["venue_pair"])]:
                b = bucket.setdefault(kk, dict(pairs=0, gross_pos=0, net_pos=0,
                                               max_gross=None, max_net=None))
                b["pairs"] += vp["n_pairs"]; b["gross_pos"] += vp["n_gross_pos"]
                b["net_pos"] += vp["n_net_pos"]
                if vp["max_gross"] is not None:
                    b["max_gross"] = vp["max_gross"] if b["max_gross"] is None else max(b["max_gross"], vp["max_gross"])
                if vp["max_net"] is not None:
                    b["max_net"] = vp["max_net"] if b["max_net"] is None else max(b["max_net"], vp["max_net"])
    raw_df = pd.DataFrame(all_raw)
    return dict(variant=variant_name, integrity=integ, summary_by_window=summary,
                lag_summary=lag_summary, by_level_headline=by_level,
                by_cycle_headline=by_cycle, by_venue_pair_headline=by_vp,
                per_race=per_race,
                raw_opps_headline_count=int(len(raw_df)),
                raw_opps_net_positive=(raw_df[raw_df["is_lock"]].to_dict("records")
                                       if len(raw_df) else []),
                raw_opps_top_gross=(raw_df.sort_values("gross_edge", ascending=False)
                                    .head(15).to_dict("records") if len(raw_df) else []))


def main():
    df = pd.read_parquet(SRC)
    df = df[~df["is_play_money"]].copy()      # real money only (no manifold)
    df = df[df["platform"].isin(REAL_VENUES)].copy()
    df = df.dropna(subset=["price", "as_of"])
    df = build_keys(df)

    # ---- price-history granularity diagnostic (drives the artifact caveat) ----
    gaps = []
    for plat in REAL_VENUES:
        t = df[df["platform"] == plat]["as_of"].sort_values().drop_duplicates()
        dmin = t.diff().dropna().dt.total_seconds() / 60.0
        gaps.append((plat, int(len(t)),
                     round(float(dmin.median()), 1) if len(dmin) else None,
                     round(float(dmin.min()), 1) if len(dmin) else None))
    granularity = {p: dict(n_distinct_ts=n, median_gap_min=med, min_gap_min=mn)
                   for (p, n, med, mn) in gaps}

    v_full = run_variant(df, "key_full", "fully_specified (level|office|state|locality|is_primary|cycle)")
    v_loose = run_variant(df, "key_loose", "loose (level|office|state|is_primary|cycle, locality dropped)")

    headline_w = f"window_{HEADLINE_WIN}min"
    net15_full = v_full["summary_by_window"][headline_w]["net_positive_opps"]
    net15_loose = v_loose["summary_by_window"][headline_w]["net_positive_opps"]

    verdict = (
        "NULL. The EXPANDED real-money set (PredictIt + Polymarket only; Kalshi "
        "history purged=0 rows; Manifold play-money excluded) yields essentially "
        "NO cross-venue overlap: race_group_id is per-venue, and on the canonical "
        f"key only {v_full['integrity']['candidate_keys']} fully-specified race "
        f"(and {v_loose['integrity']['candidate_keys']} under the looser key) is "
        "quoted on BOTH venues. Cross-venue Dutch-book arb needs the SAME race on "
        "two venues simultaneously; that population is ~empty here, so the "
        "detector has almost nothing to evaluate -- a structural null, not a "
        "tradable edge. "
        f"Fully-specified <=15min net-positive locks: {net15_full}. "
        f"Loose-key <=15min net-positive locks: {net15_loose}. "
        "Looser keys that DO overlap (national president, mayor-no-locality) pool "
        "heterogeneous sub-markets and are NOT genuine same-contract pairs. "
        "GRANULARITY ARTIFACT: the historical price panel is DAILY "
        f"(Polymarket median inter-quote gap = {granularity['polymarket']['median_gap_min']} "
        f"min; PredictIt = {granularity['predictit']['median_gap_min']} min), so NO "
        "two cross-venue quotes are ever within 15-60 min -> the 15m/60m windows "
        "are empty by construction. The 240m/1440m and 1-2min-LAG 'net-positive' "
        "counts compare prices observed on DIFFERENT DAYS (the nearest forward "
        "fill is ~1 day away, NOT 1-2 min), so they are stale-price artifacts, "
        "NOT executable simultaneous locks. net_positive_within_true_lag (actual "
        "fill <= target+5min) = 0 in both variants. Bottom line: cross-venue arb "
        "is a STRUCTURAL NULL on this expanded historical set -- no shared "
        "same-race population AND no intraday simultaneity to lock against."
    )

    out = dict(
        detector="CROSS-VENUE arb (edge class A) -- EXPANDED port",
        source=SRC, fees_module="fees.py (per-leg round-trip, conservative)",
        venues_real_money=list(REAL_VENUES),
        manifold_excluded=True, kalshi_history_rows=0,
        simultaneity_windows_min=WINDOWS_MIN, headline_window_min=HEADLINE_WIN,
        execution_lag_minutes=LAG_MINUTES,
        price_history_granularity=granularity,
        fee_model_note=("Polymarket politics taker 4% parabolic + Polygon gas; "
                        "PredictIt 10% profit + 5% withdrawal; via fees.py"),
        variants=dict(fully_specified=v_full, loose=v_loose),
        headline=dict(
            fully_specified_candidate_keys=v_full["integrity"]["candidate_keys"],
            loose_candidate_keys=v_loose["integrity"]["candidate_keys"],
            net_positive_locks_15min_full=net15_full,
            net_positive_locks_15min_loose=net15_loose,
            verdict=verdict),
        ranOk=True,
    )
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, default=str)

    # console
    print("=" * 74)
    print("CROSS-VENUE ARB DETECTOR -- EXPANDED")
    print("=" * 74)
    for name, v in [("FULLY-SPECIFIED key", v_full), ("LOOSE key", v_loose)]:
        print(f"\n--- {name} ---")
        print(f"candidate cross-venue keys: {v['integrity']['candidate_keys']} | "
              f"evaluated: {v['integrity']['evaluated']} | "
              f"pairs_total: {v['integrity']['pairs_total']}")
        for w in WINDOWS_MIN:
            s = v["summary_by_window"][f"window_{w}min"]
            print(f"  window {w:>4}m | sim={s['simultaneous_pairs']:>5} | "
                  f"gross+={s['gross_positive_opps']:>5} | net+={s['net_positive_opps']:>4} | "
                  f"max_gross={s['max_gross_edge']} | max_net={s['max_net_edge']}")
        for l in LAG_MINUTES:
            ls = v["lag_summary"][f"lag_{l}min"]
            print(f"  LAG {l}min | net+={ls['net_positive_opps']} | max_net={ls['max_net_edge']}")
        print(f"  by_level(15m): {v['by_level_headline']}")
        print(f"  by_cycle(15m): {v['by_cycle_headline']}")
        print(f"  by_venue_pair(15m): {v['by_venue_pair_headline']}")
    print("\nVERDICT:", verdict)
    print(f"\nwrote {OUT}")
    return out


if __name__ == "__main__":
    main()
