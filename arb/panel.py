#!/usr/bin/env python
"""
CROSS-VENUE QUOTE PANEL builder.

GOAL
  From the raw multi-venue quote files, build a direction-normalized P(winner-side)
  time series per (canonical race, venue), then a table of comparable
  (race, time-bucket) rows where >=2 REAL-MONEY venues both have a pre-resolution
  quote inside a tight simultaneity window. This is the substrate for testing a
  market-neutral cross-venue arbitrage strategy.

INPUTS  (data/)
  nat_polymarket.parquet    HF Polymarket token contracts (price faces own label; outcome col)
  nat_arbdb_github.parquet  election_arb.db canonical + GitHub midterm dump (is_inverted/p_win)
  nat_other.parquet         PredictIt (real-money) + Manifold (PLAY money -> EXCLUDED)
  resolved_markets_v2.parquet  canonical-contract convention reference (1 per race, deduped)

CANONICAL CONVENTION (mirrors unify_v2.py, the audited v2 unifier)
  Each emitted contract is oriented so yes_price = P(its own YES side) and
  yes_label = 1 iff that YES side won. We then map every venue to the SAME
  reference direction:   winp = yes_price if yes_label==1 else (1 - yes_price)
  => winp = P(SAME winner side) for that race, comparable across venues.

HARD GATES honored here
  1. DIRECTION NORMALIZATION via winp (above). Per-source direction QUALITY is
     measured (late-window winp should -> ~0.86 if the side really is the winner,
     and corr(yes_price, yes_label) should be strongly +). Sources that FAIL this
     discipline are flagged dir_ok=False and must not be trusted for an arb claim.
  2. SIMULTANEITY: only (race, venueA, venueB) leg pairs whose quotes fall in the
     SAME time bucket within a tight tolerance (<=1h primary, <=24h relaxed) AND
     both pre-resolution (as_of < election_date) are emitted as comparable rows.
  3/4/5 (fees / size / true-arb vs convergence) are downstream of this panel; the
     panel carries winp + raw yes_price + platform so the EV engine can apply them.

REAL-MONEY VENUES PRESENT: polymarket, predictit.  Kalshi: NOT present in any file
  (verified) -> Polymarket-Kalshi and Kalshi-PredictIt counts are reported as 0
  for lack of data, never fabricated.

OUTPUT
  data/xvenue_panel.parquet  one row per comparable observation:
      race_key, time_bucket, platform_a, platform_b, as_of_a, as_of_b, dt_minutes,
      winp_a, winp_b, yes_price_a, yes_price_b, yes_label, days_to_election,
      window_h(=1 or 24), office, state, cycle, election_date,
      dir_ok_a, dir_ok_b   (False => that leg's source failed direction discipline)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r".")
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))
import unify_v2 as U  # reuse audited per-source loaders / orientation

PLAY_MONEY_EXCLUDE = {"manifold"}
SINGLE_WINNER = {"SENATE", "GOVERNOR", "HOUSE", "PRESIDENT"}
LATE_DAYS = 3.0          # "late" window for direction-discipline check
WINDOWS_H = [1, 24]      # simultaneity tolerances to emit


def load_realmoney_quotes():
    """All real-money quotes with yes_price/yes_label and a cross-venue race_key."""
    parts = []
    for fn in (U.load_polymarket, U.load_arbdb, U.load_predictit):
        d = fn().copy()
        for c in ("winner_party", "winner_name"):
            if c not in d:
                d[c] = None
        parts.append(d)
    allq = pd.concat(parts, ignore_index=True, sort=False)
    allq = allq[allq["as_of"] < allq["election_date"]].copy()      # pre-resolution only
    allq = allq[~allq["is_play_money"]].copy()                     # drop play money
    allq = allq[~allq["platform"].str.lower().isin(PLAY_MONEY_EXCLUDE)].copy()

    # collapse polymarket_gh into polymarket as one venue
    allq["venue"] = allq["platform"].replace({"polymarket_gh": "polymarket"})
    allq = allq[allq["venue"].isin(["polymarket", "predictit"])].copy()

    # cross-venue single-winner state race key (same real race across venues)
    sw = allq["office"].isin(SINGLE_WINNER) & (allq["state"].fillna("US") != "US")
    allq.loc[sw, "race_key"] = (
        "RACE|" + allq.loc[sw, "cycle"].astype(str) + "|"
        + allq.loc[sw, "office"] + "|" + allq.loc[sw, "state"].astype(str))

    # DROP mislabeled overall/control contracts when attached to a single-winner state race
    overall = allq["src_contract_id"].astype(str).str.contains(
        "overall|control|combo", case=False, na=False)
    allq = allq[~(sw & overall)].copy()

    # direction-normalized winner-side probability
    allq["winp"] = np.where(allq["yes_label"] == 1,
                            allq["yes_price"], 1 - allq["yes_price"])
    allq["src_contract_uid"] = (allq["source"] + "::" + allq["race_key"]
                                + "::" + allq["src_contract_id"].astype(str))
    allq["days_to"] = (allq["election_date"] - allq["as_of"]).dt.total_seconds() / 86400.0
    return allq


def direction_quality(allq):
    """Per-source direction discipline. Returns dict source -> (corr, late_mean, n, ok)."""
    rep = {}
    for src, d in allq.groupby("source"):
        sub = d.dropna(subset=["yes_price", "yes_label"])
        if sub["yes_label"].nunique() > 1 and len(sub) > 5:
            corr = float(np.corrcoef(sub["yes_price"], sub["yes_label"])[0, 1])
        else:
            corr = float("nan")
        late = d[d["days_to"] <= LATE_DAYS]
        lm = float(late["winp"].mean()) if len(late) else float("nan")
        # discipline: late winner-side mean should be high (>0.6) AND corr positive (>0.3)
        ok = (np.isfinite(lm) and lm >= 0.6) and (np.isfinite(corr) and corr >= 0.3)
        rep[src] = dict(corr=round(corr, 3), late_mean=round(lm, 3),
                        n=int(len(d)), late_n=int(len(late)), dir_ok=bool(ok))
    return rep


def pick_canonical(allq, dirrep):
    """One canonical contract per (race_key, venue).

    SELECTION ORDER (direction-discipline first -- HARD GATE 1):
      1. prefer a source whose dir_ok=True (direction verified) over a
         direction-broken source, even if the broken one has more quotes
         (a high-coverage but mis-oriented leg is the round-1 false-arb trap);
      2. then most pre-election coverage;
      3. then highest late winner-side mean (the liquid favorite side).
    """
    src_ok = {s: int(r["dir_ok"]) for s, r in dirrep.items()}
    cov = (allq.groupby(["race_key", "venue", "src_contract_uid", "source"])
                .agg(n=("winp", "size"),
                     late_winp=("winp", lambda s: s[allq.loc[s.index, "days_to"] <= LATE_DAYS].mean()),
                     mean_winp=("winp", "mean"))
                .reset_index())
    cov["late_winp"] = cov["late_winp"].fillna(cov["mean_winp"])
    cov["dir_ok"] = cov["source"].map(src_ok).fillna(0).astype(int)
    cov = cov.sort_values(["race_key", "venue", "dir_ok", "n", "late_winp"],
                          ascending=[True, True, False, False, False])
    chosen = set(cov.drop_duplicates(["race_key", "venue"], keep="first")["src_contract_uid"])
    return allq[allq["src_contract_uid"].isin(chosen)].copy()


def build_panel(canon, dirrep):
    """Emit comparable (race, venue-pair, time) rows within each tolerance window."""
    # which races have >=2 venues
    g = canon.groupby("race_key")["venue"].nunique()
    multi = set(g[g >= 2].index)
    rows = []
    src_ok = {s: r["dir_ok"] for s, r in dirrep.items()}

    for rk in sorted(multi):
        d = canon[canon["race_key"] == rk]
        venues = sorted(d["venue"].unique())
        meta = d.iloc[0]
        for i in range(len(venues)):
            for j in range(i + 1, len(venues)):
                va, vb = venues[i], venues[j]
                A = d[d["venue"] == va][["as_of", "winp", "yes_price", "yes_label",
                                         "days_to", "source"]].sort_values("as_of")
                B = d[d["venue"] == vb][["as_of", "winp", "yes_price", "yes_label",
                                         "days_to", "source"]].sort_values("as_of")
                if A.empty or B.empty:
                    continue
                # nearest-time merge each A quote to closest B quote
                merged = pd.merge_asof(
                    A, B, on="as_of", direction="nearest",
                    suffixes=("_a", "_b"), tolerance=pd.Timedelta(hours=max(WINDOWS_H)))
                merged = merged.dropna(subset=["winp_b"])
                if merged.empty:
                    continue
                merged["dt_minutes"] = (
                    merged["as_of"] - merged["as_of"]).dt.total_seconds()  # placeholder
                # recompute true |dt| using the matched B time: merge_asof drops B's as_of,
                # so redo with both timestamps preserved
                B2 = B.rename(columns={"as_of": "as_of_b"})
                A2 = A.rename(columns={"as_of": "as_of_a"})
                m = pd.merge_asof(
                    A2.sort_values("as_of_a"), B2.sort_values("as_of_b"),
                    left_on="as_of_a", right_on="as_of_b", direction="nearest",
                    suffixes=("_a", "_b"), tolerance=pd.Timedelta(hours=max(WINDOWS_H)))
                m = m.dropna(subset=["as_of_b"])
                if m.empty:
                    continue
                m["dt_minutes"] = (m["as_of_a"] - m["as_of_b"]).dt.total_seconds().abs() / 60.0
                for wh in WINDOWS_H:
                    mm = m[m["dt_minutes"] <= wh * 60.0].copy()
                    if mm.empty:
                        continue
                    src_a = mm["source_a"].iloc[0]
                    src_b = mm["source_b"].iloc[0]
                    for _, r in mm.iterrows():
                        rows.append(dict(
                            race_key=rk, office=meta["office"], state=meta["state"],
                            cycle=int(meta["cycle"]), election_date=meta["election_date"],
                            platform_a=va, platform_b=vb,
                            source_a=src_a, source_b=src_b,
                            as_of_a=r["as_of_a"], as_of_b=r["as_of_b"],
                            dt_minutes=round(float(r["dt_minutes"]), 2),
                            window_h=wh,
                            winp_a=round(float(r["winp_a"]), 4),
                            winp_b=round(float(r["winp_b"]), 4),
                            yes_price_a=round(float(r["yes_price_a"]), 4),
                            yes_price_b=round(float(r["yes_price_b"]), 4),
                            days_to_election=round(float(min(r["days_to_a"], r["days_to_b"])), 3),
                            dir_ok_a=bool(src_ok.get(src_a, False)),
                            dir_ok_b=bool(src_ok.get(src_b, False)),
                        ))
    return pd.DataFrame(rows)


def main():
    allq = load_realmoney_quotes()
    dirrep = direction_quality(allq)
    canon = pick_canonical(allq, dirrep)
    panel = build_panel(canon, dirrep)

    out = DATA / "xvenue_panel.parquet"
    if panel.empty:
        panel = pd.DataFrame(columns=[
            "race_key", "office", "state", "cycle", "election_date", "platform_a",
            "platform_b", "source_a", "source_b", "as_of_a", "as_of_b", "dt_minutes",
            "window_h", "winp_a", "winp_b", "yes_price_a", "yes_price_b",
            "days_to_election", "dir_ok_a", "dir_ok_b"])
    panel.to_parquet(out, index=False)

    # ---- REPORT ----
    print("=" * 72)
    print("CROSS-VENUE QUOTE PANEL  ->", out)
    print("=" * 72)
    print("\n[1] PER-SOURCE DIRECTION DISCIPLINE  (winp -> ~0.86 if true winner side)")
    print(f"    {'source':16} {'corr':>7} {'late_mean':>10} {'late_n':>7} {'n':>8}  dir_ok")
    for s, r in sorted(dirrep.items()):
        print(f"    {s:16} {r['corr']:>7} {r['late_mean']:>10} {r['late_n']:>7} {r['n']:>8}  {r['dir_ok']}")

    g = canon.groupby("race_key")["venue"].nunique()
    multi = g[g >= 2]
    print(f"\n[2] RACES with >=2 REAL-MONEY venues overlapping: {len(multi)}")
    for rk in sorted(multi.index):
        vs = sorted(canon[canon.race_key == rk]["venue"].unique())
        print(f"      {rk:28} venues={vs}")

    print("\n[3] COMPARABLE OBSERVATIONS per venue-pair  (both legs pre-resolution, in-window)")
    pairs_all = ["polymarket|predictit", "polymarket|kalshi", "kalshi|predictit"]
    for wh in WINDOWS_H:
        print(f"    window <= {wh}h:")
        if not panel.empty:
            sub = panel[panel.window_h == wh]
            cnt = (sub.assign(pp=sub.platform_a + "|" + sub.platform_b)
                      .groupby("pp").size().to_dict())
        else:
            cnt = {}
        for pp in pairs_all:
            n = cnt.get(pp, 0)
            tag = "  (NO DATA: Kalshi absent from all files)" if "kalshi" in pp else ""
            print(f"        {pp:24} {n:>6}{tag}")

    print("\n[4] DIRECTION-VERIFIED comparable rows (both legs dir_ok=True):")
    if not panel.empty:
        ok = panel[panel.dir_ok_a & panel.dir_ok_b]
        print(f"        total in-panel rows: {len(panel)}")
        print(f"        dir_ok-both rows:    {len(ok)}")
        for wh in WINDOWS_H:
            sub = ok[ok.window_h == wh]
            if not sub.empty:
                c = float(np.corrcoef(sub.winp_a, sub.winp_b)[0, 1]) if len(sub) > 2 and sub.winp_a.nunique()>1 and sub.winp_b.nunique()>1 else float("nan")
                print(f"        window<= {wh}h: n={len(sub)}  corr(winp_a,winp_b)={round(c,3)} "
                      f"mean|winp_a-winp_b|={round((sub.winp_a-sub.winp_b).abs().mean(),3)}")
    else:
        print("        (panel empty)")
    return panel, dirrep


if __name__ == "__main__":
    main()
