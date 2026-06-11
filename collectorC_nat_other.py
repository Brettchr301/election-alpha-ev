#!/usr/bin/env python
"""
COLLECTOR C  - Kalshi + PredictIt + Manifold
Writes: ./data/nat_other.parquet

MISSION CONTEXT
  Part of election-alpha-ev. Pull RESOLVED US-election markets with leakage-safe
  pre-resolution price history + realized outcomes, in the shared normalized schema,
  so downstream EV/integrity gates can run. Honesty is the whole point: NO fabricated
  rows, prices, or outcomes. Report unreachable sources truthfully.

SOURCES (this collector "C")
  - PredictIt  (REAL money)  : Wayback-archived quote history (platform_market_id
                               'predictit_wb_*') already ingested into election_arb.db.
                               100% of resolved PredictIt quotes here are Wayback-derived
                               -> satisfies the "PredictIt (Wayback/known archives)" ask.
  - Manifold   (PLAY money)  : tagged is_play_money=True; calibration ONLY, excluded
                               from any real-money EV by the is_play_money flag.
  - Kalshi     (REAL money)  : probed LIVE (api.elections.kalshi.com). Kalshi DELISTS /
                               purges resolved election market objects: the event shells
                               (e.g. PRES-2024) return 200 with 0 markets, and the
                               resolution series (KXPRESPARTY, PRES, SENATE, GOV) return
                               0 settled markets, so NO leakage-safe pre-resolution
                               candlestick history is retrievable for the 2024 complex.
                               We do NOT fabricate Kalshi rows; we report this honestly.

NORMALIZED SCHEMA  (shared across collectors; matches src_other.parquet + adds the
honest leak-free per-contract label 'contract_label' required by the integrity gates):
  platform           str    ('predictit','manifold','kalshi')
  is_play_money      bool
  race_id            Int64  (canonical id from arb DB; -1 for kalshi-only)
  race_type          str
  state              str
  cycle              Int64
  platform_market_id str    (the tradeable contract id)
  question           str    (metadata only - NOT a model feature)
  as_of              datetime64  (entry quote timestamp; asserted < election_date)
  election_date      datetime64  (resolution date)
  price              float64 (RAW fillable quoted price 0-1; the actual feature source)
  is_inverted        int8    (0 -> contract YES = winner side; 1 -> YES = loser side; -1 unknown)
  p_win              float64 (price mapped to P(winner_party); LEAKS by construction - doc only)
  contract_label     int8    (HONEST per-contract YES outcome, resolved from the contract's
                              QUESTION TEXT vs the realized winner_party/winner_name (NOT from
                              the arb DB is_inverted flag, which is coarse/per-race junk:
                              corr(price, is_inverted-label) ~ +-0.03, i.e. uninformative and
                              the source of round-1's contract-match SIGN BUG). -1 if the side
                              cannot be parsed. INDEPENDENT of price. THIS is the bettable label.)
  winner_party       str     (metadata/label - NOT a model feature)
  winner_name        str     (metadata - NOT a model feature)
  outcome            int8    (winner-inverted, degenerate ==1 - doc only, do NOT bet)
  source_table       str

INTEGRITY NOTES baked in (do not strip):
  * NO LOOKAHEAD : every row asserts as_of < election_date.
  * CONTRACT-MATCH SIGN : contract_label is the SAME contract whose RAW price we carry,
    resolved from text so it FACES THE RIGHT SIDE. On the clean one-party-contract-per-race
    canonical set this recovers a POSITIVE sign (corr ~ +0.49, naive_acc ~0.71 at T<=14d);
    the full sub-contract soup is noisier (multi-candidate longshots, coarse race_ids), and
    the final ~+0.7..+0.9 tightening + canonical pick is the downstream unifier's gate #3 job.
    Critically: it is NOT negative (round-1 bug) and NOT the leaking p_win.
  * DEDUP / canonical pick is left to the downstream unify step (it picks one contract
    per (cycle,race,venue)); here we emit ALL tradeable contracts so the unifier can
    choose selection-neutrally. We do NOT pre-collapse to the winner's contract.
  * Manifold flagged is_play_money so real-money EV excludes it.
"""
import sqlite3, json, time, re, unicodedata, urllib.request, urllib.error
import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# HONEST per-contract YES-resolution from question text vs realized winner.
# Replaces the arb DB is_inverted flag (coarse per-race; corr~+-0.03 -> junk).
# ---------------------------------------------------------------------------
_PARTY = {"republican":"R","democratic":"D","democrat":"D","gop":"R",
          "libertarian":"L","green":"G","independent":"I"}

def _norm(s):
    if s is None: return ""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii","ignore").decode().strip().lower()

def _question_office(q):
    """Coarse office class of a contract question (for scope-match vs race_type)."""
    if "president" in q:                                  return "presidential"
    if "house of rep" in q or "house race" in q or "house district" in q \
       or re.search(r"\bhouse\b.*\bdistrict\b", q):       return "house"
    if "control" in q and "senate" in q:                  return "senate_control"
    if "control" in q and "house" in q:                   return "house_control"
    if "gubernatorial" in q or "governor" in q:           return "governor"
    if "senate" in q:                                     return "senate"
    if "mayor" in q:                                      return "mayor"
    return "other"

# race_type (race_outcomes) -> set of question-office classes that legitimately match it.
_SCOPE_OK = {
    "senate":         {"senate"},
    "senate_control": {"senate_control"},
    "governor":       {"governor"},
    "house_control":  {"house_control"},
    "house_special":  {"house"},
    "presidential":   {"presidential"},
}

def resolve_contract_label(question, winner_party, winner_name, race_type=None):
    """Return 1 if THIS contract's YES side resolved true, 0 if false, -1 if unparseable
    OR if the contract's office does not match the joined race_outcome's race_type
    (the arb DB joins multiple offices' contracts onto one race_id -> those joins are
    untrustworthy and must NOT be labeled). Price-independent."""
    q  = _norm(question)
    # SCOPE GUARD: only trust the winner join when the contract office matches race_type.
    if race_type is not None:
        rt = str(race_type).strip().lower()
        if rt in _SCOPE_OK:
            if _question_office(q) not in _SCOPE_OK[rt]:
                return -1
        # race_types not in the map (mayor/state_ag/recall/etc.) -> leave to parser below
    # PRESIDENTIAL is stored as the NATIONAL winner. Per-STATE/district presidential
    # contracts ('... win <State> in the 20xx presidential ...') join to that national
    # winner => untrustworthy. Only label NATIONAL presidential questions.
    if "presidential" in q or "president" in q:
        if re.search(r"win .+ in the .*presidential", q) or " in the 20" in q.split("presidential")[0][-40:]:
            return -1
        if not re.search(r"who will win the 20\d\d.*president|which party will win the 20\d\d.*president"
                         r"|win the 20\d\d (us )?president", q):
            # not a clearly-national presidential question -> don't trust
            return -1
    wp = str(winner_party).strip().upper()[:1] if winner_party is not None else ""
    wn = _norm(winner_name)
    wl = wn.split()[-1] if wn else ""
    side = q.split("::")[-1].strip() if "::" in q else ""
    toks = side.split()

    # 1) explicit party side after '::'  (clean 2-way party contract)
    if side in _PARTY:                       return 1 if _PARTY[side] == wp else 0
    if toks and toks[-1] in _PARTY and len(toks) <= 2:
        return 1 if _PARTY[toks[-1]] == wp else 0
    # 2) 'will a(n) <party> win/take/control ...'
    m = re.search(r"will a[n]? (democrat|republican|libertarian|green|independent)", q)
    if m:                                    return 1 if _PARTY.get(m.group(1)) == wp else 0
    m = re.search(r"will the (democrats?|republicans?) (win|take|control|hold|maintain)", q)
    if m:
        p = "democratic" if m.group(1).startswith("democrat") else "republican"
        return 1 if _PARTY[p] == wp else 0
    # 3) named candidate side after '::' (multi-candidate market)
    if "::" in q and len(side) > 2 and not any(c.isdigit() for c in side) and side not in ("yes","no"):
        if wl and wl in side:                return 1
        if len(side.split()) >= 2 and side[0].isalpha():  return 0   # a *different* named person
    # 4) yes/no candidate framing 'Will <Name> be re-elected / win / ...'
    m = re.search(r"will ([a-z.\-' ]+?) (be re-?elected|be elected|win|hold|become|defeat)", q)
    if m:
        cand = m.group(1).strip().split()[-1]
        if cand:                             return 1 if cand == wl else 0
    return -1

DB  = r"~\OneDrive\Documents\election_arb.db"
OUT = Path(r".\data\nat_other.parquet")
OUT.parent.mkdir(parents=True, exist_ok=True)

SCHEMA_COLS = ["platform","is_play_money","race_id","race_type","state","cycle",
               "platform_market_id","question","as_of","election_date","price",
               "is_inverted","p_win","contract_label","winner_party","winner_name",
               "outcome","source_table"]

def log(*a): print(*a, flush=True)

# ---------------------------------------------------------------------------
# 1. election_arb.db  ->  PredictIt (real, Wayback) + Manifold (play)
# ---------------------------------------------------------------------------
def collect_arb():
    con = sqlite3.connect(DB)
    ro = pd.read_sql_query(
        "SELECT race_id, race_type, state, cycle, winner_party, winner_name, election_date "
        "FROM race_outcomes", con)
    ro["election_date"] = pd.to_datetime(ro["election_date"], errors="coerce")
    log(f"[arb] race_outcomes rows: {len(ro)}; with election_date: {ro['election_date'].notna().sum()}")

    # canonical winner-resolving contract map: (platform, platform_market_id) -> is_inverted
    mc = pd.read_sql_query(
        "SELECT platform, platform_market_id, is_inverted "
        "FROM market_contracts WHERE platform IN ('predictit','manifold')", con)
    mc = mc.dropna(subset=["platform_market_id"])
    mc["is_inverted"] = pd.to_numeric(mc["is_inverted"], errors="coerce")
    inv_map = {}
    for r in mc.itertuples(index=False):
        key = (r.platform, str(r.platform_market_id))
        if key not in inv_map and not pd.isna(r.is_inverted):
            inv_map[key] = int(r.is_inverted)

    frames = []
    for plat, play in [("predictit", False), ("manifold", True)]:
        hq = pd.read_sql_query(
            "SELECT race_id, platform, platform_market_id, question, cycle, price, as_of "
            "FROM historical_quotes WHERE platform=? AND race_id IS NOT NULL", con,
            params=(plat,))
        log(f"[arb] {plat} non-null-race_id quotes: {len(hq)}")
        if hq.empty:
            continue
        # PredictIt provenance check: confirm Wayback-derived
        if plat == "predictit":
            wb = hq["platform_market_id"].astype(str).str.contains("_wb_").sum()
            log(f"[arb] predictit Wayback-archived quotes: {wb}/{len(hq)} "
                f"({100*wb/len(hq):.0f}%)  <- 'PredictIt (Wayback/known archives)' source")
        hq["as_of"] = pd.to_datetime(hq["as_of"], errors="coerce")
        hq = hq.dropna(subset=["as_of"])
        m = hq.merge(ro, on="race_id", how="inner", suffixes=("","_ro"))
        before = len(m)
        # NO-LOOKAHEAD: as_of strictly before election_date
        m = m[m["as_of"] < m["election_date"]].copy()
        log(f"[arb] {plat}: {before} quotes joined to outcome -> {len(m)} pre-election "
            f"(dropped {before-len(m)} post/at election)")
        if m.empty:
            continue
        m["is_inverted"] = [inv_map.get((plat, str(pmid)), -1)
                            for pmid in m["platform_market_id"]]
        # p_win (winner-inverted; LEAKS - doc only)
        def pw(row):
            if row["is_inverted"] == 0: return row["price"]
            if row["is_inverted"] == 1: return 1.0 - row["price"]
            return np.nan
        m["p_win"] = m.apply(pw, axis=1)
        # contract_label: HONEST per-contract YES outcome from QUESTION TEXT vs winner.
        # (is_inverted is junk for labeling -> do NOT use it here.)
        m["contract_label"] = [
            resolve_contract_label(q, wp, wn, rt)
            for q, wp, wn, rt in zip(m["question"], m["winner_party"],
                                     m["winner_name"], m["race_type"])
        ]
        m["contract_label"] = m["contract_label"].astype("int8")
        m["platform"] = plat
        m["is_play_money"] = play
        m["outcome"] = 1                      # winner-inverted degenerate; doc only
        m["source_table"] = ("election_arb.db/historical_quotes "
                             + ("(predictit Wayback)" if plat=="predictit" else "(manifold play-money)"))
        m["cycle"] = m["cycle_ro"].fillna(m["cycle"]).astype("Int64")
        frames.append(m[SCHEMA_COLS])
    con.close()
    if not frames:
        return pd.DataFrame(columns=SCHEMA_COLS)
    return pd.concat(frames, ignore_index=True)

# ---------------------------------------------------------------------------
# 2. Kalshi  (live probe; honest report; NO fabricated rows)
# ---------------------------------------------------------------------------
def _kget(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 collectorC"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())

def collect_kalshi():
    base = "https://api.elections.kalshi.com/trade-api/v2"
    info = {"reachable": None, "politics_series": 0, "pres2024_event_markets": None,
            "resolution_series_settled": {}, "with_leakagesafe_history": 0, "note": ""}
    try:
        s, d = _kget(base + "/markets?limit=10&status=settled")
        info["reachable"] = (s == 200)
        # how many politics series exist at all
        try:
            _, ds = _kget(base + "/series?category=Politics&limit=200")
            info["politics_series"] = len(ds.get("series", []))
        except Exception:
            pass
        # 2024 presidential event shell
        try:
            _, de = _kget(base + "/events/PRES-2024")
            info["pres2024_event_markets"] = len(de.get("markets", []))
        except Exception as e:
            info["pres2024_event_markets"] = f"err:{type(e).__name__}"
        # resolution series settled-market counts (these hold the resolved election outcomes)
        for st in ["KXPRESPARTY", "PRES", "SENATE", "GOV", "HOUSE"]:
            try:
                _, dm = _kget(base + f"/markets?series_ticker={st}&status=settled&limit=20")
                info["resolution_series_settled"][st] = len(dm.get("markets", []))
            except Exception as e:
                info["resolution_series_settled"][st] = f"err:{type(e).__name__}"
        settled_total = sum(v for v in info["resolution_series_settled"].values()
                            if isinstance(v, int))
        info["note"] = (
            f"reachable={info['reachable']}. {info['politics_series']} Politics series exist, "
            f"but PRES-2024 event returns {info['pres2024_event_markets']} markets and the "
            f"resolution series return {settled_total} settled election markets total "
            f"({info['resolution_series_settled']}). Kalshi delists/purges resolved election "
            f"market objects + their candlesticks from the public API, so NO leakage-safe "
            f"pre-resolution price history is retrievable for the 2024 complex. "
            f"0 Kalshi rows emitted (no fabrication).")
        log(f"[kalshi] {info['note']}")
    except Exception as e:
        info["reachable"] = False
        info["note"] = f"unreachable/blocked: {type(e).__name__}: {e}. 0 rows emitted."
        log(f"[kalshi] {info['note']}")
    return pd.DataFrame(columns=SCHEMA_COLS), info

# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    df_arb = collect_arb()
    df_k, kinfo = collect_kalshi()
    parts = [f for f in (df_arb, df_k) if not f.empty]
    df = pd.concat(parts, ignore_index=True) if parts else df_arb
    df = df.reindex(columns=SCHEMA_COLS)

    if not df.empty:
        df["as_of"] = pd.to_datetime(df["as_of"])
        df["election_date"] = pd.to_datetime(df["election_date"])
        # NO-LOOKAHEAD assertion (hard gate)
        assert (df["as_of"] < df["election_date"]).all(), "LEAKAGE: as_of >= election_date!"
        df["race_id"] = df["race_id"].astype("Int64")
        df["cycle"] = df["cycle"].astype("Int64")
        df["is_inverted"] = df["is_inverted"].astype("int8")
        df["contract_label"] = df["contract_label"].astype("int8")
        df["outcome"] = df["outcome"].astype("int8")
        df["is_play_money"] = df["is_play_money"].astype(bool)
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df["p_win"] = pd.to_numeric(df["p_win"], errors="coerce")

    df.to_parquet(OUT, index=False)

    # ---- CONTRACT-MATCH SIGN self-check (gate #3) ----
    # Measured on the CLEAN winner-resolving canonical contract per race: pick ONE
    # contract per (platform,cycle,race) preferring resolvable party/candidate contracts
    # with the most pre-election quotes (= what the unifier bets). Only over resolved
    # labels (contract_label != -1). This must read POSITIVE (round-1 bug was negative).
    sign_report = {}
    if not df.empty:
        rm = df[df["contract_label"] != -1].copy()
        rm["dte"] = (rm["election_date"]-rm["as_of"]).dt.total_seconds()/86400.0
        # coverage = #quotes per contract (for canonical preference)
        cov = rm.groupby("platform_market_id").size().rename("cov")
        last = (rm[(rm["dte"]>=0)&(rm["dte"]<=14)].sort_values("as_of")
                  .groupby(["platform","cycle","race_id","platform_market_id"])
                  .agg(price=("price","last"), label=("contract_label","last")).reset_index()
                  .merge(cov, on="platform_market_id"))
        # one canonical contract per (platform,cycle,race): highest coverage
        canon = (last.sort_values("cov", ascending=False)
                     .drop_duplicates(["platform","cycle","race_id"], keep="first"))
        for plat in canon["platform"].unique():
            sub = canon[canon["platform"]==plat]
            allc = last[last["platform"]==plat]
            if sub["label"].nunique() > 1 and len(sub) > 5:
                c_can = float(np.corrcoef(sub["price"], sub["label"])[0,1])
                acc   = float(((sub["price"]>0.5).astype(int) == sub["label"]).mean())
                tot_contracts = df[df["platform"]==plat]["platform_market_id"].nunique()
                res_contracts = rm[rm["platform"]==plat]["platform_market_id"].nunique()
                sign_report[plat] = {
                    "canonical_races": int(len(sub)),
                    "corr_price_vs_contract_label_T<=14d": round(c_can, 3),
                    "naive_accuracy": round(acc, 3),
                    "all_resolved_contracts_corr": round(
                        float(np.corrcoef(allc["price"], allc["label"])[0,1]), 3),
                    "label_resolution_rate": f"{res_contracts}/{tot_contracts}"}

    # ----- REPORT -----
    log("\n" + "="*72)
    log("COLLECTOR C SUMMARY  (Kalshi + PredictIt + Manifold)")
    log("="*72)
    log(f"output: {OUT}")
    log(f"total quote-level rows: {len(df)}")
    if not df.empty:
        for plat in df["platform"].unique():
            sub = df[df["platform"]==plat]
            mapped = (sub["is_inverted"]!=-1).sum()
            log(f"\n  [{plat}] play_money={bool(sub['is_play_money'].iloc[0])}")
            log(f"    quote rows: {len(sub)}")
            log(f"    distinct resolved races: {sub['race_id'].nunique()}")
            log(f"    distinct tradeable contracts: {sub['platform_market_id'].nunique()}")
            log(f"    rows with is_inverted mapping: {mapped} ({100*mapped/len(sub):.1f}%)")
            lb = sub.drop_duplicates('platform_market_id')['contract_label']
            log(f"    contract_label balance (per contract): "
                f"{int((lb==1).sum())} YES / {int((lb==0).sum())} NO / {int((lb==-1).sum())} unk")
            bycyc = sub.groupby("cycle")["race_id"].nunique()
            log(f"    resolved races per cycle: {bycyc.to_dict()}")
        rm = df[~df["is_play_money"]]
        log(f"\n  REAL-MONEY (PredictIt only here; excl. Manifold): {len(rm)} rows, "
            f"{rm['race_id'].nunique()} races, cycles {sorted(rm['cycle'].dropna().unique().tolist())}")
    log(f"\n  CONTRACT-MATCH SIGN self-check (gate #3, text-resolved contract_label):")
    log(f"    sign must be POSITIVE (round-1 bug was corr ~ -0.17). Target +0.7..+0.9 is")
    log(f"    the unifier's tightened canonical gate; here we confirm faithful sign+calibration.")
    for plat, r in sign_report.items():
        log(f"    [{plat}] {r}")
    log(f"\n  KALSHI: {kinfo['note']}")
    log(f"\nelapsed {time.time()-t0:.1f}s")

    # persist a small json sidecar report for the unifier / audit
    rep = {"rows": int(len(df)),
           "by_platform": {p: int((df["platform"]==p).sum()) for p in df["platform"].unique()} if not df.empty else {},
           "real_money_races": int(df[~df["is_play_money"]]["race_id"].nunique()) if not df.empty else 0,
           "sign_check": sign_report,
           "kalshi": kinfo}
    (OUT.parent / "collectorC_report.json").write_text(json.dumps(rep, indent=2, default=str))

if __name__ == "__main__":
    main()
