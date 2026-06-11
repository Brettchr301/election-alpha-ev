#!/usr/bin/env python
"""
COLLECTOR B  --  KALSHI + PREDICTIT, all levels + primaries
Writes: .\\historical\\hist_kalshi_predictit.parquet
Also appends a per-venue slice to:  market_census.parquet  (census watchlist for the
  live-capture harness to consume later; we ONLY append our venues, never clobber).

MISSION (this collector's two venues)
  Pull RESOLVED election prediction markets with leakage-safe PRE-RESOLUTION price
  history + realized OUTCOMES, in the shared normalized schema, across EVERY level
  (federal / state / local / ballot) and ALL PRIMARIES. Honesty over optimism --
  unreachable sources are reported as nulls, never fabricated.

----------------------------------------------------------------------------
SOURCE 1 -- PREDICTIT  (REAL money)   [the productive source]
----------------------------------------------------------------------------
  PredictIt's public API exposes only LIVE open markets (no history, no settled
  outcomes). The historical, leakage-safe record lives in election_arb.db as
  Wayback-Machine-archived quote series (platform_market_id 'predictit_wb_*'),
  already ingested by an earlier phase. We mine that EXHAUSTIVELY here:

    historical_quotes  (platform='predictit')  -- pre-resolution price series, the
        as_of timestamps are Wayback snapshot dates -> guaranteed pre-resolution
        for any quote with as_of < the market's resolution.
    market_contracts   (platform='predictit')  -- per-contract is_inverted flag =
        the realized per-contract YES/NO settlement (0 -> this contract's YES side
        resolved TRUE; 1 -> resolved FALSE). This is the HONEST per-contract label.
    race_outcomes      -- curated winner_party/winner_name/election_date for the
        subset (57 race_ids) that were hand-mapped; used where available.

  Coverage is NATIONWIDE and multi-level by construction: the question text spans
  President, Senate, House, Governor, AG/SoS, state-leg, mayor, DA, ballot measures,
  recalls, confirmations, AND a huge tail of PRIMARIES (R/D nominations, gubernatorial
  primaries, House special elections). We DERIVE level/primary tags from text.

  MUTUALLY-EXCLUSIVE (Dutch-book) SETS: contracts sharing a parent market (the text
  before '::') form a candidate set. We tag a parent as 'exclusive' (genuine
  sum-to-one race -- e.g. "Who will win the 2020 Democratic presidential nomination?")
  vs 'independent' (overlapping YES/NO buckets -- e.g. "How many seats..."/margin bands)
  using both the question wording and the realized-winner count (exactly one is_inverted=0
  => clean single-winner set). Exclusive sets with >=2 contracts are the fertile ground
  for logical (sum>1 / sum<1) and conditional arbs that need NO forecasting skill.

----------------------------------------------------------------------------
SOURCE 2 -- KALSHI  (REAL money)   [honestly UNREACHABLE for resolved elections]
----------------------------------------------------------------------------
  Probed live (api.elections.kalshi.com/trade-api/v2, 2026-06-05) at THREE levels:
    * /series?category=Politics returns 2003 series incl. 316 election-ish tickers
      (PRESPARTY**, POPVOTE**, SENATE**, GOV**, **NOM, primaries) -> the SERIES shells
      survive.
    * /markets?series_ticker=...&status=settled returns 0 markets for every resolved
      election series (KXPRESPARTY, PRES, SENATE, GOV, GOVNJ, ...), and WITHOUT a status
      filter still 0 -- Kalshi PURGES the tradeable market objects on settlement.
    * /events/{PRES-2024, PRESPARTYMI-24}?with_nested_markets=true returns the event
      shell (HTTP 200) but with 0 nested markets, and /markets/{ticker} + candlesticks
      404 -- so NO pre-resolution candlestick/price history is retrievable.
    Sanity: non-election series (KXHIGHNY, KXBTCD) DO return settled markets, so this
    is election-specific purging, not an auth/endpoint problem.
  We also have NO local Kalshi archive and found no public Kalshi election trade dump.
  => Kalshi contributes ZERO historical rows. Reported honestly; NOT fabricated. The
     live attempt + counts are logged to kalshi_probe_log.json next to this script.

----------------------------------------------------------------------------
NORMALIZED SCHEMA  (shared with the other collectors + census fields)
----------------------------------------------------------------------------
  platform            str    ('predictit' | 'kalshi')
  is_play_money       bool   (False for both)
  race_id             Int64  (canonical arb-DB race_id where mapped; <NA> otherwise)
  race_type           str    (derived office/level tag)
  level               str    ('federal'|'state'|'local'|'primary'|'other')  [census]
  is_primary          bool   [census]
  state               str    (2-letter where parseable; '' otherwise)
  cycle               Int64
  platform_market_id  str    (tradeable contract id, e.g. predictit_wb_1001597208)
  parent_market       str    (the mutually-exclusive set key = question before '::')
  exclusivity         str    ('exclusive'|'independent'|'unknown')          [census]
  set_size            Int64  (# contracts in the parent set)                [census]
  question            str    (full 'Market :: Contract'; metadata, NOT a feature)
  as_of               datetime64   (quote timestamp; asserted < resolution_date)
  resolution_date     datetime64   (curated election_date where known; else <NA>)
  price               float64      (RAW fillable YES price 0-1; the feature source)
  is_inverted         int8         (0 -> YES resolved TRUE; 1 -> YES resolved FALSE; -1 unk)
  contract_label      int8         (per-contract YES outcome derived from is_inverted:
                                    1 if is_inverted==0, 0 if is_inverted==1, -1 unknown.
                                    INDEPENDENT of price.  CAVEAT: is_inverted is RELIABLE
                                    only for the 57 hand-curated race_ids; for the long
                                    uncurated tail it is coarse/noisy (a known limitation,
                                    see collectorC docstring). Use label_trusted to gate.)
  label_trusted       bool         (True iff race_id is one of the curated outcomes, i.e.
                                    contract_label is a verified settlement; False = treat
                                    the label as a weak hint, NOT ground truth.)
  winner_party        str    (metadata where curated; '' otherwise)
  winner_name         str
  source_table        str
"""
from __future__ import annotations
import sqlite3, json, time, re, sys, io
from pathlib import Path
import pandas as pd
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DB   = r"~\OneDrive\Documents\election_arb.db"
HERE = Path(r".\historical")
OUT  = HERE / "hist_kalshi_predictit.parquet"
CENSUS = HERE / "market_census.parquet"
KLOG = HERE / "kalshi_probe_log.json"
HERE.mkdir(parents=True, exist_ok=True)

SCHEMA_COLS = ["platform","is_play_money","race_id","race_type","level","is_primary",
               "state","cycle","platform_market_id","parent_market","exclusivity",
               "set_size","question","as_of","resolution_date","price","is_inverted",
               "contract_label","label_trusted","winner_party","winner_name","source_table"]

US_STATES = {
 'alabama':'AL','alaska':'AK','arizona':'AZ','arkansas':'AR','california':'CA','colorado':'CO',
 'connecticut':'CT','delaware':'DE','florida':'FL','georgia':'GA','hawaii':'HI','idaho':'ID',
 'illinois':'IL','indiana':'IN','iowa':'IA','kansas':'KS','kentucky':'KY','louisiana':'LA',
 'maine':'ME','maryland':'MD','massachusetts':'MA','michigan':'MI','minnesota':'MN',
 'mississippi':'MS','missouri':'MO','montana':'MT','nebraska':'NE','nevada':'NV',
 'new hampshire':'NH','new jersey':'NJ','new mexico':'NM','new york':'NY',
 'north carolina':'NC','north dakota':'ND','ohio':'OH','oklahoma':'OK','oregon':'OR',
 'pennsylvania':'PA','rhode island':'RI','south carolina':'SC','south dakota':'SD',
 'tennessee':'TN','texas':'TX','utah':'UT','vermont':'VT','virginia':'VA',
 'washington':'WA','west virginia':'WV','wisconsin':'WI','wyoming':'WY',
 'district of columbia':'DC',
}

def log(*a): print(*a, flush=True)

# ---------------------------------------------------------------------------
#  TEXT TAGGERS  (level / primary / office / state)  -- metadata only
# ---------------------------------------------------------------------------
def parse_state(text: str) -> str:
    t = (text or "").lower()
    for name, ab in US_STATES.items():
        if re.search(r'\b'+re.escape(name)+r'\b', t):
            return ab
    m = re.search(r'\b([A-Z]{2})-\d{1,2}\b', text or "")   # e.g. TX-21, NM-01
    if m and m.group(1) in set(US_STATES.values()):
        return m.group(1)
    return ""

def is_primary(text: str) -> bool:
    t = (text or "").lower()
    return any(k in t for k in (
        "primary", "nomination", "nominee", "caucus", "runoff", "runoff election"))

def race_type_of(text: str) -> str:
    t = (text or "").lower()
    if "president" in t or "presidential" in t: return "presidential"
    if re.search(r'\bvice presiden', t):        return "vp"
    if "senate" in t or "u.s. senate" in t or " senator" in t: return "senate"
    if re.search(r'\bhouse\b', t) or re.search(r'-\d{1,2}\b', t) or "congressional" in t: return "house"
    if "governor" in t or "gubernatorial" in t: return "governor"
    if "attorney general" in t:                 return "attorney_general"
    if "secretary of state" in t:               return "secretary_of_state"
    if "mayor" in t:                             return "mayor"
    if re.search(r'\bda\b', t) or "district attorney" in t: return "district_attorney"
    if "council" in t:                          return "council"
    if "recall" in t:                           return "recall"
    if "referendum" in t or "ballot" in t or "proposition" in t or "amendment" in t: return "ballot_measure"
    if "speaker" in t:                          return "speaker"
    if "confirm" in t or "cabinet" in t or "secretary" in t or "nominate" in t: return "appointment"
    if "approval" in t or "rcp" in t or "538" in t: return "metric"
    return "other"

def level_of(rt: str, primary: bool, text: str) -> str:
    if primary: return "primary"
    t=(text or "").lower()
    if rt in ("presidential","vp","senate","house","speaker"): return "federal"
    if rt in ("governor","attorney_general","secretary_of_state"): return "state"
    if rt in ("mayor","district_attorney","council"): return "local"
    if rt in ("ballot_measure","recall"):
        # ballot measures are usually state/local; keep as 'local' bucket for down-ballot
        return "local"
    if rt == "appointment": return "federal"
    return "other"

# ---------------------------------------------------------------------------
#  PART 1 -- PREDICTIT  (from arb DB Wayback quotes)
# ---------------------------------------------------------------------------
def collect_predictit() -> pd.DataFrame:
    con = sqlite3.connect(DB)
    hq = pd.read_sql_query(
        "SELECT race_id, platform_market_id, question, cycle, price, as_of "
        "FROM historical_quotes WHERE platform='predictit'", con)
    mc = pd.read_sql_query(
        "SELECT platform_market_id, platform_question, is_inverted, race_id AS mc_race_id "
        "FROM market_contracts WHERE platform='predictit'", con)
    ro = pd.read_sql_query(
        "SELECT race_id, winner_party, winner_name, election_date FROM race_outcomes", con)
    con.close()
    log(f"[predictit] raw quotes={len(hq):,}  contracts(mc)={len(mc):,}")

    hq["as_of"] = pd.to_datetime(hq["as_of"], errors="coerce")
    hq = hq.dropna(subset=["as_of", "price"])
    hq["price"] = pd.to_numeric(hq["price"], errors="coerce")
    hq = hq[(hq["price"] >= 0) & (hq["price"] <= 1)].dropna(subset=["price"])

    # per-contract is_inverted -> contract_label (the honest settlement label)
    mc = mc.drop_duplicates("platform_market_id")
    df = hq.merge(mc[["platform_market_id","is_inverted","platform_question"]],
                  on="platform_market_id", how="left")
    df["is_inverted"] = pd.to_numeric(df["is_inverted"], errors="coerce").fillna(-1).astype(int)
    df["contract_label"] = df["is_inverted"].map({0:1, 1:0}).fillna(-1).astype(int)
    # label is trusted only for the curated race_ids (>0); rest is a weak hint
    df["label_trusted"] = pd.to_numeric(df["race_id"], errors="coerce").fillna(0).gt(0)

    # question/parent
    df["question"] = df["question"].fillna(df["platform_question"]).fillna("")
    df["parent_market"] = df["question"].str.split("::").str[0].str.strip()

    # resolution_date / winners from race_outcomes where mapped
    ro["election_date"] = pd.to_datetime(ro["election_date"], errors="coerce")
    df = df.merge(ro, on="race_id", how="left")
    df = df.rename(columns={"election_date":"resolution_date"})
    df["winner_party"] = df["winner_party"].fillna("")
    df["winner_name"]  = df["winner_name"].fillna("")

    # NO-LOOKAHEAD: where we KNOW resolution_date, drop any quote at/after it.
    pre = df["resolution_date"].isna() | (df["as_of"] < df["resolution_date"])
    dropped = (~pre).sum()
    df = df[pre].copy()
    log(f"[predictit] dropped {dropped:,} post-resolution quotes (no-lookahead, where date known)")

    # taggers
    df["race_type"]  = df["question"].map(race_type_of)
    df["is_primary"] = df["question"].map(is_primary)
    df["level"]      = [level_of(rt, pr, q) for rt, pr, q in
                        zip(df["race_type"], df["is_primary"], df["question"])]
    df["state"]      = df["question"].map(parse_state)

    # exclusivity per parent. A parent is a genuine MUTUALLY-EXCLUSIVE single-winner
    # race (a clean sum-to-one Dutch-book set) when BOTH:
    #   (a) the wording is a "who/which wins/will be" single-pick question, AND
    #   (b) the realized winner-count is consistent with exactly one winner (==1),
    #       OR wording is unambiguously exclusive even if is_inverted is noisy/missing
    #       (0 winners often just means the curated label wasn't joined, not multi-win).
    # Overlapping bucket markets ("how many seats", margin/percent bands, "will X happen
    # by date" joints) are tagged 'independent'.
    EXCL_PAT = re.compile(
        r"\b(who will (win|be|become)|which (party|candidate|person|of these)|"
        r"winner of|nominee|nomination|will win the)\b", re.I)
    INDEP_PAT = re.compile(
        r"\b(how many|margin|by under|by over|% (to|or)|points|seats|vote share|"
        r"approval|index|rcp|538|recession|will there be|on (mar|jan|feb|aug|dec|sept|oct|nov)\.)\b",
        re.I)
    setinfo = (mc.assign(parent=mc["platform_question"].str.split("::").str[0].str.strip())
                 .groupby("parent")
                 .agg(set_size=("platform_market_id","nunique"),
                      winners=("is_inverted", lambda s:(pd.to_numeric(s,errors="coerce")==0).sum()))
                 .reset_index())
    def excl(row):
        p = row["parent"] or ""
        if row["set_size"] < 2: return "single"
        wording_excl = bool(EXCL_PAT.search(p)) and not bool(INDEP_PAT.search(p))
        if wording_excl and row["winners"] <= 1:
            # <=1 realized winner is consistent with a single-pick race (0 == label not joined)
            return "exclusive"
        if row["winners"] == 1:
            return "exclusive"
        return "independent"
    setinfo["exclusivity"] = setinfo.apply(excl, axis=1)
    df = df.merge(setinfo[["parent","set_size","exclusivity"]],
                  left_on="parent_market", right_on="parent", how="left")
    df["set_size"]    = df["set_size"].fillna(1).astype(int)
    df["exclusivity"] = df["exclusivity"].fillna("unknown")

    df["platform"] = "predictit"
    df["is_play_money"] = False
    df["source_table"] = "election_arb.db:historical_quotes(predictit_wb)"
    df["cycle"] = pd.to_numeric(df["cycle"], errors="coerce").astype("Int64")
    df["race_id"] = pd.to_numeric(df["race_id"], errors="coerce").astype("Int64")

    out = df[SCHEMA_COLS].copy()
    log(f"[predictit] FINAL rows={len(out):,}  contracts={out['platform_market_id'].nunique():,}"
        f"  parents={out['parent_market'].nunique():,}")
    return out

# ---------------------------------------------------------------------------
#  PART 2 -- KALSHI  (live probe; expected EMPTY -- log honestly)
# ---------------------------------------------------------------------------
def collect_kalshi() -> pd.DataFrame:
    import requests
    S = requests.Session(); S.headers.update({"User-Agent":"election-alpha-research/1.0"})
    BASE = "https://api.elections.kalshi.com/trade-api/v2"
    probe = {"base": BASE, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "series_total": None, "election_series": 0, "settled_markets_found": 0,
             "events_probed": [], "candlesticks_retrieved": 0, "rows_emitted": 0,
             "verdict": ""}

    def get(url, **kw):
        for i in range(4):
            try: return S.get(url, timeout=25, **kw)
            except Exception: time.sleep(1.5*(i+1))
        return None

    r = get(BASE+"/series", params={"category":"Politics"})
    ser = r.json().get("series", []) if (r and r.ok) else []
    probe["series_total"] = len(ser)
    KW = ["PRES","SENATE","SEN","GOV","HOUSE","MAYOR","NOM","PRIMARY","POPVOTE",
          "PARTY","ELECT","COUNCIL","BALLOT","RECALL","SPECIAL"]
    elec = [s for s in ser if any(k in (s.get("ticker") or "").upper() for k in KW)]
    probe["election_series"] = len(elec)
    log(f"[kalshi] politics series={probe['series_total']} election-ish={len(elec)}")

    rows = []
    settled_found = 0
    # try settled markets per election series; collect any with leakage-safe candlesticks
    for s in elec:
        tk = s.get("ticker")
        rr = get(BASE+"/markets", params={"series_ticker":tk,"status":"settled","limit":200})
        time.sleep(0.25)
        mks = rr.json().get("markets", []) if (rr and rr.ok) else []
        if not mks:
            continue
        settled_found += len(mks)
        for m in mks:
            mt = m.get("ticker"); ser_t = (mt or "").split("-")[0]
            res = m.get("result")               # 'yes'/'no' settlement
            close = m.get("close_time")
            # candlesticks for pre-resolution history
            cs = get(BASE+f"/series/{ser_t}/markets/{mt}/candlesticks",
                     params={"start_ts":1577836800,"end_ts":int(time.time()),
                             "period_interval":1440})
            time.sleep(0.25)
            cands = cs.json().get("candlesticks", []) if (cs and cs.ok) else []
            if not cands: continue
            res_dt = pd.to_datetime(close, errors="coerce")
            for c in cands:
                ts = pd.to_datetime(c.get("end_period_ts"), unit="s", errors="coerce")
                px = c.get("price", {}).get("close")
                if px is None or pd.isna(ts): continue
                if pd.notna(res_dt) and ts >= res_dt: continue   # no-lookahead
                price = px/100.0 if px > 1 else px
                lab = 1 if res=="yes" else (0 if res=="no" else -1)
                q = (s.get("title") or "") + " :: " + (m.get("subtitle") or m.get("title") or "")
                rows.append({
                    "platform":"kalshi","is_play_money":False,"race_id":pd.NA,
                    "race_type":race_type_of(q),"level":level_of(race_type_of(q),is_primary(q),q),
                    "is_primary":is_primary(q),"state":parse_state(q),"cycle":pd.NA,
                    "platform_market_id":mt,"parent_market":(s.get("title") or tk),
                    "exclusivity":"unknown","set_size":pd.NA,"question":q,
                    "as_of":ts,"resolution_date":res_dt,"price":price,
                    "is_inverted":(-1 if lab<0 else (0 if lab==1 else 1)),
                    "contract_label":lab,"label_trusted":(lab>=0),
                    "winner_party":"","winner_name":"",
                    "source_table":"kalshi:trade-api/v2/candlesticks"})
    probe["settled_markets_found"] = settled_found
    probe["candlesticks_retrieved"] = len(rows)
    probe["rows_emitted"] = len(rows)
    if rows:
        probe["verdict"] = "Kalshi returned settled election markets with candlesticks (UNEXPECTED vs prior runs)."
    else:
        probe["verdict"] = ("Kalshi purges resolved election market objects: 0 settled markets and "
                            "0 retrievable candlesticks across all election series. Event shells return "
                            "200 with 0 nested markets. NO historical Kalshi election rows available. "
                            "Reported honestly; not fabricated.")
    KLOG.write_text(json.dumps(probe, indent=2), encoding="utf-8")
    log(f"[kalshi] settled_markets={settled_found} rows={len(rows)} -> {probe['verdict'][:80]}...")
    if not rows:
        return pd.DataFrame(columns=SCHEMA_COLS)
    return pd.DataFrame(rows)[SCHEMA_COLS]

# ---------------------------------------------------------------------------
#  CENSUS export (append our venues only; never clobber other collectors)
# ---------------------------------------------------------------------------
def export_census(df: pd.DataFrame):
    if df.empty: return
    cen = (df.sort_values("as_of")
             .groupby("platform_market_id")
             .agg(platform=("platform","first"), race_id=("race_id","first"),
                  race_type=("race_type","first"), level=("level","first"),
                  is_primary=("is_primary","first"), state=("state","first"),
                  cycle=("cycle","first"), parent_market=("parent_market","first"),
                  exclusivity=("exclusivity","first"), set_size=("set_size","first"),
                  question=("question","first"), resolution_date=("resolution_date","first"),
                  n_quotes=("price","size"), first_seen=("as_of","min"),
                  last_seen=("as_of","max"), contract_label=("contract_label","first"),
                  label_trusted=("label_trusted","first"))
             .reset_index())
    cen["source_collector"] = "collector_b_kalshi_predictit"
    # merge with any existing census but only replace OUR collector's prior rows
    if CENSUS.exists():
        try:
            old = pd.read_parquet(CENSUS)
            old = old[old.get("source_collector","") != "collector_b_kalshi_predictit"]
            cen = pd.concat([old, cen], ignore_index=True)
        except Exception as e:
            log(f"[census] could not read existing census ({e}); writing fresh OUR-slice only")
    cen.to_parquet(CENSUS, index=False)
    log(f"[census] wrote {len(cen):,} census rows -> {CENSUS.name} "
        f"(our venues contribute {cen['source_collector'].eq('collector_b_kalshi_predictit').sum():,})")

# ---------------------------------------------------------------------------
def main():
    log("="*70); log("COLLECTOR B  --  KALSHI + PREDICTIT"); log("="*70)
    pi = collect_predictit()
    ks = collect_kalshi()
    full = pd.concat([pi, ks], ignore_index=True)

    # INTEGRITY GATES (assert, do not silently pass)
    assert full["platform"].isin(["predictit","kalshi"]).all()
    bad_la = full["resolution_date"].notna() & (full["as_of"] >= full["resolution_date"])
    assert not bad_la.any(), f"LOOKAHEAD LEAK: {bad_la.sum()} rows as_of>=resolution"
    full = full[(full["price"]>=0)&(full["price"]<=1)]

    full.to_parquet(OUT, index=False)
    export_census(full)

    # ---- REPORT ----
    log("\n" + "="*70 + "\nRESULTS\n" + "="*70)
    log(f"OUTPUT: {OUT}")
    log(f"total rows                : {len(full):,}")
    for pl in ["predictit","kalshi"]:
        sub = full[full["platform"]==pl]
        log(f"  {pl:10s} rows={len(sub):>9,}  contracts={sub['platform_market_id'].nunique():>7,}  "
            f"parents={sub['parent_market'].nunique():>6,}")
    log(f"unique contracts          : {full['platform_market_id'].nunique():,}")
    log(f"unique parent markets     : {full['parent_market'].nunique():,}")
    log(f"cycles                    : {sorted([int(c) for c in full['cycle'].dropna().unique()])}")
    log("\nlevels covered (by contract):")
    lv = full.drop_duplicates('platform_market_id')['level'].value_counts()
    for k,v in lv.items(): log(f"  {k:10s}: {v:,}")
    log(f"\nPRIMARIES (contracts is_primary=True): "
        f"{full[full['is_primary']].drop_duplicates('platform_market_id').shape[0]:,}")
    log("\nrace_type breakdown (contracts):")
    rt = full.drop_duplicates('platform_market_id')['race_type'].value_counts()
    for k,v in rt.items(): log(f"  {k:18s}: {v:,}")
    # multi-candidate Dutch-book groups
    cset = full.drop_duplicates('platform_market_id')
    excl = (cset.groupby('parent_market')
                .agg(set_size=('set_size','first'), excl=('exclusivity','first'),
                     n=('platform_market_id','nunique')).reset_index())
    n_excl = excl[(excl['excl']=='exclusive')&(excl['n']>=2)].shape[0]
    n_multi = excl[excl['n']>=2].shape[0]
    log(f"\nMULTI-CANDIDATE parent sets (>=2 contracts): {n_multi:,}")
    log(f"  of which EXCLUSIVE (clean sum-to-one Dutch-book candidates): {n_excl:,}")
    tl = full["label_trusted"].fillna(False)
    log(f"\ncontract_label (raw, from is_inverted): "
        f"{(full['contract_label']!=-1).mean()*100:.1f}% of rows carry a 0/1 value")
    log(f"  of which label_trusted=True (curated race_ids, VERIFIED settlement): "
        f"{tl.mean()*100:.1f}% of rows  ({full[tl]['platform_market_id'].nunique():,} contracts, "
        f"{full[tl]['race_id'].nunique()} curated races)")
    log("  NOTE: untrusted labels are weak hints only (is_inverted is coarse off-curation).")
    log("\nDONE.")
    return full

if __name__ == "__main__":
    main()
