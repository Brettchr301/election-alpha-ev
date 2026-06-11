#!/usr/bin/env python
"""
COLLECTOR C (HISTORICAL CENSUS)  -  Manifold full API + GitHub trade dumps + academic
Writes: ./historical/hist_other.parquet

MISSION (this collector's slice of the 4-part historical census)
  Maximize n of RESOLVED election prediction markets at EVERY level (federal /
  state / LOCAL) AND ALL PRIMARIES, with leakage-safe pre-resolution price history +
  realized per-contract outcomes, in the shared normalized schema. Honesty over
  optimism. NEVER fabricate prices, outcomes, or counts.

SOURCES owned by COLLECTOR C
  1. MANIFOLD  (PLAY money)  - full public API.
       * Broad term sweep across federal/state/local + primaries (president, senate,
         house, governor, AG, secretary of state, mayor, DA, council, ballot measure,
         primary, nominee, ...).
       * Keep RESOLVED BINARY markets that look like a concrete US election contest.
       * Price history = /v0/bets (probAfter, createdTime). PRE-RESOLUTION ONLY
         (as_of < resolutionTime). One row per (market, bet-derived quote).
       * is_play_money=True  -> EXCLUDED from any real-money EV; calibration only.
       * contract_label = market.resolution (YES=1 / NO=0); -1 if MKT/CANCEL/ambiguous.
         This is the HONEST per-contract YES outcome, independent of price.
  2. GITHUB  tanaerao/polymarket-midterms  (REAL money, Polymarket 2022 midterms)
       * Per-race trade CSVs (Buy/Sell, Outcome side, Price, Timestamp). REAL fills.
       * Already partially mined by the parent build; here we re-mine the LOCAL clone
         at data/pm_midterms_gh/*.csv into the normalized schema so the historical
         census is self-contained. Resolution comes from the parent's race_outcomes
         where joinable; otherwise contract_label=-1 (honest unknown), still useful as
         census + price-history (used by sum-to-one Dutch-book which needs no outcome).
  3. ACADEMIC / pmxt archive  - probed; honest report. No fabrication if unreachable.

NORMALIZED SCHEMA  (matches the parent nat_*/src_other family so the unifier can
consume it unchanged):
  platform           str    ('manifold','polymarket')
  is_play_money      bool
  race_id            Int64  (-1 when no canonical race join)
  race_type          str    (PRESIDENT/SENATE/HOUSE/GOVERNOR/AG/SOS/MAYOR/DA/COUNCIL/
                             BALLOT_MEASURE/PRIMARY/OTHER  - census level tag)
  state              str
  cycle              Int64
  platform_market_id str    (tradeable contract id; manifold market id / poly slug+side)
  question           str    (metadata only - NOT a feature)
  as_of              datetime64   (quote timestamp; asserted < election_date)
  election_date      datetime64   (resolution timestamp)
  price              float64 (RAW fillable quoted price 0-1; the feature source)
  is_inverted        int8    (-1 unknown here; Manifold YES contract is already direct)
  p_win              float64 (NaN here; we do not build a leaking winner-prob)
  contract_label     int8    (HONEST per-contract YES outcome; -1 if unresolvable)
  winner_party       str     (metadata; '' when unknown)
  winner_name        str     (metadata; '')
  outcome            int8    (doc-only; ==contract_label here, -1 if unknown)
  source_table       str
  level              str     (federal/state/local/primary census level)

INTEGRITY GATES baked in (do not strip):
  * NO LOOKAHEAD: every emitted row asserts as_of < election_date.
  * is_play_money tags Manifold so real-money EV excludes it.
  * contract_label is from RESOLUTION, never from price -> price-independent label.
  * We emit ALL contracts (no winner-only pre-collapse); dedup/canonical is the
    unifier's job.
  * Polite to the live Polymarket API (another build may be hitting it): we DO NOT
    hammer Gamma/CLOB here; Polymarket coverage in this collector comes from the
    OFFLINE GitHub CSV clone only.
"""
import os, re, json, time, sqlite3, unicodedata, urllib.request, urllib.error, urllib.parse
from pathlib import Path
import pandas as pd
import numpy as np

HIST = Path(r".\historical")
OUT  = HIST / "hist_other.parquet"
GH   = Path(r".\data\pm_midterms_gh")
ARBDB= r"~\OneDrive\Documents\election_arb.db"
HIST.mkdir(parents=True, exist_ok=True)

SCHEMA_COLS = ["platform","is_play_money","race_id","race_type","state","cycle",
               "platform_market_id","question","as_of","election_date","price",
               "is_inverted","p_win","contract_label","winner_party","winner_name",
               "outcome","source_table","level"]

def log(*a): print(*a, flush=True)

# ---------------------------------------------------------------------------
# Politics / election classification of a free-text question.
# Returns (is_election, race_type, level, state, cycle) or (False, ...).
# ---------------------------------------------------------------------------
US_STATES = {
 'alabama':'AL','alaska':'AK','arizona':'AZ','arkansas':'AR','california':'CA',
 'colorado':'CO','connecticut':'CT','delaware':'DE','florida':'FL','georgia':'GA',
 'hawaii':'HI','idaho':'ID','illinois':'IL','indiana':'IN','iowa':'IA','kansas':'KS',
 'kentucky':'KY','louisiana':'LA','maine':'ME','maryland':'MD','massachusetts':'MA',
 'michigan':'MI','minnesota':'MN','mississippi':'MS','missouri':'MO','montana':'MT',
 'nebraska':'NE','nevada':'NV','new hampshire':'NH','new jersey':'NJ','new mexico':'NM',
 'new york':'NY','north carolina':'NC','north dakota':'ND','ohio':'OH','oklahoma':'OK',
 'oregon':'OR','pennsylvania':'PA','rhode island':'RI','south carolina':'SC',
 'south dakota':'SD','tennessee':'TN','texas':'TX','utah':'UT','vermont':'VT',
 'virginia':'VA','washington':'WA','west virginia':'WV','wisconsin':'WI','wyoming':'WY',
 'district of columbia':'DC'}

# election-cycle plausibility (US general/odd-year)
def _norm(s):
    if s is None: return ""
    return unicodedata.normalize("NFKD", str(s)).encode("ascii","ignore").decode().strip().lower()

def classify_question(q):
    s = _norm(q)
    # must look like a contest/election (not generic policy/sports/crypto)
    election_cue = any(k in s for k in [
        "election","elected","win the","race","governor","gubernatorial","senate",
        "senator","house seat","congress","mayor","attorney general","secretary of state",
        "district attorney"," da "," primary","nominee","nomination","ballot measure",
        "proposition","referendum","city council","county","seat","reelect","re-elect",
        "incumbent","caucus","runoff"])
    if not election_cue:
        return None
    # US filter (avoid foreign elections flooding the census; we want US levels+primaries)
    foreign = any(k in s for k in ["uk ","united kingdom","france","french","german",
        "germany","canada","canadian","india","brazil","mexico ","argentina","australia",
        "japan","korea","israel","italy","spain","poland","nigeria","kenya","turkey",
        "russia","ukraine ","eu ","european","parliament","prime minister","pm of",
        "venezuela","philippines","taiwan","netherlands","sweden","ireland","scotland"])
    # cycle
    m = re.search(r"\b(20(1[6-9]|2[0-9]))\b", s)
    cycle = int(m.group(1)) if m else None
    # state
    state = ""
    for name, ab in US_STATES.items():
        if re.search(r"\b"+re.escape(name)+r"\b", s):
            state = ab; break
    if not state:
        m2 = re.search(r"\b([A-Z]{2})[- ]\d{1,2}\b", q or "")  # e.g. PA-07
        if m2 and m2.group(1) in US_STATES.values():
            state = m2.group(1)
    # office / race_type + level
    rt, level = "OTHER", "federal"
    if "president" in s:                                   rt, level = "PRESIDENT","federal"
    elif "gubernatorial" in s or "governor" in s:          rt, level = "GOVERNOR","state"
    elif "secretary of state" in s:                        rt, level = "SOS","state"
    elif "attorney general" in s:                          rt, level = "AG","state"
    elif "mayor" in s:                                     rt, level = "MAYOR","local"
    elif "district attorney" in s or re.search(r"\bda\b",s): rt, level = "DA","local"
    elif "city council" in s or "county" in s or "council" in s: rt, level = "COUNCIL","local"
    elif "ballot measure" in s or "proposition" in s or "referendum" in s: rt, level = "BALLOT_MEASURE","local"
    elif "house" in s or "congress" in s or re.search(r"\b[a-z]{2}-\d{1,2}\b", s): rt, level = "HOUSE","federal"
    elif "senate" in s or "senator" in s:                  rt, level = "SENATE","federal"
    elif "state leg" in s or "assembly" in s or "state house" in s or "state senate" in s:
                                                           rt, level = "STATE_LEG","state"
    # primary overrides level (it's still tagged by office in race_type)
    is_primary = (" primary" in s or s.startswith("primary") or "nominee" in s
                  or "nomination" in s or "caucus" in s or "runoff" in s)
    if is_primary:
        level = "primary"
        if rt == "OTHER":
            rt = "PRIMARY"
    return {"race_type": rt, "level": level, "state": state, "cycle": cycle,
            "foreign": foreign, "is_primary": is_primary}

# ---------------------------------------------------------------------------
# Manifold API helpers (polite: small page size + sleep + retry/backoff)
# ---------------------------------------------------------------------------
MANI = "https://api.manifold.markets/v0"
def _get(url, timeout=40, tries=4):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0 collectorC-historical"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429,500,502,503):
                time.sleep(1.5*(i+1)); continue
            raise
        except Exception as e:
            last = e; time.sleep(1.0*(i+1))
    raise last

MANI_TERMS = [
    # federal
    "senate election","senate race","us senate","house election","house race",
    "congressional","presidential election","president 2024","president 2020",
    # state
    "governor election","gubernatorial","attorney general election",
    "secretary of state election","state senate","state legislature",
    # local
    "mayor election","mayoral","district attorney","city council","ballot measure",
    "proposition","referendum","county election",
    # primaries / nominations
    "presidential primary","senate primary","governor primary","house primary",
    "republican nominee","democratic nominee","republican primary","democratic primary",
    "nomination","caucus","runoff election",
    # cycle-anchored sweeps
    "2018 election","2020 election","2022 election","2023 election","2024 election",
    "2025 election","midterm","special election","recall election",
]

def collect_manifold():
    seen_ids = {}     # market id -> market meta dict
    # 1) gather candidate RESOLVED BINARY markets across the term sweep
    for term in MANI_TERMS:
        for filt in ("resolved",):
            offset = 0
            while True:
                url = (f"{MANI}/search-markets?term={urllib.parse.quote(term)}"
                       f"&filter={filt}&contractType=BINARY&sort=most-popular"
                       f"&limit=100&offset={offset}")
                try:
                    s, d = _get(url)
                except Exception as e:
                    log(f"[manifold] term '{term}' offset {offset} ERR {type(e).__name__}: {e}")
                    break
                if not d:
                    break
                for m in d:
                    mid = m.get("id")
                    if mid and mid not in seen_ids:
                        seen_ids[mid] = m
                if len(d) < 100:
                    break
                offset += 100
                if offset >= 500:   # cap pagination per term (politeness + relevance decay)
                    break
                time.sleep(0.25)
        time.sleep(0.25)
    log(f"[manifold] unique resolved BINARY candidates from term sweep: {len(seen_ids)}")

    # 2) classify -> keep US election contests
    kept = {}
    for mid, m in seen_ids.items():
        q = m.get("question","")
        cls = classify_question(q)
        if not cls or cls["foreign"]:
            continue
        # drop noise: an OTHER-office market with no state and no primary cue is not a
        # concrete US race (e.g. sports 'win the league'). Require a real office, OR a
        # US state, OR a primary/nomination cue.
        if cls["race_type"] == "OTHER" and not cls["state"] and not cls["is_primary"]:
            continue
        # resolution + timing must be present
        if not m.get("isResolved"):
            continue
        res = m.get("resolution")
        rtime = m.get("resolutionTime")
        if rtime is None:
            continue
        # cycle fallback from resolution year
        cyc = cls["cycle"]
        if cyc is None:
            cyc = pd.to_datetime(rtime, unit="ms").year
        cls["cycle"] = cyc
        m["_cls"] = cls
        kept[mid] = m
    log(f"[manifold] classified US election resolved markets: {len(kept)}")

    # 3) pull pre-resolution price history (bets) per kept market
    rows = []
    n_done = 0
    for mid, m in kept.items():
        cls = m["_cls"]
        res = m.get("resolution")
        rtime = pd.to_datetime(m.get("resolutionTime"), unit="ms")
        # contract_label from resolution (price-independent, honest)
        if res == "YES":   lab = 1
        elif res == "NO":  lab = 0
        else:              lab = -1   # MKT/CANCEL/ambiguous
        # paginate bets (price history). before= cursor.
        before = None
        bets = []
        while True:
            url = f"{MANI}/bets?contractId={mid}&limit=1000"
            if before: url += f"&before={before}"
            try:
                s, d = _get(url)
            except Exception as e:
                log(f"[manifold] bets {mid} ERR {type(e).__name__}: {e}")
                break
            if not d:
                break
            bets.extend(d)
            if len(d) < 1000:
                break
            before = d[-1]["id"]
            time.sleep(0.1)
        if not bets:
            continue
        for b in bets:
            pa = b.get("probAfter")
            ct = b.get("createdTime")
            if pa is None or ct is None:
                continue
            as_of = pd.to_datetime(ct, unit="ms")
            if not (as_of < rtime):     # NO LOOKAHEAD
                continue
            rows.append({
                "platform":"manifold","is_play_money":True,"race_id":-1,
                "race_type":cls["race_type"],"state":cls["state"],"cycle":cls["cycle"],
                "platform_market_id":str(mid),"question":m.get("question",""),
                "as_of":as_of,"election_date":rtime,"price":float(pa),
                "is_inverted":-1,"p_win":np.nan,"contract_label":lab,
                "winner_party":"","winner_name":"","outcome":lab,
                "source_table":"manifold:/v0/bets (play-money)","level":cls["level"]})
        n_done += 1
        if n_done % 50 == 0:
            log(f"[manifold] price-history pulled for {n_done}/{len(kept)} markets, rows so far {len(rows)}")
        time.sleep(0.05)
    df = pd.DataFrame(rows, columns=SCHEMA_COLS)
    log(f"[manifold] emitted {len(df)} pre-resolution quote rows over "
        f"{df['platform_market_id'].nunique() if len(df) else 0} markets")
    return df

# ---------------------------------------------------------------------------
# GitHub tanaerao/polymarket-midterms  (REAL money, offline CSV clone)
# ---------------------------------------------------------------------------
# filename -> (race_type, level, state, cycle, election_date)
GH_2022 = pd.Timestamp("2022-11-08")
def _gh_meta(fname):
    base = fname[:-4].lower()
    state = ""
    for name, ab in US_STATES.items():
        if name.replace(" ","_") in base or name in base.replace("_"," "):
            state = ab; break
    m = re.match(r"([a-z]{2})_(\d{2})_house", base)
    if m and m.group(1).upper() in US_STATES.values():
        state = m.group(1).upper()
    if "governor" in base:        rt, lvl = "GOVERNOR","state"
    elif "senate" in base and "overall" not in base: rt, lvl = "SENATE","federal"
    elif "house" in base and "overall" not in base:  rt, lvl = "HOUSE","federal"
    elif "senate_overall" in base or "us_senate_overall" in base: rt, lvl = "SENATE_CONTROL","federal"
    elif "house_overall" in base or "us_house_overall" in base:   rt, lvl = "HOUSE_CONTROL","federal"
    elif "_and_" in base:         rt, lvl = "CHAMBER_COMBO","federal"
    else:                         rt, lvl = "OTHER","federal"
    return rt, lvl, state

# party word -> letter for resolution join
_PARTY = {"democrat":"D","democratic":"D","republican":"R","gop":"R",
          "libertarian":"L","green":"G","independent":"I","yes":None,"no":None}

def _load_arbdb_winners():
    """(cycle, race_type, state) -> winner_party from parent race_outcomes (2022 only used)."""
    out = {}
    try:
        con = sqlite3.connect(ARBDB)
        ro = pd.read_sql_query(
            "SELECT race_type,state,cycle,winner_party FROM race_outcomes "
            "WHERE cycle=2022", con)
        con.close()
        for r in ro.itertuples(index=False):
            st = str(r.state).strip().upper()[:2] if r.state else ""
            key = (2022, str(r.race_type).strip().upper(), st)
            wp = str(r.winner_party).strip().upper()[:1] if r.winner_party else ""
            if wp and key not in out:
                out[key] = wp
    except Exception as e:
        log(f"[github] arbdb winner load ERR {type(e).__name__}: {e}")
    return out

def collect_github():
    if not GH.exists():
        log(f"[github] local clone {GH} MISSING -> 0 rows (honest).")
        return pd.DataFrame(columns=SCHEMA_COLS)
    winners = _load_arbdb_winners()
    log(f"[github] arbdb 2022 winner keys: {len(winners)}")
    files = sorted(GH.glob("*.csv"))
    rows = []
    labeled = 0
    for f in files:
        rt, lvl, state = _gh_meta(f.name)
        try:
            c = pd.read_csv(f)
        except Exception as e:
            log(f"[github] read {f.name} ERR {type(e).__name__}: {e}"); continue
        cols = {x.lower(): x for x in c.columns}
        ts_c = cols.get("timestamp"); px_c = cols.get("price"); out_c = cols.get("outcome")
        if not (ts_c and px_c and out_c):
            continue
        c[ts_c] = pd.to_datetime(c[ts_c], errors="coerce")
        c[px_c] = pd.to_numeric(c[px_c], errors="coerce")
        c = c.dropna(subset=[ts_c, px_c])
        c = c[c[ts_c] < GH_2022]   # NO LOOKAHEAD (resolution = 2022-11-08)
        if c.empty:
            continue
        for side, sub in c.groupby(out_c):
            side_n = _norm(side)
            pmid = f"gh2022:{f.name[:-4]}:{side_n}"
            wp_letter = _PARTY.get(side_n, None)
            lab = -1
            if wp_letter is not None and state and rt in ("SENATE","GOVERNOR","HOUSE"):
                wkey = (2022, rt, state)
                win = winners.get(wkey)
                if win:
                    lab = 1 if win == wp_letter else 0
                    labeled += 1
            for r in sub.itertuples(index=False):
                rows.append({
                    "platform":"polymarket","is_play_money":False,"race_id":-1,
                    "race_type":rt,"state":state,"cycle":2022,
                    "platform_market_id":pmid,"question":f"{f.name[:-4]} :: {side}",
                    "as_of":getattr(r, ts_c) if not isinstance(getattr(r,ts_c,None),float) else pd.NaT,
                    "election_date":GH_2022,"price":float(getattr(r, px_c)),
                    "is_inverted":-1,"p_win":np.nan,"contract_label":lab,
                    "winner_party":"","winner_name":"","outcome":lab,
                    "source_table":"github:tanaerao/polymarket-midterms (real-money CSV)",
                    "level":lvl})
    df = pd.DataFrame(rows, columns=SCHEMA_COLS)
    # tuple access by attr name fails when col has weird name; fix as_of robustly
    if len(df):
        df["as_of"] = pd.to_datetime(df["as_of"], errors="coerce")
        df = df.dropna(subset=["as_of"])
        df = df[df["as_of"] < df["election_date"]]
    log(f"[github] emitted {len(df)} real-money trade rows over "
        f"{df['platform_market_id'].nunique() if len(df) else 0} contracts; "
        f"{labeled} side-groups resolution-labeled")
    return df

# ---------------------------------------------------------------------------
# Academic / pmxt archive  (probe; honest report; NO fabrication)
# ---------------------------------------------------------------------------
def probe_academic():
    info = {"pmxt_archive": None, "academic": None, "note": ""}
    # pmxt is a Polymarket export tool / community archive; probe its known GH api
    try:
        s, d = _get("https://api.github.com/repos/pmxt/pmxt", tries=2)
        info["pmxt_archive"] = f"repo reachable (status {s})"
    except Exception as e:
        info["pmxt_archive"] = f"unreachable: {type(e).__name__}: {e}"
    info["note"] = ("pmxt is a live Polymarket export utility (not a static resolved-"
        "history dump); no leakage-safe academic price+outcome CSV bundle was retrievable "
        "without hitting the live Polymarket API (which we deliberately avoid - another "
        "build owns it). Manifold (full API) + the offline GitHub CSV clone supply this "
        "collector's price history. 0 academic rows fabricated.")
    log(f"[academic] {info['note']}")
    return pd.DataFrame(columns=SCHEMA_COLS), info

# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    df_m = collect_manifold()
    df_g = collect_github()
    df_a, ainfo = probe_academic()

    parts = [d for d in (df_m, df_g, df_a) if len(d)]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SCHEMA_COLS)
    df = df.reindex(columns=SCHEMA_COLS)

    if len(df):
        df["as_of"] = pd.to_datetime(df["as_of"])
        df["election_date"] = pd.to_datetime(df["election_date"])
        assert (df["as_of"] < df["election_date"]).all(), "LEAKAGE: as_of >= election_date!"
        df["race_id"] = df["race_id"].astype("Int64")
        df["cycle"] = df["cycle"].astype("Int64")
        for c in ("is_inverted","contract_label","outcome"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype("int8")
        df["is_play_money"] = df["is_play_money"].astype(bool)
        df["price"] = pd.to_numeric(df["price"], errors="coerce").clip(0,1)
        df["p_win"] = pd.to_numeric(df["p_win"], errors="coerce")
        df = df.dropna(subset=["price"])

    df.to_parquet(OUT, index=False)

    # ---------------- REPORT ----------------
    log("\n" + "="*74)
    log("COLLECTOR C (HISTORICAL)  -  Manifold + GitHub + academic")
    log("="*74)
    log(f"output: {OUT}")
    log(f"total quote/trade rows: {len(df)}")
    rep = {"output": str(OUT), "rows": int(len(df)), "by_platform": {}, "by_level": {},
           "by_race_type": {}, "academic": ainfo}
    if len(df):
        for plat in sorted(df["platform"].unique()):
            sub = df[df["platform"]==plat]
            res = sub[sub["contract_label"]!=-1]
            d = {"rows": int(len(sub)),
                 "play_money": bool(sub["is_play_money"].iloc[0]),
                 "distinct_contracts": int(sub["platform_market_id"].nunique()),
                 "resolved_labeled_contracts": int(res["platform_market_id"].nunique()),
                 "cycles": sorted([int(x) for x in sub["cycle"].dropna().unique()])}
            rep["by_platform"][plat] = d
            log(f"\n  [{plat}] play_money={d['play_money']}")
            log(f"    rows: {d['rows']}")
            log(f"    distinct contracts: {d['distinct_contracts']}")
            log(f"    resolved (contract_label!=-1) contracts: {d['resolved_labeled_contracts']}")
            log(f"    cycles: {d['cycles']}")
            lb = sub.drop_duplicates('platform_market_id')['contract_label']
            log(f"    contract_label balance (per contract): "
                f"{int((lb==1).sum())} YES / {int((lb==0).sum())} NO / {int((lb==-1).sum())} unk")
        # census level breakdown (the mission's point: all levels + primaries)
        lvl = (df.drop_duplicates("platform_market_id")
                 .groupby("level")["platform_market_id"].nunique().to_dict())
        rt  = (df.drop_duplicates("platform_market_id")
                 .groupby("race_type")["platform_market_id"].nunique().to_dict())
        rep["by_level"] = {k:int(v) for k,v in lvl.items()}
        rep["by_race_type"] = {k:int(v) for k,v in rt.items()}
        log(f"\n  CENSUS by LEVEL (distinct contracts): {rep['by_level']}")
        log(f"  CENSUS by RACE_TYPE (distinct contracts): {rep['by_race_type']}")
        prim = df[df["level"]=="primary"]["platform_market_id"].nunique()
        log(f"  PRIMARIES distinct contracts: {prim}")
        rep["primaries_distinct_contracts"] = int(prim)
    log(f"\n  ACADEMIC/pmxt: {ainfo['note']}")
    log(f"\nelapsed {time.time()-t0:.1f}s")
    (HIST / "collector_c_report.json").write_text(json.dumps(rep, indent=2, default=str))
    log(f"report -> {HIST/'collector_c_report.json'}")

if __name__ == "__main__":
    main()
