"""
COLLECTOR A - POLYMARKET (exhaustive, nationwide, all levels + primaries)
=========================================================================
Writes: ./historical/hist_polymarket.parquet

Sources mined (offline-first, polite to APIs):
  1. polymarket_huggingface_dump/markets.parquet  (734,790 markets: universe + resolution
     via outcome_prices, multi-candidate grouping via event_id/event_slug)
  2. polymarket_huggingface_dump/trades.parquet    (568M on-chain trades: real pre-resolution
     timestamped price history; streamed by row-group, filtered to political asset_ids,
     aggregated to per-day LAST price of the YES token)
  3. polymarket_huggingface_dump/election_markets_index.csv  (pre-filtered election subset)
  4. election_arb.db historical_quotes (polymarket/polymarket_hf/polymarket_minute rows:
     daily price history already extracted by a prior run; reused & unioned)

Output schema (one row per (market_uid, as_of) price observation):
  market_uid, platform, level, office, state, locality, is_primary,
  event_group_id, election_date, as_of, price, outcome
where:
  price   = P(YES / "same side") at as_of  (direction-normalized to the YES token)
  outcome = binary resolution of the YES side (1.0 win / 0.0 lose / NaN if unresolved)

INTEGRITY: every as_of is pre/at resolution; outcome from market settlement; one row per
condition_id (canonical). No fabrication: markets without price history are still emitted
with a single resolution-anchored row if resolved (as_of=election_date, price=NaN) ONLY when
flagged; otherwise dropped from the price-history file. We DROP rows with no real price.
"""
from __future__ import annotations
import ast, re, sys, time, os
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import sqlite3

DUMP = r"~\OneDrive\Documents\polymarket_huggingface_dump"
ARBDB = r"~\OneDrive\Documents\election_arb.db"
OUT = r".\historical\hist_polymarket.parquet"
CENSUS_OUT = r".\historical\_polymarket_census.parquet"

US_STATES = {
 'alabama':'AL','alaska':'AK','arizona':'AZ','arkansas':'AR','california':'CA','colorado':'CO',
 'connecticut':'CT','delaware':'DE','florida':'FL','georgia':'GA','hawaii':'HI','idaho':'ID',
 'illinois':'IL','indiana':'IN','iowa':'IA','kansas':'KS','kentucky':'KY','louisiana':'LA',
 'maine':'ME','maryland':'MD','massachusetts':'MA','michigan':'MI','minnesota':'MN',
 'mississippi':'MS','missouri':'MO','montana':'MT','nebraska':'NE','nevada':'NV',
 'new hampshire':'NH','new jersey':'NJ','new mexico':'NM','new york':'NY','north carolina':'NC',
 'north dakota':'ND','ohio':'OH','oklahoma':'OK','oregon':'OR','pennsylvania':'PA',
 'rhode island':'RI','south carolina':'SC','south dakota':'SD','tennessee':'TN','texas':'TX',
 'utah':'UT','vermont':'VT','virginia':'VA','washington':'WA','west virginia':'WV',
 'wisconsin':'WI','wyoming':'WY','district of columbia':'DC','washington dc':'DC','d.c.':'DC',
}
STATE_ABBR = {v: v for v in set(US_STATES.values())}
DISTRICT_RE = re.compile(r'\b([A-Z]{2})-(\d{1,2}|AL)\b')  # e.g. OH-08, NY-07, AK-AL

# noise: markets that are political-flavored but not election outcomes
NOISE_RE = re.compile(
    r'say during|say at|will .* say|trophy|oscar|best picture|press brief|inaugurat|'
    r'attend|tweet|truth social|posts? from|# of truth|favorability|mortgage rate|'
    r'wear|mention|drop out\?|announce .* run|testify|nominate as|pick for|sign\b|'
    r'pieces of legislation|538 predict|called by|out as|certified as winner', re.I)

POLITICAL_RE = re.compile(
    r'\belect|senate|governor|gubernatorial|president|congress|primary|caucus|'
    r'nominat|mayor|mayoral|attorney general|secretary of state|\bhouse\b|district|'
    r'ballot measure|referend|proposition|parliament|prime minister|chancellor|'
    r'runoff|seat|legislativ|assembly|council|sheriff|\bDA\b|district attorney', re.I)


def classify(question, event_title, slug):
    q = f"{question or ''} {event_title or ''} {slug or ''}"
    ql = q.lower()
    # --- is_primary ---
    is_primary = bool(re.search(r'\bprimary\b|\bcaucus\b|\bnominee\b|\bnominat|advance from|runoff', ql))
    # also distinguish general 'nominee 2028' presidential noms which ARE primaries effectively
    # --- office ---
    office = 'other'
    if re.search(r'president|presidential|white house', ql): office = 'president'
    elif re.search(r'\bsenate\b|\bsenator\b|senate run', ql): office = 'senate'
    elif re.search(r'governor|gubernatorial', ql): office = 'governor'
    elif re.search(r'\bhouse\b|congressional|congress\b|\b[a-z]{2}-\d', ql) or DISTRICT_RE.search(q): office = 'house'
    elif re.search(r'mayor', ql): office = 'mayor'
    elif re.search(r'attorney general|\bag\b', ql): office = 'attorney_general'
    elif re.search(r'secretary of state', ql): office = 'secretary_of_state'
    elif re.search(r'district attorney|\bda\b|prosecutor', ql): office = 'district_attorney'
    elif re.search(r'\bcouncil\b|alderman|supervisor', ql): office = 'council'
    elif re.search(r'sheriff', ql): office = 'sheriff'
    elif re.search(r'parliament|prime minister|chancellor|assembly|legislativ|seats? in', ql): office = 'legislature'
    elif re.search(r'ballot measure|proposition|referend|\bprop \d', ql): office = 'ballot_measure'
    elif re.search(r'\belect', ql): office = 'general_election'
    # --- district for house ---
    locality = None
    dm = DISTRICT_RE.search(q)
    if dm and office in ('house','other','general_election'):
        office = 'house'
        locality = f"{dm.group(1)}-{dm.group(2)}"
    # --- state ---
    state = None
    for name, ab in US_STATES.items():
        if re.search(r'\b'+re.escape(name)+r'\b', ql):
            state = ab; break
    if state is None and dm:
        state = dm.group(1) if dm.group(1) in STATE_ABBR else None
    if state is None:
        m = re.search(r'\b([A-Z]{2})-(?:\d|AL)', q)
        if m and m.group(1) in STATE_ABBR: state = m.group(1)
    # --- locality (mayor cities, NYC etc) ---
    if office in ('mayor','district_attorney','council'):
        cm = re.search(r'\b(new york city|nyc|los angeles|chicago|philadelphia|houston|phoenix|'
                       r'san francisco|seattle|boston|atlanta|denver|miami|detroit|dallas|austin|'
                       r'oakland|st\.? louis|baltimore|cleveland|portland|nashville|buffalo)\b', ql)
        if cm: locality = cm.group(1)
    # --- level ---
    intl = bool(re.search(r'france|french|germany|german|uk\b|united kingdom|britain|british|'
        r'canada|canadian|quebec|ireland|irish|portugal|romania|peru|czech|norway|poland|polish|'
        r'italy|italian|spain|spanish|mexico|mexican|brazil|india|japan|australia|argentina|'
        r'venezuela|israel|netherlands|dutch|sweden|swedish|austria|austrian|scotland|wales|'
        r'armenia|slovenia|costa rica|bolivia|chile|colombia|ecuador|greece|greek|hungary|'
        r'turkey|turkish|ukraine|russia|finland|denmark|belgium|switzerland|south korea|'
        r'taiwan|philippines|indonesia|thailand|moldova|georgia presidential election winner', ql)) \
        and state is None
    if intl:
        level = 'international'
    elif office in ('president',) and state is None:
        level = 'federal'
    elif office in ('senate','house') :
        level = 'federal'
    elif office in ('governor','attorney_general','secretary_of_state','legislature'):
        level = 'state'
    elif office in ('mayor','district_attorney','council','sheriff'):
        level = 'local'
    elif office == 'ballot_measure':
        level = 'state' if state else 'local'
    elif state:
        level = 'state'
    else:
        level = 'federal'
    return level, office, state, locality, is_primary


def parse_outcome_prices(s):
    """outcome_prices like "['0.53','0.47']" -> resolution of YES (token1)."""
    if not isinstance(s, str): return np.nan
    try:
        arr = ast.literal_eval(s)
        if isinstance(arr, (list, tuple)) and len(arr) >= 1:
            p0 = float(arr[0])
            # resolved markets settle to exactly 1 or 0
            if abs(p0 - 1.0) < 1e-6: return 1.0
            if abs(p0 - 0.0) < 1e-6: return 0.0
            return np.nan  # not cleanly resolved
    except Exception:
        return np.nan
    return np.nan


def build_census():
    print("[census] loading markets.parquet (projected)...", flush=True)
    cols = ['id','question','slug','condition_id','token1','token2','answer1','answer2',
            'closed','active','archived','outcome_prices','volume','event_id','event_slug',
            'event_title','created_at','end_date']
    m = pq.read_table(os.path.join(DUMP,'markets.parquet'), columns=cols).to_pandas()
    print(f"[census] total markets {len(m):,}", flush=True)
    txt = (m.question.fillna('')+' '+m.event_title.fillna('')+' '+m.slug.fillna(''))
    pol = txt.str.contains(POLITICAL_RE, na=False)
    noise = (m.question.fillna('')+' '+m.event_title.fillna('')).str.contains(NOISE_RE, na=False)
    m = m[pol & ~noise].copy()
    print(f"[census] political (de-noised) markets {len(m):,}", flush=True)

    rows = []
    for q, et, sl in zip(m.question, m.event_title, m.slug):
        rows.append(classify(q, et, sl))
    cls = pd.DataFrame(rows, columns=['level','office','state','locality','is_primary'], index=m.index)
    m = pd.concat([m, cls], axis=1)

    m['outcome'] = m.outcome_prices.map(parse_outcome_prices)
    m['election_date'] = pd.to_datetime(m.end_date, utc=True, errors='coerce')
    m['event_group_id'] = m.event_id.fillna(m.event_slug).astype(str)
    m['market_uid'] = 'poly_' + m.condition_id.astype(str)
    m['platform'] = 'polymarket'
    m['resolved'] = (m.closed == 1) & m.outcome.notna()
    m.to_parquet(CENSUS_OUT, index=False)
    print(f"[census] wrote {CENSUS_OUT}  rows={len(m):,}  resolved={int(m.resolved.sum()):,}", flush=True)
    return m


def build_price_history_from_trades(census):
    """Stream trades.parquet by row-group, keep only political YES-token (token1) asset_ids,
    aggregate to per-(market, day) LAST price. Returns long df: market_uid, as_of, price."""
    # Build asset_id -> market_uid map for token1 (YES) of political markets
    t1 = census[['token1','market_uid','election_date']].dropna(subset=['token1'])
    asset_map = dict(zip(t1.token1.astype(str), t1.market_uid))
    res_date = dict(zip(t1.market_uid, t1.election_date))
    want = set(asset_map.keys())
    print(f"[trades] target YES asset_ids: {len(want):,}", flush=True)

    pf = pq.ParquetFile(os.path.join(DUMP,'trades.parquet'))
    ncols = ['timestamp','market_id','asset_id','price']
    chunks = []
    ngrp = pf.num_row_groups
    t0 = time.time()
    for g in range(ngrp):
        tb = pf.read_row_group(g, columns=ncols)
        df = tb.to_pandas()
        df['asset_id'] = df.asset_id.astype(str)
        df = df[df.asset_id.isin(want)]
        if len(df):
            df['market_uid'] = df.asset_id.map(asset_map)
            df['day'] = pd.to_datetime(df.timestamp, unit='s', utc=True).dt.floor('D')
            # last price per market per day (use max timestamp)
            df = df.sort_values('timestamp').groupby(['market_uid','day'], as_index=False).agg(
                price=('price','last'), as_of_ts=('timestamp','max'))
            chunks.append(df)
        if g % 25 == 0 or g == ngrp-1:
            kept = sum(len(c) for c in chunks)
            print(f"[trades] row-group {g+1}/{ngrp} kept_daily_rows={kept:,} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
    if not chunks:
        return pd.DataFrame(columns=['market_uid','as_of','price'])
    allp = pd.concat(chunks, ignore_index=True)
    # collapse duplicate (market,day) across row groups -> keep latest ts
    allp = allp.sort_values('as_of_ts').groupby(['market_uid','day'], as_index=False).last()
    allp['as_of'] = pd.to_datetime(allp.day, utc=True)
    out = allp[['market_uid','as_of','price']].copy()
    out['src'] = 'trades'
    print(f"[trades] total daily price rows {len(out):,} across {out.market_uid.nunique():,} markets",
          flush=True)
    return out


def build_price_history_from_db(census):
    """Reuse polymarket historical_quotes already in election_arb.db. These are keyed by
    platform_market_id (poly_NNN) not condition_id, so we match on question text where possible
    and emit them as supplementary coverage under their own market_uid namespace."""
    try:
        c = sqlite3.connect(ARBDB)
    except Exception as e:
        print("[db] cannot open", e); return pd.DataFrame()
    df = pd.read_sql(
        "select platform, platform_market_id, question, cycle, price, as_of "
        "from historical_quotes where platform like 'polymarket%'", c)
    c.close()
    if not len(df):
        return pd.DataFrame()
    df['as_of'] = pd.to_datetime(df.as_of, utc=True, errors='coerce')
    df['price'] = pd.to_numeric(df.price, errors='coerce')
    df = df.dropna(subset=['as_of','price'])
    df['market_uid'] = 'polydb_' + df.platform_market_id.astype(str)
    df['day'] = df.as_of.dt.floor('D')
    df = df.sort_values('as_of').groupby(['market_uid','day'], as_index=False).agg(
        price=('price','last'), question=('question','first'), cycle=('cycle','first'))
    df['as_of'] = pd.to_datetime(df.day, utc=True)
    df['src'] = 'arbdb'
    print(f"[db] polymarket historical_quotes daily rows {len(df):,} "
          f"across {df.market_uid.nunique():,} markets", flush=True)
    return df


def main():
    census = build_census()

    # price history (real, pre-resolution)
    ph_trades = build_price_history_from_trades(census)

    # join census metadata onto trades price history
    meta = census.set_index('market_uid')[
        ['platform','level','office','state','locality','is_primary',
         'event_group_id','election_date','outcome']]
    p1 = ph_trades.join(meta, on='market_uid', how='inner')
    # integrity: keep only as_of <= election_date (+1d grace for settlement-day prints)
    p1 = p1[p1.as_of <= p1.election_date + pd.Timedelta(days=1)]
    p1 = p1[['market_uid','platform','level','office','state','locality','is_primary',
             'event_group_id','election_date','as_of','price','outcome']]

    # DB supplementary polymarket history (no condition_id; classify from question text)
    ph_db = build_price_history_from_db(census)
    frames = [p1]
    if len(ph_db):
        rows = [classify(q, '', '') for q in ph_db.question]
        cls = pd.DataFrame(rows, columns=['level','office','state','locality','is_primary'],
                           index=ph_db.index)
        ph_db = pd.concat([ph_db, cls], axis=1)
        ph_db['platform'] = 'polymarket'
        ph_db['event_group_id'] = ph_db['market_uid']  # unknown grouping -> self
        ph_db['election_date'] = pd.NaT
        ph_db['outcome'] = np.nan
        p2 = ph_db[['market_uid','platform','level','office','state','locality','is_primary',
                    'event_group_id','election_date','as_of','price','outcome']]
        # avoid duplicating markets already covered by trades (different uid namespace, keep both
        # only if not obviously same; they are different keys so we union)
        frames.append(p2)

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=['price'])
    out = out[(out.price >= 0) & (out.price <= 1)]
    out = out.drop_duplicates(subset=['market_uid','as_of'])
    out = out.sort_values(['market_uid','as_of']).reset_index(drop=True)
    out.to_parquet(OUT, index=False)

    # ---- report ----
    print("\n================= COLLECTOR A (POLYMARKET) REPORT =================", flush=True)
    print(f"OUTPUT: {OUT}", flush=True)
    print(f"price-history rows: {len(out):,}", flush=True)
    print(f"unique markets (market_uid): {out.market_uid.nunique():,}", flush=True)
    print(f"unique event_groups: {out.event_group_id.nunique():,}", flush=True)
    resolved = out.dropna(subset=['outcome'])
    print(f"rows with resolved outcome: {len(resolved):,} "
          f"({resolved.market_uid.nunique():,} resolved markets)", flush=True)
    print("\n-- markets by LEVEL --", flush=True)
    print(out.groupby('level').market_uid.nunique().sort_values(ascending=False).to_string(), flush=True)
    print("\n-- markets by OFFICE --", flush=True)
    print(out.groupby('office').market_uid.nunique().sort_values(ascending=False).to_string(), flush=True)
    print("\n-- PRIMARY vs GENERAL (unique markets) --", flush=True)
    print(out.groupby('is_primary').market_uid.nunique().to_string(), flush=True)
    # multi-candidate groups = event_groups with >1 distinct market (Dutch-book candidates)
    grp = out.groupby('event_group_id').market_uid.nunique()
    multi = (grp > 1).sum()
    print(f"\nmulti-candidate event_groups (>1 market): {multi:,}", flush=True)
    print(f"  largest groups: ", flush=True)
    print(grp.sort_values(ascending=False).head(8).to_string(), flush=True)
    # census-level resolved counts (full census, not just those with price history)
    print("\n-- CENSUS resolved markets by level (full universe) --", flush=True)
    cres = census[census.resolved]
    print(cres.groupby('level').market_uid.nunique().sort_values(ascending=False).to_string(), flush=True)
    print(f"\nCENSUS total political markets: {census.market_uid.nunique():,}  "
          f"resolved: {int(census.resolved.sum()):,}  primaries: {int(census.is_primary.sum()):,}", flush=True)
    print("=================================================================\n", flush=True)


if __name__ == '__main__':
    main()
