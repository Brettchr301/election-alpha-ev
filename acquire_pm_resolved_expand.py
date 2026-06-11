"""
acquire_pm_resolved_expand.py
=============================
Expand Polymarket RESOLVED political/election markets well beyond the prior 40-cap.

Strategy (NO AUTH):
  1. gamma-api.polymarket.com/tags  -> enumerate ALL political/election tags (193 found).
  2. gamma-api.polymarket.com/markets?closed=true&tag_id=<id>  -> enumerate every closed
     market under each political tag (paginate offset up to the 20k cap; dedup by conditionId).
  3. Resolved outcome derived from outcomePrices (closed binary YES/NO markets settle to
     ["1","0"] or ["0","1"]).
  4. clob.polymarket.com/prices-history?market=<yes_token>&interval=max&fidelity=1440
     -> daily YES-price panel per market (real pre-resolution history).
  5. Classify office/state/is_primary + derive race_group_id (the INDEPENDENT unit).

Output: data/pm_resolved_expand.parquet  (one row per (conditionId, as_of) price obs)
        + data/pm_resolved_expand_markets.parquet (one row per market, metadata)

HONEST: every count is from a real fetch. Backoff on 429. No fabrication.
"""
from __future__ import annotations
import re, json, time, sys, os
import requests
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

ROOT = r"."
OUT_PANEL = os.path.join(ROOT, "data", "pm_resolved_expand.parquet")
OUT_MARKETS = os.path.join(ROOT, "data", "pm_resolved_expand_markets.parquet")
LOG = os.path.join(ROOT, "data", "pm_resolved_expand_log.json")

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

S = requests.Session()
S.headers.update({"User-Agent": "ev-research/1.0"})

POLITICAL_KW = ['elect', 'politic', 'senate', 'congress', 'president', 'governor',
                'primary', 'mayor', 'parliament', 'prime-minister', 'gubernatorial',
                'nomination', 'house-races', 'house-of-representatives', 'caucus',
                'special-election', 'runoff', 'ballot']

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
 'wisconsin':'WI','wyoming':'WY','district of columbia':'DC',
}
DISTRICT_RE = re.compile(r'\b([A-Z]{2})-(\d{1,2}|AL)\b')


def get(url, params=None, tries=6):
    delay = 1.0
    for k in range(tries):
        try:
            r = S.get(url, params=params, timeout=45)
        except Exception as e:
            time.sleep(delay); delay = min(delay*2, 30); continue
        if r.status_code == 200:
            return r
        if r.status_code == 429:
            time.sleep(delay); delay = min(delay*2, 60); continue
        if r.status_code in (500, 502, 503, 504):
            time.sleep(delay); delay = min(delay*2, 30); continue
        return r  # 422 etc -> caller handles
    return r


def all_political_tags():
    tags = []
    off = 0
    while True:
        r = get(f"{GAMMA}/tags", params={"limit": 100, "offset": off})
        if r.status_code != 200:
            break
        j = r.json()
        if not j:
            break
        tags += j
        off += 100
        if off > 8000:
            break
    hits = []
    for t in tags:
        s = ((t.get('slug') or '') + ' ' + (t.get('label') or '')).lower()
        if any(k in s for k in POLITICAL_KW):
            hits.append(str(t.get('id')))
    return sorted(set(hits)), len(tags)


def markets_for_tag(tag_id):
    out = []
    off = 0
    LIM = 100
    while True:
        r = get(f"{GAMMA}/markets", params={"closed": "true", "tag_id": tag_id,
                                            "limit": LIM, "offset": off})
        if r.status_code != 200:
            break
        j = r.json()
        if not isinstance(j, list) or not j:
            break
        out += j
        off += LIM
        if len(j) < LIM:
            break
        if off >= 20000:  # offset cap
            break
    return out


def classify(question, slug):
    q = f"{question or ''} {slug or ''}"
    ql = q.lower()
    is_primary = bool(re.search(r'\bprimary\b|\bcaucus\b|\bnominee\b|\bnominat|runoff', ql))
    office = 'other'
    if re.search(r'president|presidential|white house', ql): office = 'president'
    elif re.search(r'\bsenate\b|\bsenator\b', ql): office = 'senate'
    elif re.search(r'governor|gubernatorial', ql): office = 'governor'
    elif re.search(r'\bhouse\b|congressional|\bcongress\b', ql) or DISTRICT_RE.search(q): office = 'house'
    elif re.search(r'mayor|mayoral', ql): office = 'mayor'
    elif re.search(r'\belect|parliament|prime minister|chancellor', ql): office = 'exec_other'
    state = ''
    for name, ab in US_STATES.items():
        if re.search(r'\b' + re.escape(name) + r'\b', ql):
            state = ab; break
    if not state:
        dm = DISTRICT_RE.search(q)
        if dm: state = dm.group(1)
    return office, state, is_primary


def race_group(m, office, state, is_primary):
    """Independent unit. Prefer the event ticker/slug (groups multi-candidate markets
    of the SAME race). Fall back to office+state+year+primary."""
    evs = m.get('events') or []
    if evs and isinstance(evs, list):
        ev = evs[0]
        t = ev.get('ticker') or ev.get('slug')
        if t:
            return f"pm_evt::{t}"
    end = (m.get('endDate') or '')[:4]
    return f"pm::{office}|{state}|{end}|{int(is_primary)}"


def price_history(token):
    r = get(f"{CLOB}/prices-history", params={"market": token, "interval": "max",
                                              "fidelity": 1440})
    if r.status_code != 200:
        return []
    try:
        return r.json().get("history", [])
    except Exception:
        return []


def main():
    t0 = time.time()
    tag_ids, n_total_tags = all_political_tags()
    print(f"[tags] {len(tag_ids)} political tag_ids out of {n_total_tags} total tags", flush=True)

    seen = {}
    for i, tid in enumerate(tag_ids):
        ms = markets_for_tag(tid)
        for m in ms:
            cid = m.get('conditionId')
            if not cid:
                continue
            if cid not in seen:
                seen[cid] = m
        if (i + 1) % 20 == 0 or i == len(tag_ids) - 1:
            print(f"[enum] tag {i+1}/{len(tag_ids)} | unique markets so far: {len(seen)}", flush=True)

    print(f"[enum] DONE. {len(seen)} unique closed political markets", flush=True)

    # Build market-level table + decide which to pull history for.
    mkt_rows = []
    for cid, m in seen.items():
        q = m.get('question'); slug = m.get('slug')
        office, state, is_primary = classify(q, slug)
        rg = race_group(m, office, state, is_primary)
        # resolved outcome from outcomePrices (binary YES/NO)
        outcome = None
        try:
            op = json.loads(m.get('outcomePrices') or '[]')
            outs = json.loads(m.get('outcomes') or '[]')
            if len(op) == 2 and len(outs) == 2:
                # YES index
                yi = 0
                for k, o in enumerate(outs):
                    if str(o).strip().lower() in ('yes',):
                        yi = k; break
                outcome = float(op[yi])
        except Exception:
            pass
        try:
            toks = json.loads(m.get('clobTokenIds') or '[]')
        except Exception:
            toks = []
        # YES token = same index as YES outcome (default 0)
        yes_tok = toks[0] if toks else None
        try:
            outs = json.loads(m.get('outcomes') or '[]')
            for k, o in enumerate(outs):
                if str(o).strip().lower() == 'yes' and k < len(toks):
                    yes_tok = toks[k]; break
        except Exception:
            pass
        mkt_rows.append(dict(
            conditionId=cid, slug=slug, question=q, category=m.get('category'),
            office=office, state=state, is_primary=is_primary, race_group_id=rg,
            endDate=m.get('endDate'), closedTime=m.get('closedTime'),
            volumeNum=m.get('volumeNum'), liquidityNum=m.get('liquidityNum'),
            outcome=outcome, yes_token=yes_tok,
            event_ticker=(m.get('events')[0].get('ticker') if (m.get('events')) else None),
        ))
    mkt_df = pd.DataFrame(mkt_rows)
    mkt_df.to_parquet(OUT_MARKETS, index=False)
    print(f"[markets] wrote {len(mkt_df)} -> {OUT_MARKETS}", flush=True)
    print(f"[markets] independent race_group_id: {mkt_df['race_group_id'].nunique()}", flush=True)
    print(f"[markets] resolved (outcome in 0/1): {mkt_df['outcome'].isin([0.0,1.0]).sum()}", flush=True)

    # Pull daily price history. Prioritize markets with volume (real trading).
    mkt_df['_v'] = pd.to_numeric(mkt_df['volumeNum'], errors='coerce').fillna(0)
    pull = mkt_df[mkt_df['yes_token'].notna()].sort_values('_v', ascending=False)
    # cap history pulls to keep runtime bounded but cover all meaningful markets
    HIST_CAP = int(os.environ.get('PM_HIST_CAP', '4000'))
    pull = pull.head(HIST_CAP)
    print(f"[hist] pulling daily price history for {len(pull)} markets (cap {HIST_CAP})", flush=True)

    panel = []
    n_with_hist = 0
    for n, (_, row) in enumerate(pull.iterrows()):
        hh = price_history(row['yes_token'])
        if hh:
            n_with_hist += 1
            for pt in hh:
                panel.append(dict(
                    conditionId=row['conditionId'], race_group_id=row['race_group_id'],
                    office=row['office'], state=row['state'], is_primary=row['is_primary'],
                    category=row['category'], slug=row['slug'],
                    as_of=pd.to_datetime(pt['t'], unit='s'),
                    yes_price=float(pt['p']), outcome=row['outcome'],
                    endDate=row['endDate'], volumeNum=row['_v'],
                ))
        if (n + 1) % 200 == 0:
            print(f"[hist] {n+1}/{len(pull)} | with-history: {n_with_hist} | panel rows: {len(panel)}", flush=True)

    panel_df = pd.DataFrame(panel)
    panel_df.to_parquet(OUT_PANEL, index=False)
    dt = time.time() - t0

    summary = dict(
        total_tags=n_total_tags, political_tags=len(tag_ids),
        unique_markets=int(len(mkt_df)),
        resolved_markets=int(mkt_df['outcome'].isin([0.0,1.0]).sum()),
        independent_race_groups=int(mkt_df['race_group_id'].nunique()),
        markets_history_pulled=int(len(pull)),
        markets_with_history=int(n_with_hist),
        panel_rows=int(len(panel_df)),
        panel_independent_race_groups=int(panel_df['race_group_id'].nunique()) if len(panel_df) else 0,
        panel_resolved_race_groups=int(panel_df[panel_df['outcome'].isin([0.0,1.0])]['race_group_id'].nunique()) if len(panel_df) else 0,
        runtime_sec=round(dt, 1),
        out_panel=OUT_PANEL, out_markets=OUT_MARKETS,
    )
    with open(LOG, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print("[SUMMARY]", json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
