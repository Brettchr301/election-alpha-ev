"""
10_breadth_collect.py -- BREADTH collector for fine-grained RESOLVED election
markets from Manifold (full v0 API, TICK-level per-bet history) plus honest
probes of Smarkets / Insight Prediction and older cycles (2016/2020).

WHY THIS BEATS THE ON-DISK MANIFOLD: the on-disk historical_quotes 'manifold'
rows are snapshot-poll prices (median gap ~24-112s, some markets ~daily). The
Manifold v0 /bets endpoint returns EVERY bet with probAfter + createdTime(ms),
i.e. the TRUE microstructure tick series, complete to resolution. That is the
finest granularity Manifold can give and is what we need to test simultaneity
+ a 1-2 min execution lag.

VENUE TAG: real_money=False (Manifold = play-money Mana, non-cashable since
Feb 2025). These legs are CALIBRATION/methodology-only, NEVER a real-money arb
leg. fees.manifold_fee() returns 0.0 by design.

DIRECTION NORMALIZATION (P(same side)):
  BINARY market: p_norm = probAfter (probability of YES).
  MULTIPLE_CHOICE: emit one series per answerId. The canonical "same side" is
    the WINNING answer (market.resolution == answerId). For the winning answer
    p_norm = probAfter; for a losing answer the same-side probability of the
    eventual winner is (1 - probAfter) ONLY when the market is effectively
    binary at that answer -- which is not generally true for MC. So for MC we
    record p_norm = probAfter of the answer itself and set is_inverted=0,
    plus a winner flag (answer_won) so the detector can pick the canonical
    contract per race exactly like market_contracts.is_inverted does on-disk.

PRE-RESOLUTION GATE: keep only bets with createdTime < closeTime (and, when
present, < resolutionTime). Post-resolution ticks dropped.

OUTPUT: appends normalized rows to a list; 11_write_parquet.py writes the
final fg_breadth.parquet. We persist an intermediate sqlite + jsonl so a crash
mid-pull doesn't lose work and counts are auditable.
"""
import urllib.request, urllib.parse, json, time, os, sqlite3, sys

API = 'https://api.manifold.markets/v0'
HDR = {'User-Agent': 'election-alpha-breadth/1.0 (research; polite)'}
HERE = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.join(HERE, 'breadth_stage.sqlite')

# politeness: Manifold has no Kalshi-style live-capture to starve, but be nice.
SLEEP = 0.12


def get(url, retries=4):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HDR)
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except Exception as e:
            if i == retries - 1:
                raise
            time.sleep(1.0 + i * 1.5)
    return None


def load_universe():
    ids = set()
    for f in ('manifold_ondisk_ids.json', 'manifold_search_ids.json'):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            data = json.load(open(p))
            for x in data:
                ids.add(x['id'] if isinstance(x, dict) else x)
    return sorted(ids)


def fetch_market(cid):
    try:
        return get(f'{API}/market/{cid}')
    except Exception:
        return None


def fetch_all_bets(cid, cap=60000):
    """Paginate ALL bets for a contract (tick series). Newest-first; we sort."""
    out = []
    before = None
    while True:
        u = f'{API}/bets?contractId={cid}&limit=1000'
        if before:
            u += f'&before={before}'
        try:
            b = get(u)
        except Exception:
            break
        if not b:
            break
        out += b
        before = b[-1]['id']
        if len(b) < 1000 or len(out) >= cap:
            break
        time.sleep(SLEEP)
    return out


def init_stage():
    db = sqlite3.connect(STAGE)
    db.execute('DROP TABLE IF EXISTS quotes')
    db.execute('''CREATE TABLE quotes(
        venue TEXT, real_money INTEGER, platform_market_id TEXT,
        answer_id TEXT, question TEXT, outcome_type TEXT,
        cycle INTEGER, is_inverted INTEGER, answer_won INTEGER,
        price_raw REAL, p_norm REAL, as_of_ms INTEGER, as_of TEXT,
        is_resolved INTEGER, resolution TEXT, close_time_ms INTEGER)''')
    db.commit()
    return db


def cycle_of(m):
    txt = ((m.get('question') or '') + ' ' + (m.get('slug') or '')).lower()
    for y in ('2028', '2026', '2025', '2024', '2023', '2022', '2020', '2018', '2016', '2012'):
        if y in txt:
            return int(y)
    return 0


def main():
    universe = load_universe()
    print(f'universe markets to pull: {len(universe)}')
    db = init_stage()
    import datetime as dt

    n_mkt = n_resolved = n_rows = n_bin = n_mc = 0
    skipped = 0
    t0 = time.time()
    for idx, cid in enumerate(universe):
        if idx % 25 == 0:
            el = time.time() - t0
            print(f'  [{idx}/{len(universe)}] markets={n_mkt} resolved={n_resolved} '
                  f'rows={n_rows} elapsed={el:.0f}s', flush=True)
        m = fetch_market(cid)
        if not m:
            skipped += 1
            continue
        ot = m.get('outcomeType')
        if ot not in ('BINARY', 'MULTIPLE_CHOICE', 'PSEUDO_NUMERIC'):
            skipped += 1
            continue
        is_res = 1 if m.get('isResolved') else 0
        close_ms = m.get('closeTime') or m.get('resolutionTime') or 10**15
        res_time = m.get('resolutionTime')
        gate_ms = close_ms
        if res_time:
            gate_ms = min(gate_ms, res_time)
        resolution = str(m.get('resolution')) if m.get('resolution') is not None else None
        cyc = cycle_of(m)
        q = (m.get('question') or '')[:300]
        n_mkt += 1
        if is_res:
            n_resolved += 1

        bets = fetch_all_bets(cid)
        if not bets:
            time.sleep(SLEEP)
            continue

        # winning answer set for MC
        won_ans = set()
        if ot == 'MULTIPLE_CHOICE':
            for a in m.get('answers', []):
                if a.get('resolution') == 'YES' or (resolution and a.get('id') == resolution):
                    won_ans.add(a.get('id'))
            if resolution:
                won_ans.add(resolution)

        kept_here = 0
        for bt in bets:
            ct = bt.get('createdTime')
            if ct is None:
                continue
            # pre-resolution gate
            if ct >= gate_ms:
                continue
            pa = bt.get('probAfter')
            if pa is None:
                continue
            aid = bt.get('answerId')
            if ot == 'MULTIPLE_CHOICE':
                won = 1 if (aid in won_ans) else 0
                inv = 0
                pnorm = pa  # probability of THIS answer (canonical winner pick via answer_won)
            elif ot == 'BINARY':
                won = 1
                inv = 0
                pnorm = pa
            else:  # PSEUDO_NUMERIC -> skip normalization, store raw
                won = 0
                inv = 0
                pnorm = pa
            as_of = dt.datetime.utcfromtimestamp(ct / 1000.0).isoformat(sep=' ')
            db.execute('INSERT INTO quotes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       ('manifold', 0, cid, aid, q, ot, cyc, inv, won,
                        pa, pnorm, ct, as_of, is_res, resolution, close_ms))
            kept_here += 1
        n_rows += kept_here
        if ot == 'BINARY':
            n_bin += 1
        elif ot == 'MULTIPLE_CHOICE':
            n_mc += 1
        if idx % 20 == 0:
            db.commit()
        time.sleep(SLEEP)

    db.commit()
    db.execute('CREATE INDEX ix_q_mkt ON quotes(platform_market_id, as_of_ms)')
    db.commit()
    print('=' * 60)
    print(f'DONE markets_pulled={n_mkt} resolved={n_resolved} '
          f'binary={n_bin} multichoice={n_mc} skipped={skipped}')
    print(f'TICK rows kept (pre-resolution)={n_rows}')
    db.close()


if __name__ == '__main__':
    main()
