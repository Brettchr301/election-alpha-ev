"""
extract_ondisk_finegrain.py -- Extract the REAL sub-minute / minute price series
already captured on disk in election_arb.db (highest-value, no API).

Platforms:
  polymarket_hf     ~517k rows, median inter-quote gap ~2s (TRUE tick/HF),
                    Nov 2023 -> Nov 2025, 1,771 markets, mostly 2024 cycle.
  polymarket_minute ~333k rows, EXACT 60s grid, 92 markets through 2024-11-08.

Direction normalization: join historical_quotes -> market_contracts on
platform_market_id to get is_inverted + race_id + candidate. P(same side):
  p_norm = (1 - price) if is_inverted else price
so every series is the probability of the SAME canonical outcome per race.

Only PRE-RESOLUTION quotes are kept (as_of < race_outcomes.election_date
+ 1 day cutoff where an outcome exists). Output canonical fine-grained series
to ondisk_finegrain.sqlite.
"""
import sqlite3, os, datetime as dt

SRC = r'~/OneDrive/Documents/election_arb.db'
OUT = os.path.join(os.path.dirname(__file__), 'ondisk_finegrain.sqlite')
PLATFORMS = ('polymarket_hf', 'polymarket_minute')


def main():
    src = sqlite3.connect(SRC)
    cur = src.cursor()
    out = sqlite3.connect(OUT)
    out.execute('DROP TABLE IF EXISTS finegrain_quotes')
    out.execute('''CREATE TABLE finegrain_quotes(
        platform TEXT, platform_market_id TEXT, race_id INTEGER,
        race_type TEXT, state TEXT, candidate_id INTEGER,
        is_inverted INTEGER, question TEXT,
        price_raw REAL, p_norm REAL, as_of TEXT, cycle INTEGER)''')

    # election cutoff per race (pre-resolution gate)
    cur.execute('SELECT race_id, election_date FROM race_outcomes')
    cutoff = {}
    for rid, ed in cur.fetchall():
        try:
            cutoff[rid] = dt.datetime.fromisoformat(str(ed)) + dt.timedelta(days=1)
        except Exception:
            cutoff[rid] = None

    total = kept = dropped_post = 0
    for plat in PLATFORMS:
        # join to market_contracts for direction + race mapping
        cur.execute('''
            SELECT hq.platform, hq.platform_market_id, mc.race_id, hq.question,
                   mc.candidate_id, mc.is_inverted, hq.price, hq.as_of, hq.cycle
            FROM historical_quotes hq
            JOIN market_contracts mc
              ON mc.platform_market_id = hq.platform_market_id
             AND mc.platform = hq.platform
            WHERE hq.platform = ?''', (plat,))
        rows = cur.fetchall()
        # race meta lookup
        for r in rows:
            (p, mid, rid, q, cand, inv, price, asof, cyc) = r
            total += 1
            # pre-resolution gate
            c = cutoff.get(rid)
            if c is not None:
                try:
                    if dt.datetime.fromisoformat(str(asof)) >= c:
                        dropped_post += 1
                        continue
                except Exception:
                    pass
            pnorm = (1.0 - price) if inv else price
            rt = stt = None
            if rid is not None:
                m = src.execute('SELECT race_type,state FROM races WHERE id=?', (rid,)).fetchone()
                if m: rt, stt = m
            out.execute('INSERT INTO finegrain_quotes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                        (p, mid, rid, rt, stt, cand, inv, q, price, pnorm, asof, cyc))
            kept += 1
        out.commit()
        print(f'[{plat}] rows={len(rows)}')

    out.execute('CREATE INDEX ix_fg_race ON finegrain_quotes(race_id, as_of)')
    out.execute('CREATE INDEX ix_fg_mkt ON finegrain_quotes(platform_market_id, as_of)')
    out.commit()
    print(f'TOTAL scanned={total} kept={kept} dropped_post_resolution={dropped_post}')
    n_race = out.execute('SELECT COUNT(DISTINCT race_id) FROM finegrain_quotes WHERE race_id IS NOT NULL').fetchone()[0]
    n_mkt  = out.execute('SELECT COUNT(DISTINCT platform_market_id) FROM finegrain_quotes').fetchone()[0]
    n_inv  = out.execute('SELECT COUNT(*) FROM finegrain_quotes WHERE is_inverted=1').fetchone()[0]
    print(f'distinct races={n_race} markets={n_mkt} inverted_rows={n_inv}  -> {OUT}')
    out.close(); src.close()


if __name__ == '__main__':
    main()
