"""
kalshi_backfill.py -- POLITE 1-minute OHLC candlestick backfill for RESOLVED
Kalshi election markets via the PUBLIC historical candlesticks endpoint.

US-LEGAL fine-grained historical source. No auth required (security:[] in spec).
Endpoint: GET /trade-api/v2/historical/markets/{ticker}/candlesticks
          ?start_ts=&end_ts=&period_interval=1   (1 = 1 minute)
Returns per-minute: yes_bid/yes_ask OHLC, price OHLC, volume, open_interest.

POLITENESS (do NOT starve election-live-capture's Kalshi feed):
  - serial requests, RATE_SLEEP between calls
  - exponential backoff on 429/5xx
  - small daily window chunks
Output: kalshi_finegrain.sqlite  (table kalshi_candles)
"""
import urllib.request, urllib.error, json, time, sqlite3, sys, os

HOST = 'https://api.elections.kalshi.com/trade-api/v2'
RATE_SLEEP = 1.5          # seconds between successful calls (polite)
MAX_RETRY = 5
UA = {'User-Agent': 'election-alpha-research/1.0 (historical backfill, polite)'}
OUT = os.path.join(os.path.dirname(__file__), 'kalshi_finegrain.sqlite')

# Known resolved 2024 markets (discovered via /historical/markets?series_ticker=PRES|POPVOTE)
# Extend this list as more series tickers are discovered.
SERIES_TO_BACKFILL = ['PRES', 'POPVOTE']

# Election-night + run-up window (UTC). Kalshi caps candlesticks per request,
# so we chunk by day. 2024 general: markets active roughly Aug 2024 -> Nov 6 2024.
WINDOW_START = 1722470400   # 2024-08-01 00:00 UTC
WINDOW_END   = 1731024000   # 2024-11-08 00:00 UTC
DAY = 86400


def _get(url):
    last = None
    for attempt in range(MAX_RETRY):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            code = e.code
            last = f'HTTP{code}'
            if code in (429, 500, 502, 503, 504):
                back = RATE_SLEEP * (2 ** attempt)
                print(f'    backoff {back:.1f}s on {code}', flush=True)
                time.sleep(back)
                continue
            return {'_error': last, '_body': e.read()[:200].decode('utf-8', 'ignore')}
        except Exception as e:
            last = str(e)[:120]
            time.sleep(RATE_SLEEP * (2 ** attempt))
    return {'_error': last or 'max_retry'}


def discover_markets(series):
    d = _get(f'{HOST}/historical/markets?series_ticker={series}&limit=200')
    time.sleep(RATE_SLEEP)
    if '_error' in d:
        print(f'  discover {series}: {d["_error"]}')
        return []
    out = []
    for m in d.get('markets', []):
        out.append((m['ticker'], m.get('status'), m.get('result'),
                    m.get('open_time'), m.get('close_time')))
    return out


def init_db():
    con = sqlite3.connect(OUT)
    con.execute('''CREATE TABLE IF NOT EXISTS kalshi_candles(
        ticker TEXT, series TEXT, end_period_ts INTEGER,
        price_open REAL, price_high REAL, price_low REAL, price_close REAL, price_mean REAL,
        yes_bid_close REAL, yes_ask_close REAL,
        volume REAL, open_interest REAL,
        PRIMARY KEY(ticker, end_period_ts))''')
    con.execute('''CREATE TABLE IF NOT EXISTS kalshi_markets(
        ticker TEXT PRIMARY KEY, series TEXT, status TEXT, result TEXT,
        open_time TEXT, close_time TEXT, n_candles INTEGER)''')
    con.commit()
    return con


def _f(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def backfill_market(con, ticker, series):
    total = 0
    t = WINDOW_START
    while t < WINDOW_END:
        end = min(t + DAY, WINDOW_END)
        url = (f'{HOST}/historical/markets/{ticker}/candlesticks'
               f'?start_ts={t}&end_ts={end}&period_interval=1')
        d = _get(url)
        time.sleep(RATE_SLEEP)
        if '_error' in d:
            # 404 on a day with no data is normal; skip quietly
            t = end
            continue
        cs = d.get('candlesticks', [])
        for c in cs:
            pr = c.get('price', {}) or {}
            yb = c.get('yes_bid', {}) or {}
            ya = c.get('yes_ask', {}) or {}
            con.execute('INSERT OR IGNORE INTO kalshi_candles VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                        (ticker, series, c.get('end_period_ts'),
                         _f(pr.get('open')), _f(pr.get('high')), _f(pr.get('low')),
                         _f(pr.get('close')), _f(pr.get('mean')),
                         _f(yb.get('close')), _f(ya.get('close')),
                         _f(c.get('volume')), _f(c.get('open_interest'))))
        total += len(cs)
        t = end
    con.commit()
    return total


def main():
    con = init_db()
    grand = 0
    for series in SERIES_TO_BACKFILL:
        mkts = discover_markets(series)
        print(f'[{series}] {len(mkts)} historical markets')
        for ticker, status, result, ot, ct in mkts:
            n = backfill_market(con, ticker, series)
            con.execute('INSERT OR REPLACE INTO kalshi_markets VALUES(?,?,?,?,?,?,?)',
                        (ticker, series, status, result, ot, ct, n))
            con.commit()
            grand += n
            print(f'  {ticker:18} result={result!s:5} candles={n}', flush=True)
    print(f'DONE. total 1-min candles stored: {grand}  -> {OUT}')
    con.close()


if __name__ == '__main__':
    main()
