# kalshi_candles_full — L2 ACHIEVABLE-BOOK acquisition state

DELIVERABLE: `data/kalshi_candles_full.parquet` — 1-min candles keyed by
(market_ticker, minute), carrying the FILLABLE quote (yes_bid, yes_ask),
yes_close/yes_price, volume, open_interest, plus close_time/result/yes_label.
Leakage-safe (every minute < close_time; re-asserted on merge).

## Pipelines (all resumable, skip-done, sentinel for empty)
- POLITICAL: `python acquire_kalshi_political_deep.py candles_liquid`
  parts -> data/_deep_candle_parts/  (target = 4,454 liquid political markets w/ trade data)
- NON-POLITICAL liquid subset: `python acquire_kalshi_nonpol_liquid.py fetch`
  parts -> data/_nonpol_candle_parts/ (target = 1,716 = non-pol, two-sided snapshot, vol>=p75)
- MERGE (re-run anytime to fold latest parts): `python build_candles_full.py`
  -> data/kalshi_candles_full.parquet + data/kalshi_candles_full_report.json

## Rate limit
Kalshi historical candlestick endpoint is strictly rate-limited (~few req/s
GLOBAL; 2 concurrent workers already trigger heavy 429s). Single-threaded with
backoff is near the safe ceiling. Running both pipelines at once SHARES that
budget. Full drain of 4,454+1,716 markets is a multi-hour job; the harness kills
long background tasks, so RE-LAUNCH both fetch commands each session — they skip
finished markets and lose nothing.

## Endpoint (confirmed live, no auth)
GET https://external-api.kalshi.com/trade-api/v2/historical/markets/{ticker}/candlesticks
?start_ts&end_ts&period_interval=1  -> candlesticks[] each w/ yes_bid{close},
yes_ask{close}, price{close}, volume, open_interest, end_period_ts. 500-candle
hard cap per request -> 500-min windows.

## Key finding vs prior settled-price audit
Settled-snapshot audit said only 2.7% of politics markets had yes_bid>0 & yes_ask<1,
median spread 1.0. The 1-MIN CANDLE data overturns this: ~70% of fetched markets
have a real two-sided book at some pre-resolution minute, ~83% of candle-minutes
are two-sided, median two-sided spread ~0.04 (p25 0.01). Achievable quotes EXIST
intraday; the settled snapshot just captured the post-resolution collapsed book.

## NEXT
Keep re-running the two fetch commands + build_candles_full.py until
todo->0, then re-score the SCREEN_LEADERBOARD survivors against yes_ask (to buy)
/ yes_bid (to sell) on the two-sided-book subset for a POWERED tradeable verdict.
