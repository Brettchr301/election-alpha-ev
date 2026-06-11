# Kalshi All-Category Resolved-Market Corpus — Acquisition Audit

**Source:** Kalshi PUBLIC `/historical` tier (no auth), `external-api.kalshi.com/trade-api/v2`.
**Output:** `data/kalshi_allcat_resolved.parquet` (552,158 rows). **Log:** `data/kalshi_allcat_acquire_log.json`.
**Scripts:** `acquire_kalshi_allcat.py` (enumerate+fetch, resumable), `merge_allcat.py` (merge parts → parquet).
**Run:** 2026-06-05. All counts from live queries — no fabrication.

## Method
1. `/series?limit=100000` returns ALL 10,708 series in one shot with `category` + `ticker` (no pagination).
2. Per series, paginate `/historical/markets?series_ticker=…` capturing one LIGHTWEIGHT row per SETTLED
   market (result ∈ {yes,no}): ticker, event_ticker, category, open/close time, result, yes_label,
   settlement price, last price, yes_bid/ask, mid (price band), volume, open_interest. NO per-fill tape.
3. Political tiers (Politics/Elections/World) fetched at full depth; high-frequency non-political series
   page-capped (3×1000) so weather/crypto/sports don't swamp the corpus.
4. 429 → exponential backoff. Per-series checkpoints in `data/_allcat_parts/` (resumable; the acquire run
   was killed during the final merge at 10,437/10,708 series = 97.5%, so `merge_allcat.py` finished it).

## Corpus (552,158 resolved markets, close dates 2021-07-01 → 2026-11-03)
| Split | Count |
|---|---|
| Total resolved markets | 552,158 |
| Political (Politics+Elections+World) | 13,559 |
| Other categories | 538,599 |
| yes_rate | 0.290 |
| Rows with price band (mid or last) | 552,158 (100%) |
| Rows with settlement price | 552,158 (100%) |

Top categories by rows: Sports 267k, Crypto 66k, Entertainment 51k, Weather 41k, Mentions 34k,
Financials 31k, Exotics 27k, Economics 11k, Politics 10k, Commodities 7k, Elections 2.7k.

## INDEPENDENCE — the unit is the CLUSTER, not the row
| Cluster level | All categories | Political only |
|---|---|---|
| Distinct series | 5,806 | 1,939 |
| Distinct events (real-world resolved questions) | **113,082** | **3,018** |

- 40,240 events are singletons (one binary market → fully independent observation).
- 72,842 events are multi-market bucket sets (mutually-exclusive strikes within one event = correlated).
- Median markets/event = 2, mean 4.9, max 797.

**Power verdict:** the original binding constraint was ~28 INDEPENDENT presidential race-cycles. This corpus
provides **3,018 political event-clusters** (and 113,082 cross-domain clusters for bias-map transfer) — a
~100× increase in independent political units, and a dense large-N base for the favorite-longshot /
calibration class and the audit-flagged underpowered classes (event_driven, microstructure_OFI,
cross_venue_lead_lag).

## Calibration / favorite-longshot sanity (price band vs realized outcome)
Realized yes-rate increases monotonically with price across all bins (e.g. (0.7,0.8]→0.94, (0.9,0.95]→0.99,
(0.05,0.1]→0.01). Every price bin has ≥700 distinct event-clusters of independent support (extreme bins
30k+). Data is internally consistent and usable for calibration estimation.

## Caveats (honest)
- 271 of 10,708 series (the Sports/Social/Transportation tail) were not fetched (run killed at 97.5%).
  Re-run `python acquire_kalshi_allcat.py` to top them up (resumable; skips existing parts).
- The (0.4,0.5] price bin is oversized because `mid` defaults to ~0.5 when bid/ask is thin; downstream
  analysis should prefer `last_price`/settlement-implied price where `yes_bid`/`yes_ask` are absent.
- Multi-market bucket events are NOT independent within an event — collapse to `event_ticker` (or
  `series_ticker`) when computing standard errors / cluster-robust power.
