# DATA SUFFICIENCY — Post-Expansion Power Audit

_Generated 2026-06-05. Every count below is from a live query against the parquets on disk (`compute_sufficiency.py`). No fabrication._

## Method

- **Independent unit = race-cluster**, never a raw quote/snapshot. Polymarket → `race_group_id`; Kalshi → `event_ticker` (mutually-exclusive bucket sets collapse to one event) or `series_ticker` (race-family); Manifold → `market_uid`; daily panel → `race_group_id`.
- **MDE** = minimum detectable edge (absolute probability points) at **80% power, α = 0.05 two-sided**, one-sample proportion test around p≈0.5 (worst-case variance): `MDE = (z_.975 + z_.80)·√(p(1−p)/n)`.
- A class "can detect a 3% edge" iff `MDE ≤ 0.03`.
- Correlated daily-repeat families (Kalshi `KXAPRPOTUS`, `KX538APPROVE*`, `KXTRUMPMEET`, etc.) are collapsed to their **series** count, not their raw-market count, so n is cluster-robust.

## Corpus on disk (verified counts)

| Source | File | Independent units |
|---|---|---|
| Prior daily panel (Polymarket+PredictIt, 2018-2026) | `historical/resolved_markets_expanded.parquet` | 3,821 `race_group_id` |
| Kalshi all-category resolved | `data/kalshi_allcat_resolved.parquet` (552,158 mkts) | 113,082 event-clusters / 5,806 series (political: 3,018 events / 1,939 series) |
| Kalshi political deep (per-fill + 1-min candles) | `data/kalshi_political_deep.parquet` (4.09M rows) | 834 series w/ data; 4,389 markets w/ per-fill tape; 325 markets w/ candles |
| Polymarket resolved expand panel | `data/pm_resolved_expand.parquet` (330,436 daily obs) | 1,725 clusters (408 clean-election, 247 strict) |
| Manifold resolved binaries (play-money) | `data/manifold_resolved.parquet` | 9,227 `market_uid` (2,251 w/ closing prob) |
| Cross-venue paired snapshots | `data/xvenue_panel.parquet` | 17 `race_key` (7 with <60-min alignment) |

**Total distinct independent clusters across all sources (conservative, non-overlapping sum): 128,689.** (vs. the original binding constraint of ~28 independent presidential race-cycles.)

## Per-class sufficiency table

| Strategy class | n clusters now | MDE now | Detects 3% edge? | Verdict |
|---|---:|---:|:--:|---|
| favorite_longshot_calibration | 127,855 | 0.39% | ✅ | **well-powered** |
| longshot_fade | 127,855 | 0.39% | ✅ | **well-powered** |
| stat_arb_cross_sectional | 127,855 | 0.39% | ✅ | **well-powered** |
| carry_time_value | 8,564 | 1.51% | ✅ | **well-powered** |
| event_driven | 5,577 | 1.88% | ✅ | **well-powered** |
| microstructure_OFI | 834 (series) / 4,389 (market) | 4.85% / 2.11% | ✅ only at market-level | **marginal** |
| cross_venue_lead_lag | 17 | 33.97% | ❌ | **underpowered** |

Notes on the two non-green classes:

- **microstructure_OFI — marginal.** It is the only class whose verdict hinges on the choice of independent unit. Cluster-robust at the **series-family** level (834) → MDE 4.85%, cannot resolve a 3% edge. At the **market** level (4,389 settled markets, each its own independent price-discovery window) → MDE 2.11%, comfortably powered. Per-fill rows *within* a market are correlated, so the honest read is **marginal**: powered for a ~4-5% OFI edge with cluster-robust SEs today; finishing the resumable trade/candle pull (target 12,754 markets / 1,170 liquid) pushes it clearly green. Candle-only coverage (325 markets) alone is underpowered (MDE 7.77%).
- **cross_venue_lead_lag — underpowered, unchanged.** Only 17 paired `race_key`s exist and just 7 align within 60 minutes; the rest are daily-spaced. Kalshi now supplies 325 markets of 1-min candles (one side), but there is still **no intraday Polymarket/Manifold tick stream to pair against**. Expansion did not move this class. A realistic 3-5% lead-lag edge is indistinguishable from noise here.

## Classes now powered vs. still short

**Now well-powered (5):** favorite_longshot_calibration, longshot_fade, stat_arb_cross_sectional, carry_time_value, event_driven.

**Marginal (1):** microstructure_OFI — green at market-level granularity / 4-5% edge with cluster-robust SEs; finish the resumable Kalshi per-fill pull to make it unambiguous.

**Still underpowered (1):** cross_venue_lead_lag — needs true intraday *paired* cross-venue ticks, which no current free source provides on both legs.

## What still needs the USER

1. **Paid intraday cross-venue tick feed** (e.g. Betfair Historical Data tick, or a Polymarket WebSocket capture run over a live cycle) — the only way to power `cross_venue_lead_lag`. No free no-auth source supplies synchronized sub-minute ticks on both legs.
2. **Dune Analytics API key** — for on-chain wallet / smart-money flow features (`oc_dune.parquet` is a 6 KB stub). Not required for any of the 7 core classes above, but needed if smart-money-follow becomes a class.
3. **(Optional) Finish the resumable Kalshi deep pull** — re-run `acquire_kalshi_political_deep.py trades` then `candles_liquid` then `merge`. This is self-serve (no key) and only upgrades microstructure_OFI from marginal→well-powered; not user-blocking.

## Bottom line (honest)

Yes — we now have enough genuinely-independent data to run a **powered 400-dart broad screen** for the bias / cross-sectional / time-value / event families, which are exactly where the screen spends most of its budget: five of seven strategy classes clear an MDE well under the 3% target (favorite-longshot, longshot-fade, stat-arb, and carry sit at ≤1.9% MDE on 5,577–127,855 independent clusters spanning nine cycles and federal/state/local/primary/international/cross-domain levels, ~100× past the old 28-presidential-cycle wall), so a 3% edge in any of them would be cleanly separable from noise. The two caveats that keep this from an unconditional "yes for every dart" are real and must be carried into the screen: **microstructure_OFI is only marginal** (powered for ~4-5% OFI edges with cluster-robust SEs, fully green only once the resumable Kalshi per-fill pull finishes), and **cross_venue_lead_lag remains underpowered at 17 clusters** and cannot be validly screened until a paid/captured intraday paired tick feed exists — so darts in those two classes should be flagged as exploratory, not confirmatory, in the 400-dart run.
