# election-alpha-ev — a rigorous NO-GO

A validation harness for election prediction-market strategies whose headline result is an
**honest negative**: an apparent **+35%-per-bet** edge was proven to be an artifact, and a
second, much larger screen of 746 strategy variants found that the only statistically real
signal is **untradeable**. Final verdict: **NO-GO — do not bet.**

**No real money was ever used.** This is paper-only research into validation methodology.
Nothing here is betting or investment advice.

---

## Why publish a negative result?

Most "I found an edge in prediction markets" write-ups stop at the backtest with the
exciting number. This project is the opposite: the interesting part is the machinery that
*killed* the exciting number. The methodology — placebo strategies, pre-registration,
holdout confirmation, Benjamini–Hochberg multiple-testing correction, cluster-robust
confidence intervals — is the showpiece. The verdict documents what each gate caught.

## What was tested

Can any systematic strategy extract positive expected value, net of fees, from US election
prediction markets (Polymarket, Kalshi, PredictIt, and related venues), using resolved
historical markets? Strategy families included favorite–longshot calibration, cross-venue
lead–lag, carry/term-structure, mean-reversion/momentum, microstructure/order-flow,
event-driven, market making, stat-arb, ML calibration, and cross-domain transfer
(see `STRATEGY_CATALOG.json` and `STRATEGY_REGISTRY.json` for the full pre-registered menu).

## The validation methodology

Every candidate edge had to clear ALL of these gates before being believed:

1. **Pre-registration** (`PREREGISTRATION*.md`) — decision rules, primary cells, and
   kill-switch criteria written down before results were computed.
2. **Placebo / permutation tests** — shuffle outcome labels (within cycle/horizon strata,
   or within clusters) and re-run the *identical* pipeline. A leak-free EV metric must
   collapse to ~0 under the null. Deliberate placebo strategies were also run as darts.
3. **Leakage audit** (`backtest/leakage_audit.py`) — no lookahead (decision time strictly
   before resolution), no settlement prices leaking into features, no label-correlated
   inputs, no duplicate markets.
4. **Cluster-robust inference** — bets within an election cycle (and within an event
   cluster) are not independent. All CIs are cycle-block bootstrap / cluster-robust; the
   honest significance test treats each cycle as one unit.
5. **Multiple-testing correction** — Benjamini–Hochberg at FDR = 0.10, applied globally
   across all 746 scored strategy variants ("darts"), not per family.
6. **Dartboard screen → refine → holdout confirm** — a broad cheap screen over the
   discovery partition, refinement of survivors, then a single confirmatory pass on a
   never-touched holdout partition with frozen scorer/stats/placebo code
   (`dartboard/`, `holdout_confirm.py`).
7. **Power analysis** (`DATA_SUFFICIENCY.md`) — minimum detectable effects computed per
   strategy class, so a null can be distinguished from "underpowered."

## Round 1: the +35%/bet edge that wasn't

The first backtest produced a seductive headline: **net EV/bet = +0.3521** (n = 38,
walk-forward logit, T-7 horizon). The adversarial audit (`VERDICT.md`) dismantled it:

- **The placebo did not collapse.** Permutation null mean was **+0.19 to +0.26** per bet,
  not ~0 — the metric itself manufactured EV. The strategy bought YES at mean entry 0.330
  on contracts that won 80% of the time; randomizing winners still paid +0.26/bet. A
  base-rate / cheap-side accounting floor, not skill.
- **A price→label sign bug.** `corr(decision_price, contract_label)` was **−0.17** (a
  faithful book shows +0.7 to +0.9); naive "price > 0.5 → YES" accuracy was **0.41 —
  worse than a coin flip**. The recorded price did not face the labeled contract; the
  model's "edge" was partly it undoing a broken sign.
- **Duplicate races.** 38 bets covered only **28 unique races**; 10 races were
  double-counted across venues, several with contradictory labels. **46% of the net PnL**
  came from contradictory-duplicate races.
- **One-cycle concentration.** **2022 alone was 87.9% of total PnL**; 2020 was 0-for-5.
- **Not significant honestly.** Cluster-level test (cycle = unit): t = 1.365,
  **p = 0.27**. Cycle-block bootstrap 95% CI = **[−0.187, +0.464]** — straddles zero.

**Verdict: NO-GO.** The "+35%/bet" was an artifact stack, not alpha.

## Round 2: repair everything, re-test — a clean null

All round-1 defects were fixed (`REPAIR_REPORT.md`, v2 pipeline): canonical
one-contract-per-race dedup (912 races, 0 duplicate groups), contract-match sign verified
(+0.85 at T-7), and a skill metric for which a no-skill model nets exactly 0 by
construction. Result (`VERDICT_v2.md`):

- Placebo collapses **perfectly** on the no-skill control: null band [0, 0].
- Primary cell net EV/bet = **−0.000026** — zero. CI95 [−0.0033, +0.0020].
- No model beats the raw market price out of sample (market Brier 0.047, best of all
  models at every horizon). The only winning segment (GOVERNOR, raw p = 0.024) died under
  BH/Bonferroni (adj p ≈ 0.24–0.39).
- Powered: MDE ≈ 0.3–0.5%/bet, so this is a genuine null, not an underpowered one.

**The raw closing market price is the best available probability estimate.**

## Round 3: the dartboard — 746 darts, 133 survivors, 0 tradeable

A broad screen (`dartboard/`) scored 746 strategy variants on a discovery partition with
the full hardened gate (BH-significant at FDR 0.10 globally, placebo-clean, ≥20 clusters,
CI excludes zero, net EV > 0). **133 survived.** Re-run on the never-touched holdout with
frozen code, **114/133 confirmed** the literal statistical gate (`FINAL_VERDICT.md`).

Then the liquidity audit landed:

- Only **2.7%** of the politics target universe had a real two-sided order book at the
  recorded snapshot; the rest showed bid 0 / ask 1 (median spread = 1.00, the entire
  price range).
- Entries were modeled at the terminal `last_price` — a settlement-convergent print, not
  a quote — overstating the achievable price by **~3.5¢, larger than the entire edge**.
- Re-running the 109 confirming politics darts with a real-book liquidity gate:
  **1/109** nominally positive, and that one fails the power floor (16 < 20 clusters).

The favorite–longshot bias is statistically real in the data, but it lives entirely in
the untradeable 97% of the snapshot. **Verdict: NO TRADEABLE EDGE — NO-GO.**

## Repository layout

| Path | What it is |
|---|---|
| `dartboard/` | The screening harness: strategy engines, scorer (fees + slippage + lag re-price), cluster-robust stats, placebo machinery, leaderboards |
| `holdout_confirm.py` | Holdout confirmation driver (frozen scorer/stats/placebo) |
| `backtest/` | Round 1/2 backtests, placebo permutation tests, leakage audit, sensitivity analyses |
| `engine/`, `strategy/` | Prediction engines and strategy/edge-search code |
| `arb/`, `arb2/`, `historical/` | Cross-venue arbitrage detectors and historical-data audits (also NULL results) |
| `STRATEGY_CATALOG.json`, `STRATEGY_REGISTRY.json` | The pre-registered strategy menu (746 darts across 16 families) |
| `PREREGISTRATION*.md` | Pre-registered decision rules and kill-switch criteria |
| `VERDICT.md`, `VERDICT_v2.md`, `FINAL_VERDICT.md` | The adversarial verdicts, in order |
| `DATA_SUFFICIENCY.md` | Power analysis / minimum detectable effects |
| `ACQUISITION_PLAN.json`, `DATA_PLAN.json` | Data acquisition planning |
| `JOURNAL.md` | Decision/surprise/pain log kept during the build |

## Reproducing

The raw market data (~23 GB of resolved-market snapshots, candles, trades, and order
fills from Polymarket/Kalshi/Manifold/PredictIt public APIs) is **not** included in this
repository. The acquisition scripts (`acquire_*.py`, `collector_*.py`, `scripts/`) rebuild
the corpus from public endpoints into `data/`, after which the verdict documents contain
exact reproduction commands and (for round 2) the expected artifact MD5s.

## Lessons (the transferable part)

1. A placebo that does not collapse to ~0 invalidates the metric, no matter how good the
   backtest looks.
2. Verify `corr(price, label)` and naive price-accuracy *before* computing any PnL.
3. Pooled t-tests over clustered bets are anti-conservative; cluster by cycle/event.
4. BH-correct globally across everything you tried, not per family.
5. Surviving holdout is not enough: score against a price you could actually have been
   filled at. A terminal `last_price` in an empty book is not a quote.
6. Pre-register the kill-switch so you cannot negotiate with the result.

## Disclaimer

Research code, published for the methodology. No real money was used at any point.
Nothing in this repository is financial, betting, or investment advice. Several US
prediction-market activities are regulated or restricted by jurisdiction — know your
local rules.
