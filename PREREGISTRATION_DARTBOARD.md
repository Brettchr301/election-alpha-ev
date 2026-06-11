# PRE-REGISTRATION — Dartboard backtest harness

**Date:** 2026-06-05
**Scope:** the standardized "dartboard" backtest harness at `dartboard/`, used to
score MANY diverse election prediction-market strategy "darts" on a common,
leakage-guarded footing.

This document is the binding pre-registration for the **DISCOVERY vs HOLDOUT
split** and the **decision rules** the harness applies. It is written BEFORE any
dart is screened so that the split and the credibility gate cannot be reverse-
engineered to manufacture an edge. This project's entire history is fake edges
from leakage + multiple comparisons (an original "+35%/bet" was an artifact); the
harness exists to make that impossible.

---

## 1. The split: race-CLUSTER holdout (seeded, cycle-stratified)

**Unit of clustering = `race_key`** (a single race, e.g. `RACE|2022|GOVERNOR|AZ`).
Every daily quote, every venue, and both YES/NO sides of the same race fall in
the same cluster. A strategy can therefore NEVER train on one quote of a race and
test on another quote of the same race.

- **HOLDOUT = a fixed 25% of clusters**, drawn ONCE with a fixed seed
  (`SEED = 20260605`), **stratified by election cycle** so each cycle contributes
  ~25% of its clusters to the holdout.
- **DISCOVERY = the remaining 75% of clusters.** This is the ONLY data that
  screening, tuning, and refinement may ever see.
- Assignment is **deterministic and order-independent**: each cluster is assigned
  a stable hash `sha256(SEED | race_key) -> uniform[0,1)`, and within each cycle
  the lowest-hash 25% of clusters become holdout. Re-running on a reordered or
  superset cluster list reproduces the same assignment for existing clusters.
- Singleton cycles (1 cluster) go to discovery (cannot split a single cluster).
- The split is **persisted** to `dartboard/split.parquet`
  (`race_key, cycle, split`). Every dart reads this identical file via
  `dartboard.data.load()`. Rebuild only via `python dartboard/split.py`; do NOT
  re-seed or re-draw it.

### Realized split (built 2026-06-05)

Total clusters: **940**  →  **discovery = 706**, **holdout = 234 (24.9%)**.

| cycle | discovery | holdout |
|------:|----------:|--------:|
| 2018 | 12 | 4 |
| 2019 | 3 | 1 |
| 2020 | 8 | 2 |
| 2022 | 28 | 10 |
| 2023 | 5 | 2 |
| 2024 | 326 | 108 |
| 2025 | 116 | 38 |
| 2026 | 208 | 69 |

> **Binding-constraint caveat (carried from prior verdicts):** the truly
> independent, *resolved & competitive* race count is far smaller than 940 market-
> rows; most rows are 2024/2025/2026 and many are lopsided. Treat the cluster
> count as an UPPER bound on effective sample size. Do not over-read any dart with
> few clusters in its CI.

## 2. Walk-forward (temporal strategies)

Temporal darts may additionally use **expanding-window walk-forward by cycle**
(`dartboard.split.walk_forward_folds()`): train on all cycles `< C`, test on
cycle `C`. Walk-forward is applied **within discovery** for tuning; the holdout
clusters remain held out regardless.

## 3. Holdout protocol (NEVER touch during screening)

- The leaderboard CLI (`dartboard/run.py`) runs darts on **discovery only** by
  default.
- The holdout is consumed **once**, deliberately, only AFTER a dart is finalized
  on discovery, via `python -m dartboard.run --split holdout`. This is a logged,
  irreversible action: re-tuning after seeing holdout invalidates the holdout.

## 4. Scoring rules (fixed in advance)

All darts are scored identically by `dartboard/score.py`:

- **Settlement:** positions are HELD TO RESOLUTION. YES pays \$1 if
  `resolved_outcome==1` else \$0; NO pays \$1 if `resolved_outcome==0` else \$0.
- **Fees:** per-venue via `historical/fees.py` (Kalshi `0.07·p·(1−p)`,
  Polymarket politics `0.04·p·(1−p)` + Polygon gas floor, PredictIt 10% profit +
  5% withdrawal on wins, Manifold \$0 play-money). No maker rebates credited.
- **Slippage:** default **0.5¢** worse fill on the side bought (`--slippage`).
- **Execution lag:** default **1 minute** re-price (`--lag-min`); if the on-chain
  fill tape covers the market, the effective fill is the next fill within the lag
  window, else the quote is used **unchanged** (no free lunch from lag).
- **Inference:** **CLUSTER-ROBUST** 95% CI on net EV/trade via a **block
  bootstrap that resamples whole `race_cluster`s** (NOT individual trades),
  because trades within a race share one outcome and are not independent. Naive
  per-trade SEs are forbidden.
- Reported per dart: net & gross EV/trade, win rate, Brier skill vs base rate,
  CLV, mean fee, cluster-robust CI95, cluster SE.

## 5. Leak kill-switch: outcome-relabel placebo

`dartboard/stats.py` runs an **outcome-relabel placebo** (mirroring
`backtest/placebo_permutation.py`): resolved labels are permuted WITHIN cycle at
the market level, the dart's OWN `generate_trades` + scoring are re-run on the
shuffled world, and the null distribution of net EV/trade is collected.

- A harness/decision **LEAK** is flagged (`placebo_leak_suspected`) when a
  materially positive true EV is **reproduced under random labels** (the null
  mean fails to move away from the true EV). A leak-free dart's null moves away
  from its true EV.
- The one-sided placebo p-value `P(null ≥ true)` is recorded per dart.

> Note: a directional favorite-buyer will show a strongly NEGATIVE placebo null
> (favorites stop winning under shuffle) and thus a tiny placebo p — that reflects
> **market calibration, not tradeable edge**. Hence the credibility gate below.

## 6. Multiple-testing control + CREDIBILITY GATE

Once many darts are scored, `bh_adjust()` applies **Benjamini-Hochberg** at a
target FDR (default 0.10) across the darts' placebo p-values, returning q-values
and a rejection mask.

A dart is declared **CREDIBLE** only if **BOTH**:
1. its **cluster-robust 95% CI on net EV/trade EXCLUDES 0** (positive lower
   bound), **AND**
2. it **survives the placebo under Benjamini-Hochberg** (`bh_passes_placebo`).

Placebo-significance ALONE is insufficient (it can just mean "favorites win").
This conjunctive gate is the pre-registered bar for calling any dart real.

## 7. Reference / sanity darts (must behave as stated)

- **`naive_close_forecast`** (buy YES at T-7 when price>0.5): MUST reproduce the
  known **null** — net EV/trade ≈ 0 with a cluster-robust CI that **spans 0** →
  NOT credible. If it ever shows large positive net EV, the harness is leaking.
- **`favorite_longshot_v0`** (buy YES in [0.80,0.97], buy NO when YES-price in
  [0.03,0.20], T-7, fee-free politics only): a directional bias probe; expected
  to be underpowered on the sparse fee-free (PredictIt) subset.

## 8. What this pre-registration forbids

- Re-seeding / re-drawing the split to change which clusters are holdout.
- Computing CIs clustered by trade instead of by `race_cluster`.
- Reporting a dart as credible on placebo-p alone (CI-excludes-0 is mandatory).
- Touching the holdout during screening/tuning, or re-tuning after a holdout run.
- Dropping fees, slippage, or lag to inflate EV.
