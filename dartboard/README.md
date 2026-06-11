# dartboard — standardized, leakage-guarded backtest harness

A common framework for throwing **many diverse strategy "darts"** at the election
prediction-market data and trusting the resulting leaderboard. Every dart is
scored identically — same pre-registered split, same fees, same slippage/lag,
same **cluster-robust** inference, same **outcome-relabel placebo** leak test, and
the same **Benjamini-Hochberg** multiple-testing control.

This project's history is fake edges from leakage + multiple comparisons. The
harness's whole job is to make that impossible. See
`../PREREGISTRATION_DARTBOARD.md` for the binding split + decision rules.

## Layout

```
dartboard/
  split.py        # pre-registered DISCOVERY/HOLDOUT race-cluster split -> split.parquet
  data.py         # clean loaders + joins -> DartData (panel, features, tape, xvenue)
  base.py         # Strategy ABC + trade-builder helpers + canonical schema
  score.py        # net EV after fees/slippage/lag + cluster-robust CI + Brier/CLV
  stats.py        # outcome-relabel placebo + Benjamini-Hochberg
  run.py          # leaderboard CLI -> leaderboard.json + leaderboard.md
  strategies/     # the darts (each = one Strategy subclass)
  split.parquet   # persisted split (race_key -> discovery/holdout)
```

## Quick start

```bash
cd .

# (1) build the split once (already built; rebuild only if data grows)
python dartboard/split.py

# (2) run the leaderboard on DISCOVERY (default darts = the two references)
python -m dartboard.run

# (3) run specific darts (module path or bare name in dartboard/strategies/)
python -m dartboard.run favorite_longshot_v0 naive_close_forecast

# (4) tune knobs
python -m dartboard.run --placebo 500 --slippage 0.005 --lag-min 1 --fdr 0.10

# (5) ONLY after finalizing on discovery, consume the holdout once (logged):
python -m dartboard.run --split holdout --placebo 0
```

Outputs: `dartboard/leaderboard.json` (full machine-readable record) and
`dartboard/leaderboard.md` (ranked human table).

## Writing a new dart

Create `dartboard/strategies/<your_dart>.py` with **exactly one** `Strategy`
subclass:

```python
import pandas as pd
from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

class MyDart(Strategy):
    name = "my_dart"
    description = "one-line description of the rule"
    requires_real_money = True   # harness drops play-money trades before EV

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        # NEVER read the holdout unless the runner passed split='holdout'.
        snap = data.at_horizon(split, horizon_days=7)   # one row/market @ ~T-7
        snap = snap[~snap["is_play_money"].astype(bool)]
        pick = snap[snap["yes_price"] > 0.6]            # your selection rule
        if pick.empty:
            return empty_trades()
        return trades_from_panel(pick, side="YES", size=1.0, strat_name=self.name)
```

Then: `python -m dartboard.run my_dart`.

### The data you get (`DartData`)

`data.panel` — daily price panel joined with outcomes + split. Key columns:

| column | meaning |
|---|---|
| `canonical_market_uid` | market id |
| `race_cluster` (==`race_key`) | **cluster key** — REQUIRED on every trade |
| `platform` / `venue` | raw platform / fee-model venue name |
| `is_play_money` | True only for Manifold |
| `fee_free_politics` | True when a politics ENTRY incurs $0 trading fee (PredictIt / play-money) |
| `office, state, cycle, election_date, as_of` | metadata |
| `yes_price` | YES price in [0,1] at `as_of` |
| `yes_label` | resolved YES outcome (0/1) |
| `split` | `'discovery'` / `'holdout'` |
| `days_to_resolution` | float days from `as_of` to `election_date` |

Helpers on `DartData`:
- `data.for_split(split)` / `discovery()` / `holdout()` — panel rows for a split.
- `data.at_horizon(split, horizon_days, tol_days=1.5)` — ONE row/market: the quote
  closest to `horizon_days` before resolution (the standard entry snapshot).
- `data.features_for_split(split)` — pre-built `features_v2` (decision_price,
  consensus_*, drift_7d/30d, days_to_resolution, fundamentals, ...) for ML darts.
- `data.onchain_fills` — per-FILL Polymarket tape (block_ts, price, size_usdc,
  side, shares, fee_usd_taker, outcome_won, pre_resolution) with `race_cluster`.
- `data.xvenue` — paired cross-venue snapshots (winp_a/b, yes_price_a/b, dt_minutes).

**Intraday (real) sources** — newly wired so darts can enter at a real
pre-resolution intraday quote, re-price the SAME book 1–2 min later for the
execution-lag test, and compute order-flow on real fills:
- `data.kalshi_candles` — Kalshi 1-min OHLC candles: `market_uid` (==`market_ticker`),
  `series_ticker`, `race_cluster`, `split`, `ts`, `yes_close`, `yes_bid`, `yes_ask`,
  `yes_mean`, `volume`, `open_interest`, `close_time`, `resolved_outcome`,
  `pre_resolution`. Real two-sided book.
- `data.kalshi_fills` — Kalshi per-fill tape: above + `size` (count), `taker_side`,
  `trade_id`, `signed_yes_flow` (taker buying YES → +size; buying NO → −size).
- `data.pm_fills` — Polymarket per-fill tape (fee-free venue): `market_uid`
  (conditionId), `race_cluster`, `split`, `ts`, `yes_price` (YES-normalized),
  `size`, `side`, `outcome`, `signed_yes_flow`, `resolved_outcome` (where the
  market is in the on-chain tape).
- `data.intraday_quotes('kalshi')` — unified intraday quote path (candles) used by
  the lag re-price.

**Clustering of intraday markets:** where a venue's market maps to a panel
`race_cluster` (PM conditionId/market_uid via the on-chain tape) it inherits the
panel's holdout split; where it does NOT (the Kalshi PRESPARTY*/POPVOTE*/etc.
tickers have no panel counterpart) **each market is its OWN cluster**
(`'<venue>::<market_key>'`, split=NaN, discovery-only by convention) so trades
still score with **honest** cluster counts.

### The trades you return (canonical schema — `base.TRADE_COLUMNS`)

One row per intended trade:

| column | required | meaning |
|---|---|---|
| `trade_id` | yes | unique id (helpers fill this) |
| `market_uid` | yes | `canonical_market_uid` traded |
| `race_cluster` | **yes** | the cluster (`race_key`) — drives cluster-robust CI + placebo |
| `entry_as_of` | yes | timestamp of the quote acted on |
| `entry_price` | yes | YES price observed at entry, [0,1] |
| `side` | yes | `'YES'` or `'NO'` (the side BOUGHT) |
| `size` | yes | contracts/shares (>0); use `1.0` for flat-unit |
| `venue` | yes | fee-model venue (`polymarket`/`predictit`/`kalshi`/`manifold`) |
| `resolved_outcome` | yes | market's resolved YES label (0/1) |
| `category` | optional | Polymarket fee category (default `politics`) |
| `is_play_money` | optional | play-money flag (auto-dropped if `requires_real_money`) |
| `cycle` | optional | election cycle (for walk-forward / stratified views) |

Use `trades_from_panel(rows, side, size, strat_name)` to build this frame from a
selected slice of `data.panel` (it fills `trade_id`, `venue`, `resolved_outcome`,
optional passthroughs). `validate_trades()` enforces the schema; `run.py` calls it
for you.

## How a dart is judged

`run.py` per dart:
1. `generate_trades` on **discovery** → canonical trades frame.
2. `score.score_trades`: net EV/trade after **fees** (`historical/fees.py`),
   **slippage**, **execution-lag** re-price (now using REAL intraday quotes —
   Kalshi 1-min candles / fills / Polymarket on-chain fills, keyed by
   `market_uid`), with a **cluster-robust** 95% CI (block bootstrap over
   `race_cluster`), plus win rate, Brier skill, CLV.
3. `stats.cluster_robust_t_p`: the **PRIMARY** significance test —
   `t = EV / cluster_se`, `df = n_clusters−1`, two-sided p (no SciPy; Student-t
   tail via regularized incomplete beta).
4. `stats.placebo_test`: outcome-relabel placebo, used **ONLY as a leak
   detector** (a veto). It reports the old `P(null≥true)` p for transparency but
   that value is **never** an input to credibility.
5. After all darts: `stats.bh_adjust` (Benjamini-Hochberg, FDR 0.10) across the
   **cluster-robust** p-values (step 3), not the placebo p.

### The credibility gate (post-pilot, 2026-06-05)

The pilot showed the old gate could be fooled: the old placebo statistic
`p = P(null_EV ≥ true_EV)` rewards **calibration, not edge** — a known-NULL
"buy-favorites" dart passed it because a calibrated market makes "favorites win"
reproducible only on the true labels. A calibrated-but-zero-edge dart with a
lucky lopsided all-wins sample could pass both that and a naive CI gate.

The gate is now a conjunction, with the placebo demoted to a veto:

```
credible  ==  BH_significant            # BH-reject on the cluster-robust t-test (FDR)
          AND NOT placebo_leak          # EV must COLLAPSE under outcome relabeling
          AND n_clusters >= MIN_CLUSTERS # power guard (default 20; --min-clusters)
          AND ci_excludes_zero          # cluster-robust 95% CI excludes 0
```

`placebo_leak` is flagged (→ REJECT) when the dart RETAINS its EV under random
labels, by EITHER rule:
- (a) `placebo_null_mean` is within ~1 `cluster_se` of `true_ev` (the null failed
  to move away from the true EV), OR
- (b) `|placebo_null_mean| ≥ 0.5·|true_ev|` with the **same sign** (half or more
  of the EV survives random labels).

**Sanity (must hold after every run):** `naive_close_forecast` and
`daily_meanrev_placebo` both come out **NOT credible** (the calibration artifacts
die — the former on `p_cr≈0.9`/CI-spans-0, the latter on the placebo-leak veto),
and a synthetic always-leak dart (one that reads the outcome to pick its side) is
caught by the placebo veto even though its t-stat and CI would otherwise pass.
The `lastmile_carry` n=3 dart now reads **insufficient-power**.

## Reference darts (sanity)

- `naive_close_forecast` — buy YES at T-7 when price>0.5. MUST reproduce the known
  **null** (net EV ≈ 0, CI spans 0 → not credible). A canary for leakage.
- `favorite_longshot_v0` — buy YES in [0.80,0.97], buy NO when YES-price in
  [0.03,0.20], T-7, fee-free politics only. Underpowered on the sparse PredictIt
  fee-free subset by design.

## Rules (don't break these — see PREREGISTRATION_DARTBOARD.md)

- Never read the holdout during screening; consume it once, deliberately, last.
- Always cluster by `race_cluster`, never by trade.
- Never re-seed/re-draw the split.
- The placebo is a **leak veto only** — never positive evidence. Significance is
  the cluster-robust t-test under BH; credibility also requires no placebo-leak,
  `n_clusters ≥ min_clusters`, and a CI that excludes 0 (see "credibility gate").
- Never drop fees/slippage/lag to inflate EV.
