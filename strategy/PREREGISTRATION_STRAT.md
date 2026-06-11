# PRE-REGISTRATION — Directional Strategy Search on Resolved Election Prediction Markets

**Status: FROZEN. Written 2026-06-05 BEFORE any backtest is run.**
Companion machine-readable grid: `config/strat_grid.json` (authoritative for exact param values).
This document and the JSON must agree; the JSON wins on numeric specifics.

---

## 0. Mission and what counts as a result

Find a systematic **DIRECTIONAL** trading strategy — entry/exit rules + holding period + sizing — on
resolved election prediction markets that has **REAL, fee-surviving, OUT-OF-SAMPLE,
data-snooping-CORRECTED, positive risk-adjusted EV** — **or prove none exists.**

- This is **NOT arbitrage** and **NOT "beat the closing line"** (both already tested NULL elsewhere in this project).
- It tests whether **PRICE-PATH PATTERNS over a holding period** are exploitable.
- **"Best holding period / best timeline" = best AFTER out-of-sample evaluation and multiple-testing
  correction — NEVER best in-sample.**
- **A NULL result is a valid, reportable success.** Honesty over optimism. Never fabricate.

**Overfitting is the enemy.** Every number reported as "the result" comes from a held-out cycle,
after the snooping correction over the full pre-registered trial count.

---

## 1. Data (frozen)

- Panel: `./historical/resolved_markets_expanded.parquet`
- 456,461 rows; 24,674 markets; one row per (market_uid, as_of) with the YES `price` and the realized `outcome`.
- **Daily** granularity → fine for holding periods of **days-to-weeks** (intraday is out of scope here;
  re-test later on the fine-grain / on-chain data being collected separately — noted, not blocking).
- `as_of` range 2018-01-01 → 2026-03-19. Real-money venues only: **predictit, polymarket**
  (`is_play_money` filtered out). Verified `corr(price, outcome) = +0.80`, leakage-clean.
- `election_date` / `resolution_date` present for ~56% of rows (9,558 markets). Families that need them
  (F2, F5, F6) run only on rows where they are non-NaT.
- Outcome base rate ≈ 16% YES (fat-tailed; matters for short-longshot tail risk).

**The `outcome` column is used ONLY to compute realized PnL at settlement. It NEVER enters any
entry signal, exit rule, or parameter choice.** No decision at time `t` may use any data with `as_of > t`.

---

## 2. Fees (frozen) — applied on ENTRY and EXIT

Reuse `./historical/fees.py`. Per-venue, taker role
(conservative; maker rebates not credited).

- **polymarket**: parabolic taker fee `0.04 * size * p*(1-p)` on **both** entry and exit, plus a
  Polygon gas floor of $0.01 per leg (`round_trip_cost('polymarket', ...)`).
- **predictit**: no per-trade fee; **10% on net profit + 5% on withdrawal** via the predictit branch of
  `round_trip_cost`.
- **Capital lockup**: net return is **annualized by the holding period** so that, e.g., +2% over 60 days
  is not scored equal to +2% over 3 days. Every comparison and the Sharpe use return-per-unit-time.

---

## 3. The six pre-registered strategy families

Each family = **param grid × sizing {flat, fractional-Kelly} × exit options**. Exact values are in
`strat_grid.json`. Combo counts are the **leaf counts** below and are FROZEN.

### F1 — Favorite-longshot bias  →  **32 combos**
- **Entry:** at first `as_of` where `price >= threshold` (long_favorite), or `price <= 1-threshold` buying
  the complement (short_longshot).
- **Exit:** hold-to-resolution.
- **Grid:** threshold ∈ {0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95} (8) × side {long_favorite,
  short_longshot} (2) × sizing {flat, frac_kelly} (2) = **32**.

### F2 — Time-to-resolution / convergence  →  **144 combos**  *(needs election_date)*
- **Entry:** at the `as_of` nearest to `election_date − entry_T_days`, on the conviction side per a
  threshold band (favorite: `price >= band`; underdog: `price <= 1-band`).
- **Exit:** hold-to-resolution OR exit at the next inner T-k checkpoint.
- **Grid:** entry_T ∈ {60,30,14,7,3,1} (6) × side {favorite,underdog} (2) × band {0.55,0.70,0.85} (3) ×
  exit {hold_to_res, exit_inner_Tk} (2) × sizing (2) = **144**.
- Tests whether price drifts predictably toward 0/1 as resolution approaches.

### F3 — Momentum  →  **192 combos**
- **Entry:** at `as_of t` where `price[t] − price[t−L] >= m` (follow up-move long; symmetric down-move
  via complement).
- **Exit:** fixed holding `H` days OR reversal stop (price retraces through entry).
- **Grid:** L ∈ {3,7,14,30} (4) × m ∈ {0.05,0.10,0.20} (3) × H ∈ {3,7,14,30} (4) ×
  exit {fixed_H, reversal_stop} (2) × sizing (2) = **192**.

### F4 — Mean-reversion / overreaction  →  **108 combos**
- **Entry:** at `as_of t` where `|price[t] − price[t−L]| >= m`; take the **opposite** side (fade).
- **Exit:** partial reversion (price recovers a set fraction toward the pre-move level) OR fixed `H`.
- **Grid:** L ∈ {1,3,7} (3) × m ∈ {0.05,0.10,0.20} (3) × H ∈ {3,7,14} (3) ×
  exit {partial_revert, fixed_H} (2) × sizing (2) = **108**.

### F5 — Carry / stale-price near resolution  →  **36 combos**  *(needs resolution_date)*
- **Entry:** at `as_of t` where price stayed within `eps` over a window `W` (max−min ≤ eps) AND
  `days_to_resolution <= D`; take the favored side.
- **Exit:** hold-to-resolution.
- **Grid:** W ∈ {7,14,30} (3) × eps ∈ {0.02,0.05} (2) × D ∈ {14,7,3} (3) × sizing (2) = **36**.

### F6 — Calendar / event window  →  **72 combos**  *(CONDITIONAL — see below)*
- **Entry:** at `as_of` nearest `event_date + window_offset`; follow or fade prior drift.
- **Exit:** fixed holding `H` days.
- **Grid:** offset ∈ {−7,−3,−1,1,3,7} (6) × side {follow,fade} (2) × H ∈ {3,7,14} (3) × sizing (2) = **72**.
- **Conditional rule:** F6 runs **only if event dates are derivable** (from the panel or an external
  joinable source). If not derivable, **F6 is dropped** and the trial count falls to 512.
  The include/exclude decision is made and recorded **before looking at any F6 EV.**

### Sizing options (apply to all families)
- **flat**: fixed unit notional (1 unit) per position.
- **frac_kelly**: quarter-Kelly cap (f ≤ 0.25). The edge used for Kelly is estimated on the **train
  cycles ONLY**, never on the held-out cycle.

---

## 4. TOTAL TRIAL COUNT (frozen — drives the snooping correction)

| Family | Combos |
|---|---|
| F1 favorite-longshot | 32 |
| F2 time-to-resolution | 144 |
| F3 momentum | 192 |
| F4 mean-reversion | 108 |
| F5 carry/stale | 36 |
| F6 calendar/event (conditional) | 72 |
| **TOTAL with F6** | **584** |
| **TOTAL without F6** | **512** |

**Trial count N = 584** if F6 event dates are derivable, else **512**. This N is the universe size for
White's Reality Check / Hansen's SPA and the trial count `N` in the Deflated Sharpe Ratio. **It is frozen
here, before any backtest.** No combo may be added, removed, or widened afterward without a new
versioned pre-registration that resets N.

---

## 5. Validation plan (frozen)

### 5.1 Walk-forward by cycle
Cycles ordered: 2018, 2020, 2022, 2024 (federal even-years; off-years 2019/2023/2025 bucketed to the
nearest preceding even-year so nothing leaks forward).

| Train | Test (held-out) |
|---|---|
| 2018 | 2020 |
| 2018, 2020 | 2022 |
| 2018, 2020, 2022 | **2024 (final holdout)** |

Params (and the frac-Kelly edge) are tuned **only** on train cycles; reported EV is **only** the
held-out cycle. **No in-sample number is ever reported as the result.** 2026 (partial/unresolved) is excluded.

### 5.2 Fees
On **entry and exit** via `fees.py` (Section 2), with capital-lockup annualization.

### 5.3 Data-snooping correction across all N trials
A combo is a **candidate only if it survives ALL THREE** on the held-out cycle:
1. **White's Reality Check** — stationary bootstrap (Politis–Romano), B = 5000, block mean length 10,
   universe size = N.
2. **Hansen's SPA** — consistent variant, studentized, B = 5000.
3. **Deflated Sharpe Ratio** (Bailey & López de Prado 2014) — using trials = N, the variance of trial
   Sharpes, and the return skew/kurtosis and track length.

Report the **number of combos tried** and the **corrected significance** for each test.

### 5.4 Placebo (leak detector)
Shuffle `outcome` labels within `race_group_id` (preserve price paths, destroy the price→outcome link),
1000 shuffles. **Every family's mean net EV must collapse to ~0** (95% CI contains 0). Any persistent
nonzero EV under placebo ⇒ the engine leaks ⇒ **HALT and fix before trusting any real result.**

### 5.5 Jackknife by cycle and office
Recompute the held-out EV leave-one-cycle-out and leave-one-office-out. **The winner must stay positive
after dropping its single best cycle AND its single best office.** A winner driven by one cycle or one
office is **REJECTED** (the mission explicitly forbids a one-cycle/one-office winner).

### 5.6 Risk metrics (primary objective is risk-adjusted, not raw EV)
- **Sharpe** — annualized on per-trade net returns, lockup-adjusted.
- **Max drawdown** — on the cumulative net-equity curve, per cycle and pooled.
- **Tail** — 5% CVaR of per-trade net return, worst single-trade loss, left-tail skew
  (critical for the fat-tailed losses of short-longshot strategies).
- Selection objective = **Deflated Sharpe**, not raw EV.

---

## 6. Integrity rules (frozen)

1. **Nothing depends on outcomes.** `outcome` is used only for settlement PnL, never in a signal or a
   param choice.
2. **No look-ahead.** Decisions at `as_of t` use only `as_of <= t`.
3. **The grid is FROZEN.** No family, value, threshold, or sizing option may be added/removed/widened
   after a backtest. Changes require a new versioned pre-registration and reset the trial count N.
4. **Honesty over optimism.** A NULL result (nothing survives correction OOS) is a valid success and
   must be reported as such. Never fabricate.

---

## 7. Execution order (no result may be inspected out of order)

1. Build the backtest engine against this grid.
2. **Run placebo first** — confirm EV collapses to ~0. If not, halt and fix.
3. Walk-forward train→test per Section 5.1; collect the full N-trial Sharpe/EV matrix on held-out cycles.
4. Apply Reality Check + SPA + DSR over the full N.
5. Jackknife survivors by cycle and office.
6. Report: trial count N, corrected p-values, per-cycle/per-office breakdown, risk metrics — or NULL.
