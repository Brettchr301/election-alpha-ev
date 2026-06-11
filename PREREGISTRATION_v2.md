# PRE-REGISTRATION v2 — Election Prediction-Market EV Backtest

**Status: FROZEN 2026-06-05, BEFORE any PnL was computed. Supersedes v1 (`PREREGISTRATION.md`).**
**Machine-readable twin:** `config/backtest_config_v2.json` — the backtester reads that file; this doc is the prose specification of the same frozen decisions.

The single question: **would a prediction-market betting strategy on US elections produce
positive expected value with real money, after realistic fees?** The honest answers
"no edge after fees" and "insufficient evidence" are pre-accepted as valid outcomes.
**Nothing in this pre-registration depends on realized outcomes.**

All counts below are **provable from disk** — `data/features_v2.parquet`,
`data/market_outcomes_v2.parquet`, re-asserted by `verify_v2.py` (clean-shell exit 0,
2026-06-05). This version is built on the **unified, leak-free** dataset and fixes the
four v1 defects (base-rate placebo failure, lookahead, wrong contract side, cross-venue dupes).

---

## 0. Provable n (the gate everything hangs on)

From the unified real-money set (Manifold play-money — 3 markets — excluded):

- **815** real-money resolved canonical markets usable for one bet each at a leak-free **T-7** decision.
- Robustness horizons: **T-1 = 912**, **T-30 = 660**.
- **940** unique canonical winner-resolving races total (one contract each).
- Unique races per cycle (T-7): **2018=16, 2019=4, 2020=10, 2022=37, 2023=3, 2024=351, 2025=132, 2026=262.**
- Unique races per office (T-7): **PRIMARY=540, PRESIDENT=141, SENATE=69, GOVERNOR=44, HOUSE=13, SENATE_CONTROL=5, HOUSE_CONTROL=3.** Core electoral (non-PRIMARY) = **275**.
- Real-money per platform (T-7): **polymarket=760, predictit=35, polymarket_gh=20.**
- **Power is cycle-clustered** — 2024 alone is 351 of 815 races (mostly Polymarket presidential-primary candidate markets). Effective independent units are closer to the **8 cycle blocks** (and far fewer for the 275 non-PRIMARY core races) than to 815 bets. **No usable Kalshi history exists (n=0).** Kalshi fees frozen for completeness only; no Kalshi bets.
- **Contract-match sign gate (provable):** `corr(decision_price, label)` at T-7 = **+0.8499**, inside the required **[+0.70, +0.90]** band (naive accuracy 0.9313). This is asserted BEFORE any PnL. (v1 was −0.17 — the wrong contract side.)

---

## 1. Decision time

- **Primary decision horizon: T-7** (7 days before election).
- Robustness horizons reported but NOT headline: **T-30, T-1.**
- T-7 is late enough for liquid, informative prices yet early enough to be a realistic
  actionable entry and to avoid the near-resolution price collapse that manufactures fake edge.
- `decision_price` = the last leak-free YES price with `as_of <= election_date − horizon`;
  `decision_time` = that quote's `as_of`. **Every `decision_time` strictly < `election_date`**
  (asserted in build; min margin ≥ 1 day, median 7 days; re-asserted before any PnL).

## 2. The EV metric — SKILL vs the market, no base-rate floor (the v1 fix)

This is the heart of v2. The metric measures skill **relative to the market-implied fair
value**, so a model that merely restates the price earns nothing.

For each bet, with `market_p = decision_price`, `model_p` from the walk-forward model, and
resolved label `y ∈ {0,1}`:

```
s    = model_p − market_p                 (signed, edge-proportional position)
gross = s · (y − market_p)                (PnL = position × market-relative surprise)
fee   = fee_roundtrip(platform) · |s|     (cost ∝ size of the position taken)
net   = gross − fee
```

- **No-skill control:** if `model_p == market_p` then `s == 0`, so `gross == 0` and
  `net == 0` **EXACTLY.** The metric carries **NO base-rate floor**. `verify_v2.py` asserts
  `control_noskill_net_ev == 0.0` (`|EV| < 1e-12`); the backtester re-asserts this BEFORE
  trusting any positive number.
- **Why this fixes v1:** the v1 rule "buy cheap YES, side from a price filter" mechanically
  re-injected the ~80% base rate (a faithful market's cheap YES still wins often), so the
  placebo never collapsed. Here, only **correctly-signed disagreement with the price** is
  rewarded; the base rate is netted out by the `(y − market_p)` term and the `s`-proportional
  sizing.

## 3. Entry rule

At each horizon, for each canonical market:

1. Compute `model_p` from the walk-forward model (Section 5).
2. Position `s = model_p − market_p`. **Bet sized proportional to `s`** (continuous, signed):
   `s > 0` ⇒ long YES; `s < 0` ⇒ short YES (long NO).
3. PnL per Section 2. **One bet per canonical market per horizon.**
4. **Optional activation threshold `τ` on `|s|`:** below `τ` the position is set to 0.
   **Primary `τ = 0`** (pure edge-proportional sizing — the no-skill model nets exactly 0).

**Activation thresholds tested:** `{0.00, 0.02, 0.05, 0.10}` (abs prob on `|s|`); **primary = 0.00.**
The others are a sensitivity curve. **No hard price cutoff** — deep-longshot behavior is
examined via the favorite-longshot SECONDARY segment (Section 7), not excluded, so that test
stays unbiased.

## 4. Per-platform FIXED fee / slippage (frozen, conservative)

No historical spread/volume exists, so costs are **fixed constants**, applied as
`fee_roundtrip · |s|` per bet (matching the proven metric). Default sensitivity anchor
**0.015** (the `verify_v2` fee).

| Platform | Effective drag modeled | Slippage | `fee_roundtrip` |
|---|---|---|---|
| **Polymarket** (incl. `polymarket_gh`) | ~2% taker+gas | 1% | **0.03** |
| **PredictIt** | 5% profit + 10% withdrawal ⇒ flat haircut | 1% | **0.06** |
| **Kalshi** | ~1% taker | 1% | **0.02** (no data → unused) |
| **Manifold** | play money | — | **excluded from real EV** |

**Fee sensitivity grid:** `{0.015, 0.03, 0.06}`. PredictIt's 5%-profit + 10%-withdrawal
structure is simplified to a flat **0.06** drag on `|s|` — conservative.

## 5. Models (and the null)

Edge is always `s = model_p − market_p`. Forbidden inputs (hard-enforced):
`label, winner_party, winner_name, yes_label, question`.

- **`market_null` (H0):** `model_p = market_p` ⇒ `s ≡ 0` ⇒ `net ≡ 0` EXACTLY. The
  efficient-market null and the no-skill control. If only this is supportable: **"no edge."**
- **`logit_walkforward` (PRIMARY):** L2 logistic regression on price/time/cross-platform
  inputs (`decision_price, consensus_price, consensus_spread, drift_7d, drift_30d, vol_30d,
  n_quotes_30d, hours_since_quote, days_to_resolution`), target `label`, standardized inputs,
  `C ∈ {0.1, 1.0}`. `decision_price` is an input, so the model can only **add** information
  beyond the price; degenerating to identity reduces it to the null (`s → 0`).
- **`fundamentals_logit_walkforward` (robustness):** adds MIT/Harvard state-return
  fundamentals (`state_pres_margin_prior, state_pres_trend_2cyc, partisan_lean_vs_nat,
  nat_pres_margin_prior, turnout_change, pres_incumbent_party_D, is_pres_on_ballot`),
  evaluated only on the fundamentals-joined subset (`has_fundamentals == true`, 734 rows).
  Same significance gates; **not** the headline.

## 6. Walk-forward scheme

**Leave-one-cycle-out, expanding chronological window.** For test cycle C, the model is fit
only on cycles strictly earlier than C. The earliest cycle (**2018**) has no training data, so
its bets use **`market_null` only** (`s = 0`). No future cycle informs any bet; no within-cycle
peeking. Cycle order: **2018 → 2019 → 2020 → 2022 → 2023 → 2024 → 2025 → 2026.**

## 7. Secondary segments (bounded + multiple-testing correction)

A **bounded, pre-registered** list. Each segment partitions the **T-7 provable set** into
mutually-exclusive cells, evaluated with the SAME EV metric, SAME walk-forward model, SAME
cluster-block bootstrap. **None of this was chosen from outcomes.**

| Segment | Cells | # cells |
|---|---|---|
| **office** | PRIMARY, PRESIDENT, SENATE, GOVERNOR, HOUSE, SENATE_CONTROL, HOUSE_CONTROL | 7 |
| **horizon** | T-30, T-7, T-1 | 3 |
| **favorite_longshot_bucket** (on `market_p`) | longshot `p<0.10`, mid `0.10–0.90`, favorite `p>0.90` | 3 |
| **platform** | polymarket, predictit, polymarket_gh | 3 |

**Total secondary tests = 16, treated as ONE family (m = 16).**

- **Correction (PRIMARY):** **Benjamini–Hochberg (BH) FDR at q = 0.05.**
- **Correction (cross-check):** **Bonferroni at α = 0.05**, reported alongside.
- **p-value source:** cluster-block bootstrap one-sided p that mean net PnL/bet ≤ 0.
- **Decision:** a segment is claimed positive-EV **only if** its BH-adjusted p < 0.05 **and**
  its cluster-block-bootstrap 95% CI lower bound > 0. A segment that wins only before
  correction is reported as **"not significant after multiple-testing correction."**
- **No cherry-picking:** the overall T-7 headline verdict (Section 8) does **not** depend on
  any segment search; segments are exploratory and corrected.

## 8. Significance plan & power

- **Primary metric:** mean **net PnL per bet** (skill-PnL units), reported **PER CYCLE —
  never pooled into one naive t-test.** Per (cycle, platform) where n permits.
- **CI method:** **cluster-block bootstrap** — resample whole cycles **with replacement**
  (block = cycle) to preserve within-cycle outcome clustering; **10,000** resamples; **95%
  percentile CI.** `seed = 20260605`.
- **Placebo gates (run BEFORE any positive number is trusted):**
  1. **No-skill control:** `model_p = market_p` must net **exactly 0** (`|EV| < 1e-12`).
  2. **Label-shuffle null:** shuffle `y` holding `(model_p, market_p)` fixed, **within each
     cycle** (preserves per-cycle base rate), 2000 shuffles; the true EV must lie **above**
     the null band. A non-zero null **mean** here is the deterministic `−E[s·m]` drift of the
     metric, **not** a re-injected base rate (contrast v1, whose null moved with `mean(y)`).
- **Not-one-cycle guard (mandatory):** jackknife by cycle — recompute the headline with each
  single cycle removed. If removing any one cycle drives the 95% CI lower bound ≤ 0, the edge
  is cycle-concentrated and **NOT** claimed as robust. (2024 = 351/815 T-7 races, so this is
  required.)
- **Decision rule — declare POSITIVE EV only if**, at **T-7 / τ=0 / `logit_walkforward` /
  `flat_proportional`:** (a) no-skill control nets exactly 0, **and** (b) true EV is above the
  within-cycle label-shuffle null band, **and** (c) the cluster-block-bootstrap 95% CI lower
  bound on mean net PnL/bet > 0, **and** (d) the not-one-cycle guard holds. Otherwise report
  **"no edge after fees"** or **"insufficient evidence."**
- **Power (pre-stated):** 815 cycle-clustered bets across 8 cycles, but 2024 alone is 351, and
  the down-ballot/midterm cycles are small (2018=16, 2020=10, 2022=37). Effective independent
  units are closer to the **8 cycle blocks** (far fewer for the 275 non-PRIMARY core races)
  than to 815 bets. This detects only a moderate-to-large net edge; wide CIs and an
  "insufficient evidence" verdict are pre-accepted — a stated constraint, not a post-hoc excuse.

---

## Frozen-decision checklist

- [x] Built on the unified leak-free dataset; provable n = 815 (T-7), 940 unique races
- [x] Decision time fixed (T-7 primary; T-30/T-1 robustness; `decision_time < election_date`, min margin ≥ 1d)
- [x] EV metric fixed — skill-vs-market, no-skill control nets EXACTLY 0 (base-rate floor removed)
- [x] Entry rule fixed (edge-proportional sizing `s = model_p − market_p`; τ activation {0,0.02,0.05,0.10}, primary 0)
- [x] Per-platform fixed fees fixed (PM 0.03 / PI 0.06 / Kalshi 0.02 / Manifold excl.; sensitivity {0.015,0.03,0.06})
- [x] Models fixed (null = identity; primary = logit_walkforward; fundamentals robustness)
- [x] Stake sizing fixed (flat_proportional primary; 0.25-Kelly capped 5%)
- [x] Walk-forward fixed (leave-one-cycle-out, expanding, 2018=null-only, 8 cycles)
- [x] Secondary segments fixed & BOUNDED (16 tests) with BH-FDR (Bonferroni cross-check)
- [x] Significance fixed (per-cycle cluster-block bootstrap 95% CI, seed 20260605)
- [x] Placebo gates fixed (no-skill control == 0; within-cycle label-shuffle null)
- [x] Not-one-cycle jackknife guard fixed (2024 dominance neutralized)
- [x] Contract-match sign gate (corr T-7 +0.85 in band) + dedup gate asserted before any PnL
- [x] Power stated honestly for cycle-clustered n
- [x] Backtester required to READ `config/backtest_config_v2.json`; nothing depends on outcomes
