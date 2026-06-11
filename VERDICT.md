# FINAL ADVERSARIAL VERDICT — election-alpha-ev

**Date:** 2026-06-05
**Verdict:** **NO-GO**
**Would I put real money on this?** **No — not one dollar, under any condition reachable with the current data.**

This verdict was produced by independently re-running the pipeline end-to-end from a
clean shell (engine -> backtest -> placebo) and re-deriving every headline number from
the on-disk ledger. Nothing below is taken on trust from prior agents; every figure was
reproduced. Where my independent computation differs from a prior claim, I report mine.

---

## 1. Does it run clean?

**Yes.** All three required stages re-ran exit-0 from a clean shell:

| Stage | Command | Result |
|---|---|---|
| Engine | `python engine/predict.py` | exit 0, wrote `data/predictions.parquet` (861 rows, 5 models) |
| Backtest | `python backtest/run_backtest.py` | exit 0, wrote `results.json`, `backtest_ledger.parquet` (1476 bets), `backtest_per_cycle.csv` |
| Placebo | `python backtest/placebo_permutation.py` | exit 0, re-fits model on shuffled labels, re-runs the IDENTICAL backtester functions |

Primary cell reproduced exactly: **net EV/bet = +0.3521, n = 38, gross +0.4087, fees 2.150.**

---

## 2. Did the placebo EV collapse to ~0?

**NO. THIS IS A FAIL.**

The placebo shuffles `contract_label` within each (cycle, horizon) stratum, re-fits the
walk-forward logit, and re-runs the exact backtester. A leak-free EV harness must give a
permutation null mean of ~0. It does not:

| Placebo channel | Null mean net EV/bet | True net EV/bet | Collapsed to 0? |
|---|---|---|---|
| **Fresh clean-shell re-run, 60-perm (this audit, seed 20260605)** | **+0.1920** | +0.3521 | **NO** (true inside null, p≈0.067) |
| Prior harness, 50-perm | +0.1895 | +0.3521 | NO |
| Harness confirmatory 200/400-shuffle (prior) | +0.196 / +0.201 | +0.3521 | NO |
| **My independent 2000-rep reshuffle (fixed positions, seed 123)** | **+0.2597** | +0.3521 | **NO** |
| `market_null` cell (H0, edge≡0) | **0.0000** (n=0 bets) | 0.0000 | YES (only this) |

The true +0.3521 sits **inside** the permutation null 95% range (~[-0.067, +0.367]);
`true_outside_null = false`; one-sided p(null ≥ true) ≈ **0.04**. The "above-floor"
remainder is at best marginal and its CI also straddles 0.

The only cell that collapses to exactly 0 is `market_null` — which proves the
**settlement/plumbing path is clean** (net == gross − fee verified per row), and that the
non-zero null comes from the **edge rule itself**, not a settlement bug.

**Why the null doesn't collapse — mechanical floor (independently reproduced):**
The strategy buys YES at **mean entry price 0.330** on contracts that actually win
**80%** of the time, and sells (buys NO) at **mean entry 0.170**. Because entry price is
far below the realized base rate, `E[gross] = base_rate − entry` is positive *regardless
of which specific markets win*. Randomizing the winners (holding the strategy's positions
fixed) still pays **+0.26/bet**. That is a base-rate / cheap-side-selection artifact, not
forecasting skill.

---

## 3. Leakage audit

| Test | Result | Evidence |
|---|---|---|
| **A — entry before election (lookahead)** | **PASS** | Primary min/median/max margin = 7.0 days; full ledger min 1.0 day; 0 bets with margin ≤ 0; all `decision_time < election_date`. No lookahead. |
| **B — no settlement in price** | **PASS** | Primary prices [0.11, 0.97], mean 0.50, 0 within ε of {0,1}; rounded-price==label rate **0.368** (would be ~1.0 if settlement). Prices are genuine pre-resolution quotes. |
| **C — no label/text features** | **PASS** | 0 forbidden columns used as input; max \|corr(input, label)\| = 0.295 (vol_30d); none ≥ 0.95. No smuggled outcome. |
| **D — no duplicate markets** | **FAIL** | 38 bets but only **28 unique race_ids**; 10 races double-counted, several with **contradictory cross-venue labels** (a race has one winner, so opposite per-venue labels = data-build bug). In the primary cell, **46%** of net PnL comes from bets on contradictory duplicate races. |

**Decisive data-integrity leak (independently reproduced):**
`corr(decision_price, contract_label) = −0.172 / −0.204 / −0.141` at T-7 / T-30 / T-1.
Naive "price > 0.5 → YES" accuracy = **0.41 / 0.41 / 0.48** — *worse than a coin flip*.
A faithful order book shows corr ≈ +0.7…+0.9 and accuracy ≈ 85%. The recorded price does
**not** face the labeled contract. The logit's apparent "edge" is the model undoing a
broken price→label sign — a data-integrity artifact, **not alpha**. (This is an upstream
feature-build corruption, NOT a settlement leak — audit B confirms prices are non-settled.)

**Net leakage finding:** No lookahead, no settlement leak, no text leak. But the EV is
manufactured by (i) a base-rate / cheap-side metric floor and (ii) a duplicate-race
label-build bug — neither is tradeable signal.

---

## 4. Measured net-of-fees EV per bet, with 95% CI

**Primary cell (logit_walkforward, T-7, thr 0.05, flat 1-unit, n = 38):**

- **Net EV/bet = +0.3521** (gross +0.4087; fee drag −0.057/bet).
- **95% cycle-block bootstrap CI (10,000 resamples, block = cycle, seed 20260605) = [−0.1867, +0.4636].**
- **Lower bound ≤ 0 → the pre-registered decision rule is NOT cleared.**

Capped-Kelly same cell: net EV/bet +0.0816, CI [−0.046, +0.114] — also straddles 0, and
its placebo null is +0.076 (p ≈ 0.48): **zero signal above the floor.**

---

## 5. Does the edge survive realistic fees?

**Only nominally — and it doesn't matter, because the gross is itself the artifact.**

- Gross +0.4087 → net **+0.3521** (fees: PredictIt 0.07/share, Polymarket 0.04/share; total 2.150 units).
- Fee stress: zero-friction +0.3775 → base +0.3521 → 2× +0.3035 → pessimistic +0.3197.
- In **every** fee scenario the 95% cycle-block CI lower bound is **≤ 0** (base −0.1867, stress −0.2367, pessimistic −0.1825).

Fees shave only ~0.06/bet, so the strategy "survives" fees on the point estimate — but
the surviving number is a base-rate/cheap-side floor, and its CI never clears zero. **The
edge does not survive once you account for what produces it.**

---

## 6. Statistically distinguishable from luck at the achieved n? (per-cycle, not pooled)

**No.** Independently reproduced:

- **Naive pooled t-test vs 0: t = 4.767, p = 2.9e-5** — *anti-conservative; treats 38 cycle-clustered bets as independent. DO NOT TRUST.*
- **Cluster-level test (each cycle = 1 unit, n = 4): t = 1.365, p = 0.2655 — NOT significant.** This is the honest unit.
- **Cycle-block bootstrap 95% CI = [−0.1867, +0.4636]** — lower bound ≤ 0.

**Per-cycle net EV/bet (primary):**

| Cycle | n | net PnL | EV/bet | win rate |
|---|---|---|---|---|
| 2019 | 1 | +0.500 | +0.500 | 1.000 (untestable, n=1) |
| 2020 | 5 | −1.620 | **−0.324** | **0.000 (0/5, all lost)** |
| 2022 | 26 | +11.754 | +0.452 | 0.769 |
| 2024 | 6 | +2.745 | +0.458 | 0.833 |

Effective independent units ≈ 4–5 cycle blocks; only 2 carry Polymarket (2022, 2024).
MDE @ 80% power treating cycles as units ≈ **+0.56/bet** — only an implausibly large,
cross-cycle-consistent edge is detectable here. A realistic ~2–5%/bet net edge is
**undetectable** at this n. "Insufficient evidence" was pre-registered and is correct on
the power question; the leakage findings push the overall verdict to NO-GO.

---

## 7. Is the edge just one cycle?

**Yes.** **2022 alone = 87.9% of total net PnL** (+11.754 of +13.379). Drop 2022 and
EV/bet collapses to **+0.135** (n=12) across cycles that are individually unsupported, and
2020 is outright **negative** (0/5 wins). The positive result is one in-sample election
environment, ~74% of which is itself driven by the 10 contradictory duplicate races.

---

## 8. RECOMMENDATION — **NO-GO**

This fails the kill-switch criterion (placebo did not collapse to ~0) AND fails the
pre-registered decision rule (CI lower bound −0.19 ≤ 0) AND fails the honest significance
test (cluster p = 0.27) AND is concentrated in one cycle (88% from 2022) AND rests on a
corrupted price→label sign and a duplicate-race label-build bug.

**Would I put real money on this? No.** There is no condition under which I would bet the
current strategy:

- The "+35%/bet" is a base-rate/cheap-side accounting floor plus a data-build bug, not alpha.
- The market baseline it claims to beat is corrupted (price points the wrong way), so even the "beats market" Brier numbers are the model undoing a broken sign.
- At n≈38 across 4–5 cycles, even a *real* tradeable edge couldn't be proven here.

**The only conditions under which this becomes worth re-testing (not betting):**

1. **Rebuild features so `decision_price` is the price of the SAME contract whose YES is labeled** — verify `corr(price, label) ≈ +0.7…+0.9` and naive price-accuracy ≈ 85% BEFORE any PnL is computed. Until that holds, every EV number is meaningless.
2. **De-duplicate to one canonical winner-resolving contract per race** — eliminate the 10 contradictory cross-venue races; re-run.
3. **Use a leak-free EV metric whose permutation null collapses to ~0** (the current bounded-per-share convention manufactures a base-rate floor). The placebo null mean must be ≈ 0 before any positive EV is believable.
4. **Raise n by ≥ 5–10× across independent cycles** (HuggingFace Polymarket dump + live Gamma/Kalshi resolved markets) so the cluster-level test and bootstrap CI can actually clear zero. Target detectable edge ≤ ~3–5%/bet.
5. Only after 1–4, with the **cycle-block CI lower bound > 0 out-of-sample** and the **placebo collapsing to ~0**, would a small real-money pilot be defensible — and even then sized as exploratory, not as a proven edge.

Until all five hold, this is **NO-GO** and I would not risk capital on it.

---

### Reproduction (clean-shell, 2026-06-05)
- `python engine/predict.py` — exit 0
- `python backtest/run_backtest.py` — exit 0 → primary net EV/bet +0.3521, CI [−0.1867, +0.4636]
- `python backtest/placebo_permutation.py` — exit 0 → primary null mean +0.19 (not 0), market_null null = 0
- Independent re-derivations from `data/backtest_ledger.parquet`: mechanical floor (entry 0.330 vs 80% win), 2000-rep fixed-position reshuffle null +0.26, cluster t = 1.365 p = 0.27, 2022 = 87.9% of PnL, contradictory-race share, price↔label corr −0.172/−0.204/−0.141.
- Leakage audit A/B/C PASS, D FAIL (`backtest/leakage_audit.json`).
