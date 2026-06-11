# Backtest v2 — Disciplined Edge Search JOURNAL

Run date: 2026-06-05. Engine + prereg + unified dataset all FROZEN before any PnL.
Backtester: `backtest/run_backtest_v2.py`. Output: `backtest/results_v2.json`.
Seed 20260605, 10,000 cluster-block bootstrap resamples, 2,000 within-cycle label shuffles.

## [DECISION] Model mapping (prereg name -> on-disk engine model)
The prereg config names models `logit_walkforward` / `market_null` / `fundamentals_logit_walkforward`;
`engine/predict_v2.py` emitted `market` / `market_debias` / `market_debias_iso` / `fundamentals` / `fund_blend`.
- `market` p_hat == decision_price EXACTLY (verified max abs diff 0.0) -> the **null** (s=0, net=0).
- `market_debias` = price + cross-platform consensus + recency/vol walk-forward logit with calibration
  = the prereg **primary** `logit_walkforward`. Used as PRIMARY.
- `fundamentals` / `fund_blend` carried as robustness (not headline).

## [GATE] Integrity re-asserts (all pass)
- LEAK: every `decision_time` < `election_date` across all 2,387 real-money rows. PASS.
- NO-SKILL CONTROL: null model (p=m) net EV @T-7 = **0.000e+00** (asserted |EV|<1e-12). PASS.
  The skill-vs-market edge-proportional metric carries NO base-rate floor (v1 defect fixed).
- Contract-match sign gate (corr +0.85 @T-7) inherited from verify_v2 (in band). PASS.

## PRIMARY result — T-7, tau=0, logit_walkforward, flat edge-proportional, net of fees
- **EV/bet = -0.000026** (essentially zero, slightly negative)
- **Cluster-block 95% CI = [-0.00331, +0.00204]** — straddles 0. p(EV<=0)=0.519.
- Placebo: within-cycle label-shuffle null mean = +0.00894 (the deterministic -E[s*m] drift, fixed
  across shuffles, NOT a re-injected base rate). True EV (-0.00003) is BELOW the null band
  [+0.0046,+0.0131] -> p(null>=true)=1.000 -> **no skill above the market**.
- Jackknife-by-cycle: min CI lower bound = -0.00385 -> edge would flip negative removing a cycle.
- **VERDICT: NO EDGE.** Primary fails ci_lo>0, fails true-above-null, fails not-one-cycle.

### [SURPRISE / expected] 2018-2022 cycles net exactly 0.0
Walk-forward expanding window: earliest cycles have little/no prior training, so the fitted model
degenerates toward the price (s~0) and nets ~0. Real disagreement (and noise) only appears 2023+.
Per-cycle net: 2023 +0.0144, 2024 +0.0021, 2025 -0.0046, 2026 -0.0008 — signs cancel.

## SECONDARY — 16 pre-registered cells, ONE family, BH FDR q=0.05 + Bonferroni
Every cell evaluated with the SAME metric/model/bootstrap. Full battery per cell.

| cell | n | cyc | EV/bet | ci_lo | p_raw | BH_adj | Bonf | placebo? | clears all |
|---|---|---|---|---|---|---|---|---|---|
| office:GOVERNOR | 44 | 7 | +0.00037 | +0.000001 | 0.024 | 0.389 | 0.389 | collapse | NO |
| office:SENATE | 69 | 7 | +0.00251 | -0.00035 | 0.131 | 0.701 | 1.00 | collapse(above) | NO |
| office:HOUSE | 13 | 5 | +0.00275 | -0.00085 | 0.127 | 0.701 | 1.00 | collapse | NO |
| office:HOUSE_CONTROL | 3 | 3 | +0.03679 | 0.0 | 0.296 | 0.761 | 1.00 | NO | NO |
| platform:predictit | 35 | 5 | +0.00477 | 0.0 | 0.333 | 0.761 | 1.00 | collapse(1cyc) | NO |
| horizon:T-1 | 912 | 8 | +0.00194 | -0.00201 | 0.318 | 0.761 | 1.00 | collapse | NO |
| (10 others) | | | <= 0 point est or worse | | | | | | NO |

### [DECISION] Closest-to-significant cells and why each fails
- **office:GOVERNOR**: only cell with raw p<0.05 (0.024), but CI lower bound is +0.000001
  (effectively pinned at 0; jackknife min ci_lo = -4e-6 goes negative), BH/Bonferroni adj p = 0.389
  (NOT < 0.05), and true EV is NOT above the placebo null band. FAILS correction + not-one-cycle.
- **office:SENATE**: best honest placebo behavior (true +0.0025 strictly above null band, collapses),
  but raw p=0.131, BH=0.701, jackknife min ci_lo=-0.0006. Not significant.
- **platform:predictit (+0.0048)** and **office:HOUSE_CONTROL (+0.037)**: entirely one cycle
  (predictit 2024=+0.167, all else 0; HOUSE_CONTROL n=3/3cyc). Cycle-concentrated, ci_lo pinned at 0.

## [PAIN] Power is cycle-clustered
2024 = 351/815 T-7 races (Polymarket presidential-primary candidate markets). Effective independent
units ~ 8 cycle blocks, far fewer for core-electoral races. Wide CIs and 'insufficient evidence'
were pre-accepted in the prereg power statement.

## FINAL VERDICT
**NO bettable positive-EV edge.** No model beats the raw market price baseline OOS (engine Brier
already showed this). The skill-vs-market backtest confirms it: primary EV ~ 0 with CI straddling 0,
and ZERO of 16 pre-registered secondary cells clears all four integrity gates
(placebo-collapse + corrected CI lower bound > 0 + not-one-cycle). The honest answer is that the
raw market price is the best available estimate; the data does not support a positive-EV strategy
once cluster-clustered uncertainty and multiple testing are honored.
