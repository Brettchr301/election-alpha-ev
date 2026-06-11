# Placebo + Leakage Audit v2 — Independent Verification

**Auditor:** independent re-run (fresh seed 424242 for permutation; harness seed 20260605 for reproducibility check)
**Date:** 2026-06-05
**Repo:** `.`
**Verdict:** **NO-GO. No bettable positive-EV edge. Raw market price is the best available estimate.** All integrity gates behave correctly; the v2 metric fixed the round-1 base-rate-floor defect.

---

## 0. Reproducibility

`python backtest/run_backtest_v2.py` re-ran clean (exit 0), byte-identical to the stored `results_v2.json`:

```
[GATE] no-skill control net EV @T-7 = 0.000e+00 (must be 0)  OK
[PRIMARY] EV/bet=-0.00003  CI95=[-0.00331,+0.00204]  p(<=0)=0.519  placebo_null_mean=+0.00894  clears_all=False
any_cell_clears_all_gates=False
```

---

## 1. PLACEBO (permutation null) — the round-1 defect is FIXED

**Metric.** v2 replaced round-1's base-rate-harvesting rule with a skill-vs-market metric:
`s = p_hat − market_p ; gross = s·(y − market_p) ; net = gross − fee·|s|`.
Property: a no-skill model (`p_hat == market_p`) has `s = 0` ⇒ `net = 0` for **every** contract, regardless of who wins.

**Independent within-cycle label-shuffle (3000 reps, fresh seed 424242), T-7:**

| model | true net EV/bet | null mean | null 95% band | p(null ≥ true) |
|---|---|---|---|---|
| **market** (no-skill control, p=m) | **+0.000000** | **+0.000000** | [+0.000000, +0.000000] | 1.000 |
| **market_debias** (PRIMARY) | **−0.000026** | +0.008968 | [+0.004701, +0.012879] | **1.000** |
| fundamentals | −0.009827 | −0.015576 | [−0.023372, −0.008048] | 0.078 |
| fund_blend | −0.004461 | −0.013496 | [−0.018453, −0.008269] | 0.000 |

**Reading:**
- **Control collapses to EXACTLY 0** (true 0, null 0, band [0,0]). The round-1 bug — where shuffling winners still produced positive EV because the rule mechanically bought the cheap-winning side — is gone. There is **no base-rate floor**.
- **PRIMARY true EV (−0.000026) sits at the BOTTOM of its null (p(null≥true)=1.000).** The model has zero positive skill; it is in fact marginally worse than its own structural drift floor. A false positive would require true ABOVE the null band — that never occurs for any model.

**Honest caveat on the null drift.** The primary's null mean is **+0.00897, not ~0.** This is NOT a leak. It is structural: under within-cycle shuffle, `E[gross] = Σ_c s_c·(ȳ_c − m_c)`, and the debias model takes positions correlated with price level (`corr(s, market_p) = −0.21`). In high-favorite cycles this produces a small positive drift in the *shuffle null itself*. The harness's `placebo_collapses` flag (`|null_mean| < 0.01`) passes the primary by a hair, which is loose — but the verdict does not rely on it, because the second placebo sub-gate (`true_above_null_band`) correctly FAILS (true is below the band). Net effect: the gate logic still returns the correct NO-GO. The clean integrity guarantee lives in the **control**, which collapses to exact 0.

**Conclusion: PLACEBO PASSES.** True EV is never above the null for any cell ⇒ no measured skill. No leak found.

---

## 2. Independent leakage assertions (real numbers)

| Assertion | Result |
|---|---|
| **(a) No lookahead:** entry `decision_time < election_date` | min margin = **1.0 day** across all 2396 feature rows (the 1-day rows are the T-1 horizon); real-money subset (2387 rows) min margin = **1.0 day**; **0 rows** with decision_time ≥ election_date. (Note: the EDGE-SEARCH summary's "min margin 7d" is true only for the T-7 slice; full dataset floor is 1.0d, still strictly positive.) |
| **(b) No settlement bleed:** features computed strictly before election | walk-forward train = `cycle < cyc`, test = `cyc` (leave-future-out, expanding). Calibration (Platt/iso) fit on TRAIN only. Early cycles (2018–2022) have no prior data ⇒ debias degenerates to raw price (mean_s ≈ 0), so they net exactly 0 — consistent with no bleed. |
| **(c) No text / winner features:** | model feature set = `PRICE_COLS` (decision_price, consensus_price, consensus_spread, drift_7d/30d, vol_30d, n_quotes_30d, hours_since_quote) + price_logit; optional FUND_COLS (prior pres margins, partisan lean, incumbency, turnout — all pre-election public). **No question text, no winner, no resolution/settlement field.** Confirmed in `engine/predict_v2.py`. |
| **(d) No duplicate markets:** one canonical contract per race | 915 race_keys = 915 canonical UIDs; **0** (race_key × horizon) groups with >1 canonical UID; at T-7, 818 rows = 818 unique race_keys, **0 races with >1 row.** Round-1's 46%-PnL cross-venue dupe leak is eliminated. |
| **(e) Contract-match sign:** `corr(market_p, outcome) ≈ +0.7..+0.9` at T-7 | **corr = +0.85** (in band). Round-1's −0.17 sign bug (features faced wrong contract side) is fixed. Debias `corr(p_hat, outcome) = +0.78`. |

All five independent leakage checks **PASS**.

---

## 3. PRIMARY rule

- Rule: T-7, τ=0, model=`market_debias` (price + cross-platform + recency/vol walk-forward logit, calibrated), edge-proportional staking, net of per-platform fees (Polymarket 0.03, PredictIt 0.06).
- **EV/bet = −0.000026**, n=815 bets, 8 cycles.
- Cluster-block bootstrap (whole-cycle resample, 10k) **CI95 = [−0.00331, +0.00204]** — straddles 0, p(EV≤0)=0.519.
- Jackknife-by-cycle min CI_lo = −0.00385 (flips sign on leave-one-cycle-out).
- Per-cycle net: 2018–2022 = exactly 0 (WF degenerate→price); 2023 +0.0144, 2024 +0.0021, 2025 −0.0046, 2026 −0.0008 → cancel.

**Edge does NOT survive fees, and is not concentrated in one cycle — because there is no edge at all** (the small positive cycles cancel against negative ones around zero).

---

## 4. Secondary cells (16 pre-registered, ONE family, BH + Bonferroni)

`any_cell_clears_all_gates = False`. None clears all four gates (placebo-collapse + true-above-null + corrected CI_lo>0 + not-one-cycle).

| cell | n | EV/bet | ci_lo | p_raw | BH | Bonf | clears |
|---|---|---|---|---|---|---|---|
| office:GOVERNOR | 44 | +0.00037 | +0.00000 | 0.024 | 0.389 | 0.389 | No |
| office:SENATE | 69 | +0.00251 | −0.00035 | 0.131 | 0.701 | 1.000 | No |
| office:HOUSE | 13 | +0.00275 | −0.00085 | 0.127 | 0.701 | 1.000 | No |
| office:HOUSE_CONTROL | 3 | +0.03679 | +0.00000 | 0.296 | 0.761 | 1.000 | No |
| platform:predictit | 35 | +0.00477 | +0.00000 | 0.333 | 0.761 | 1.000 | No |
| horizon:T-1 | 912 | +0.00194 | −0.00201 | 0.318 | 0.761 | 1.000 | No |
| favorite_longshot:mid | 182 | +0.00324 | −0.00194 | 0.298 | 0.761 | 1.000 | No |
| (9 others) | — | ≤ 0 or ci_lo ≤ 0 | — | — | — | — | No |

- **GOVERNOR** = only raw p<0.05 (0.024); **dies under BH/Bonferroni (0.389)**, ci_lo degenerately pinned at 0.
- **HOUSE_CONTROL (+0.037)** = n=3, ci_lo=0 — single-cycle noise.
- **predictit (+0.0048)** = n=35, entirely 2024 — one-cycle artifact, ci_lo=0.

---

## 5. Sensitivity

- Fresh permutation seed (424242, 3000 reps) reproduces harness conclusions exactly: no model's true EV exceeds its null. Reordering/different seed does not flip any verdict.
- Fee sensitivity is moot: gross EV at the primary is already ≈ 0 before fees; fees only push it further negative.
- Jackknife-by-cycle flips the primary's sign ⇒ not robust to dropping any single cycle.
- Down-weighting the two dominant cycles (2024 n=351, 2026 n=262) does not surface a positive lower bound; only 4 cycles (2023–2026) are even non-degenerate (s≠0).

---

## 6. Power analysis

- Per-bet net PnL sd = **0.0209**, n=815. Pooled CI half-width ≈ **0.00144**; minimum two-sided 80%-power detectable EV ≈ **0.00205/bet** under the (anti-conservative) pooled assumption.
- The honest cluster test is far weaker: effective sample = 8 cycles, only 4 non-degenerate, dominated by 2 large cycles. The cluster-block CI ([−0.0033, +0.0020]) is the binding estimate.
- **Interpretation:** the study is adequately powered to detect a ≳0.3–0.5%/bet edge *if it existed and were stable across cycles*. It is NOT powered to certify tiny single-cycle blips (GOVERNOR, predictit), which is exactly why the correction + not-one-cycle gates reject them. A real edge below ~0.2%/bet would be undetectable here — but such an edge would also not clear realistic fees.

---

## 7. Final verdict

- **PLACEBO collapsed** on the no-skill control (exact 0; round-1 base-rate floor eliminated). For active models the null carries a small structural drift, but the true EV is never above the null ⇒ **no skill above market.**
- **No leakage found:** no-lookahead (min margin 1.0d), no settlement bleed, no text/winner features, no duplicate markets, contract-match corr = +0.85.
- **Edge does NOT survive fees** (primary EV −0.000026, CI straddles 0).
- **No edge is concentrated in one cycle** — because there is no edge; the small positive and negative cycles cancel near zero.
- **GOVERNOR** (only raw-significant cell) collapses under multiple-testing correction.

**NO bettable positive-EV strategy. The raw market price is the best available estimate; the debias/fundamentals models add no out-of-sample skill at any horizon. NO-GO.**
