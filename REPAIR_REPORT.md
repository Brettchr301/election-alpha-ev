# HARNESS REPAIR REPORT — election-alpha-ev (round 2)

**Date:** 2026-06-05
**Scope:** Fix the three round-1 defects and PROVE the fixes. NO edge is claimed here.
**Result:** All three defects fixed and proven on a reproducible clean-shell pipeline.

---

## What was broken (round-1) and why

The round-1 dataset was built from `election_arb.db` via an `is_inverted` /
`p_win` mapping. Three things went wrong:

1. **Contract-match sign bug.** `decision_price` (the raw `price` column) did NOT
   face the same contract whose YES was the label (`contract_label = is_inverted==0`).
   `is_inverted` in `market_contracts` is unreliable and, worse, `race_id` is a
   COARSE bucket: one `race_id` collapses many heterogeneous sub-questions
   (vote-margin bands, VP-nomination, state-level, turnout buckets) under the same
   id, each force-mapped to the winner party by a heuristic that frequently fails.
   Measured `corr(decision_price, contract_label) = -0.172` at T-7 (naive accuracy
   0.41 — worse than a coin flip). Confirmed `p_win` is itself broken: late `p_win`
   averaged 0.42 with only 42% of markets > 0.5 (a faithful market resolves the
   winner to ~0.85+).

2. **Duplicate races.** 38 bets / 28 races; 10 contradictory cross-venue duplicates
   = 46% of PnL. Same race carried opposite per-venue labels (impossible — a race
   has one winner).

3. **Base-rate EV metric.** Round-1 EV = `gross = label - entry_price`, i.e. "buy
   cheap YES that wins ~80% of the time." `E[gross] = base_rate - mean_entry`, which
   is positive for ANY shuffle of winners. Its permutation null did NOT collapse
   (null mean +0.19, equal to `mean(y) - mean(m)`). It measured base-rate harvesting,
   not skill.

---

## The fix: rebuild on clean per-token HuggingFace Polymarket contracts

Source: `~\OneDrive\Documents\polymarket_huggingface_dump`
(`markets.parquet` 734,790 markets, `trades.parquet` 568,646,651 trades).

A Polymarket binary market has `token1`/`token2` with `answer1`/`answer2`
(usually Yes/No) and `outcome_prices` (final settlement). We take **token1 as the
ONE canonical fillable contract per market**:

- `decision_price` = token1's own last traded price at the decision time (from
  `trades.parquet`, matched by `asset_id == token1`), strictly before `end_date`.
- `label` = 1 iff token1 settled YES (`outcome_prices[0] > 0.5`), else 0.

Price and label now face **the SAME token**. No `is_inverted`, no `p_win`
inversion. `market_id` is globally unique on Polymarket → no cross-venue dupes.

New modules:
- `collector_hf.py` — builds `data/hf_markets.parquet` (canonical contract + label)
  and `data/hf_token_prices.parquet` (leak-free pre-resolution daily token1 prices).
- `build_features_hf.py` — `data/features_hf.parquet` (decision_price/drifts/vol/
  staleness/volume at T-30/T-7/T-1; label = token1 resolution).
- `verify_contract_match.py` — the defect #1/#2/#3-lookahead PROOF GATE (asserts).
- `engine/predict_hf.py` — walk-forward `market` + `debiased` models.
- `backtest/skill_ev.py` — the SKILL EV metric + the two controls (asserts).

Data expansion: round-1 had ~28 resolved races (mostly 2022). Round-2 has
**5,496 canonical resolved markets** with pre-resolution prices across cycles
2020/2023/2024/2025/2026 (4,583 with a T-7 price).

---

## DEFECT #1 — CONTRACT-MATCH (PROVEN)

`corr(decision_price, label)` (ASSERTED in `[+0.60, +0.95]` at T-7):

| Horizon | n | corr(price, label) | naive accuracy |
|---|---|---|---|
| T-30 | 3014 | **+0.8764** | 0.9529 |
| **T-7** | **4583** | **+0.8630** | **0.9468** |
| T-1 | 5496 | +0.8446 | 0.9343 |

Round-1 was **-0.172** at T-7. Now **+0.863**, inside the required +0.7..+0.9 band.
The market faithfully prices the labeled contract. Gate passes (assertion holds).

## DEFECT #2 — DEDUP (PROVEN)

One canonical contract per `market_id`; `max_rows_per_(market,horizon) = 1`;
`labels_per_market_max = 1`; contradictory market_ids = 0. (Polymarket market ids
are globally unique, so the round-1 cross-venue contradiction class cannot occur.)

## DEFECT #3 — SKILL-BASED EV METRIC (PROVEN)

Metric: position `s = (p - m)`, `gross_pnl = (p - m)*(y - m)`,
`net = gross - fee*|s|` (fee 1.5%). Two controls, both ASSERTED/verified:

- **CONTROL 1 — no-skill model (p = m): net EV = 0.00e+00 (exactly).** A model that
  repeats the market price nets ZERO by construction. The metric cannot re-inject a
  base rate (contrast: on the round-1 data the same no-skill control is still exactly
  0, while the round-1 metric's null = +0.196 = `mean(y)-mean(m)`).
- **CONTROL 2 — placebo (shuffle outcomes) collapses to ~0.** Debiased model, T-7:
  - within-cycle shuffle null mean = **-0.0023** (95% [-0.0037, -0.0009])
  - global shuffle null mean = **-0.0027** (95% [-0.0040, -0.0013])
  - both `null_collapses_to_zero = True` (|mean| < 0.005)

True debiased net EV/bet = **+0.00023** (gross +0.00078, mean|position| 0.036).
This is essentially zero — the honest, intended outcome. **No edge is claimed.**
The `market` model nets exactly 0 with mean|position| 0 (it never disagrees with
itself), confirming the metric has no mechanical floor.

## NO-LOOKAHEAD (kept)

Every `decision_time < end_date`. min margin 1.0 day, median 7.0 days. 0 violations.

---

## Reproduction (clean shell, 2026-06-05)

```
python collector_hf.py            # -> hf_markets.parquet, hf_token_prices.parquet
python build_features_hf.py       # -> features_hf.parquet ; prints T-7 corr +0.8630
python verify_contract_match.py   # asserts corr in [.6,.95], dedup, no-lookahead
python engine/predict_hf.py       # -> predictions_hf.parquet
python backtest/skill_ev.py       # asserts no-skill EV==0 ; placebo collapses
```

Artifacts: `data/contract_match_report.json`, `data/skill_ev_report.json`.

## Honest status

The harness is repaired and the integrity gates that round-1 FAILED now PASS:
faithful price→label sign (+0.86), deduped contracts, and a skill EV metric whose
placebo collapses to ~0 and whose no-skill control is exactly 0. With those gates
restored, the measured skill EV on the de-biased model is **~0** — there is no
demonstrated edge on this metric. That is the correct, honest result for this stage.
Searching for a bettable positive-EV strategy (segments, sizing, significance with
cluster-block CIs and multiple-testing correction) is the NEXT stage and was NOT
performed here, per instruction "Do NOT proceed to claim any edge."
