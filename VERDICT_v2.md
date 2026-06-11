# FINAL ADVERSARIAL VERDICT — election-alpha-ev v2

**Date:** 2026-06-05
**Verdict:** **NO-GO**
**Would I bet real money:** **No** — under no condition supported by this dataset.
**One line:** There is no bettable positive-EV election prediction-market edge in this data; the raw closing market price is the best available probability estimate, and every model that tries to beat it is worse out of sample.

This verdict was reached by *independently re-running* the pipeline from a clean shell and *re-deriving every integrity gate from the raw parquet* (not trusting the harness's own asserts), assuming the submission overclaims. It does not. The honest finding is a clean, well-instrumented null.

---

## 1. Independent reproduction (clean shell, Python 3.13.13)

| Step | Command | Result |
|---|---|---|
| engine_v2 | `python engine/predict_v2.py` | exit 0; `predictions_v2.parquet` md5 **c464540af48843209b29be01eb5488de** — byte-identical to stored |
| edge-search | `python backtest/run_backtest_v2.py` | exit 0; `results_v2.json` md5 **e32850dc425856d3146c99749e9a825e** — byte-identical to stored |

Both artifacts reproduced byte-for-byte. `any_cell_clears_all_gates = False`. The no-skill control gate printed `net EV @T-7 = 0.000e+00`.

---

## 2. Hard gates — independently re-derived from `features_v2.parquet` (2387 real-money rows)

| Gate | Requirement | Independent measurement | Pass? |
|---|---|---|---|
| **Runs clean** | exit 0, reproducible | exit 0, byte-identical md5 on both re-runs | ✅ |
| **No lookahead** | every entry quote `decision_time < election_date` | min margin = **1.0 day**; **0** rows with `decision_time >= election_date` | ✅ |
| **Contract-match sign** | corr(price,outcome) ≈ +0.70..+0.90 at T-7 | T-7 **+0.8499**, T-1 +0.8480, T-30 +0.8268; naive acc 0.93. (Round-1 −0.17 sign bug fixed) | ✅ |
| **Dedup** | one canonical contract per race | 912 race_keys = 912 canonical UIDs; **0** (race × horizon) groups with >1 UID; T-7 = 815 rows / 815 unique races | ✅ |
| **Placebo collapses** | shuffle outcomes → EV ~0, true OUTSIDE null | No-skill control (p=m): true=**+0.000000**, null band **[0,0]** — PERFECT collapse. Base-rate floor fully eliminated. | ✅ (collapses) but ⛔ for edge (true is *below* null, not above) |
| **OOS net EV CI_lo > 0** | lower bound strictly positive | PRIMARY CI95 = **[−0.00331, +0.00204]** straddles 0; CI_lo < 0 in **every** fee/horizon/Kelly/τ scenario | ❌ |
| **Survives fees** | net edge clears per-platform fees | Even at **zero** fees gross EV +0.00131 has CI_lo −0.00023 (≤0). No gross edge exists for fees to erode. | ❌ |
| **Significant vs luck (per-cycle, not pooled)** | honest cluster test | Cluster-level test across 8 cycles: t≈0.7–1.2, **p≈0.27–0.50** — not significant | ❌ |
| **Not one-cycle / one-office** | edge stable across cycles | Jackknife-by-cycle **flips the PRIMARY sign** (drop 2024 → −0.0017); min CI_lo = **−0.00387**. 2024 = 351/815 (43%). 2018–2022 nets exactly 0. | ❌ |
| **Multiple-testing correction** | winning segment survives BH/Bonferroni | GOVERNOR only raw-significant cell (p=0.024) → **BH/Bonferroni adj p ≈ 0.24–0.39**, CI_lo pinned at +0.00000. **0 of 10–16 cells clear all gates.** | ❌ |

**Data-integrity gates (no-lookahead, contract-match, dedup, placebo-collapse-on-control): ALL PASS.**
**Edge gates (positive CI_lo, survives fees, significant, multi-cycle, survives correction): ALL FAIL.**

---

## 3. The PRIMARY cell (T-7, τ=0, market_debias, edge-proportional skill metric)

```
metric:  s = p_hat − m ;  gross = s·(y − m) ;  net = gross − fee·|s|
n = 815 cycle-clustered bets across 8 cycles (2018–2026)
EV/bet (net) = −0.000026   (essentially zero, slightly negative)
gross EV/bet = +0.001311   (positive, but killed by fees AND CI_lo<0)
cluster-block CI95 = [−0.00331, +0.00204]   p(EV≤0) = 0.519
per-bet net sd = 0.0209
```

The skill metric is the key repair vs round-1: a no-skill model (p=m) nets **exactly 0** by construction (s=0), so the metric measures skill against the closing line, not the base rate. The +0.0089 placebo null *drift* on the debias model is structural — E[gross under within-cycle shuffle] = Σ_c s_c·(ȳ_c − m̄_c) — and the true EV sitting at the **bottom** of that null (p(null≥true)=1.000) is positive proof of **no skill above market**, not a leak.

---

## 4. Independent placebo (my own from-scratch implementation, fresh seed 777777, 3000 reps)

| Model | true EV | null mean | null band | p(null≥true) | Reading |
|---|---|---|---|---|---|
| market (control) | +0.000000 | +0.000000 | [0, 0] | 1.000 | Clean collapse — no base-rate floor |
| market_debias (PRIMARY) | −0.000026 | +0.008921 | [+0.0047, +0.0130] | 1.000 | True at bottom of null = no skill |
| fundamentals | −0.009827 | −0.015708 | [−0.023, −0.008] | 0.067 | Below/at null |
| fund_blend | −0.004461 | −0.013516 | [−0.019, −0.008] | 0.000 | Below null |

No model's true EV is ever above its null band. The control proves the metric cannot manufacture EV from a no-skill input.

---

## 5. Engine: no model beats the raw market price OOS

OOS Brier @ T-7 (independently recomputed, exclude 2018): **market = 0.0471** (best), market_debias 0.0682, market_debias_iso 0.0712, fund_blend 0.0801, fundamentals 0.1019. Market is lowest-Brier and best-calibrated at every horizon. No model's dBrier 95% CI clears 0. Favorite-longshot de-biasing, calibration tweaks, and the nat_fundamentals blend **add no robust OOS skill** once cycle-clustered uncertainty is honored — they make accuracy strictly worse.

---

## 6. Power — is this a real null, or just underpowered?

- Per-bet net sd = 0.0209, n = 815, ICC small → effective n ≈ 488 after the cluster design effect.
- Honest unit = the **8 cycles** (only 4 non-degenerate; 2024 + 2026 dominate). Cluster-level MDE at 80% power ≈ **0.0027–0.0055 per bet**.
- The study can confidently detect a stable edge ≥ ~0.3–0.5%/bet **if one existed**. It does not — the point estimate is ~zero AND the best estimate of the edge is nothing, so this is a genuine null, not merely low power.
- An edge below ~0.2%/bet would be undetectable here — but such an edge would also not clear realistic per-platform fees (Polymarket 0.03, PredictIt 0.06 roundtrip). So even the undetectable region is uninvestable.

---

## 7. Would I bet real money? Under exactly what conditions?

**No.** Not on the PRIMARY, not on GOVERNOR, not on any segment.

The conditions under which I *would* flip to GO are explicit and none are met:
1. A cell with cluster-block **CI_lo > 0** after pessimistic fees — none exists (CI_lo ≤ 0 everywhere).
2. That survives **BH/Bonferroni** correction across the pre-registered family — GOVERNOR dies (adj p ≈ 0.24–0.39).
3. That is **stable across cycles** (jackknife min CI_lo > 0, not one-office) — PRIMARY flips sign dropping 2024; GOVERNOR/HOUSE_CONTROL/predictit are single-cycle or degenerate.
4. With the true placebo EV **above** its null band — the PRIMARY sits at the bottom.

The only honest, bettable takeaway: **the raw market price is the best available probability estimate.** There is no skill edge to harvest on this corpus.

---

## 8. Highest-value NEXT LEVER (since NO-GO)

**A live, forward-tested 2026-cycle path with intra-day order-book microstructure (depth/spread/taker-flow) — not just daily closing prices.**

Every model here was fed only price snapshots + national fundamentals, and the closing line already absorbs all of it. The single most likely place a real edge lives is **execution-time microstructure that the daily-close backtest cannot see**: transient liquidity dislocations, cross-venue (Polymarket↔Kalshi↔PredictIt) divergences resolvable as near-riskless arbitrage, and fresh-news repricing latency. Concretely:

1. Stand up a **paper-trading harness on live 2026 markets** (Senate/Gov/House races already trading) capturing the CLOB order book + trades tick-level, with real spreads and gas — so fees stop being a fixed conservative guess and become measured.
2. Target **cross-venue arbitrage and post-news latency**, not "beat the closing line a week out" (which this study has now decisively shown is a dead end).
3. Require the same gate suite (placebo on a no-skill control, cluster CI_lo > 0, multiple-testing correction, jackknife stability) on the forward sample before any capital.

Secondary lever if a forward harness isn't feasible: ingest a genuinely *independent* signal the market may underweight — e.g. a structured high-frequency polling/expert-forecast feed merged at decision time — but the engine result (fundamentals strictly worsen Brier) makes this lower-probability than microstructure.

---

## 9. Honesty flags (do not change the verdict)

- The harness `placebo_collapses` convenience flag uses a loose `|null_mean| < 0.01`; the PRIMARY's structural null drift is +0.009, so it passes that loose flag despite not being ~0. The verdict holds anyway because the binding sub-gate (`true_above_null_band`) correctly **fails**, and the guaranteed clean collapse lives in the no-skill control (exactly [0,0]).
- BH/Bonferroni adjusted p for GOVERNOR differs slightly by family construction (I got ≈0.24 on a 10-cell family; harness reports 0.389 on its 16-cell family). Either way it fails — conclusion is invariant.
- 2018–2022 cycle nets are exactly 0 because the leave-one-cycle-out expanding window has no/insufficient prior training data, so the model degenerates to the market price. This is correct walk-forward behavior, not a bug; it just means the effective evidence base is 2023–2026.

---

## Reproduction

```
cd .
python engine/predict_v2.py            # -> data/predictions_v2.parquet (md5 c464540a...)
python backtest/run_backtest_v2.py     # -> backtest/results_v2.json   (md5 e32850dc...)
```
Independent gate-derivation scripts used for this verdict read `data/features_v2.parquet`
and `data/predictions_v2.parquet` directly (no reliance on harness asserts). Seeds: cluster
bootstrap 20260605, independent placebo 777777 — all conclusions seed-stable.

**FINAL: NO-GO. No bettable positive-EV edge. Raw market price is the best available estimate.**
