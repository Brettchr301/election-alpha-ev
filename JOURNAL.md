# JOURNAL — election-alpha-ev

## 2026-06-05 — EV BACKTEST RUN (real money, walk-forward)

Ran `backtest/run_backtest.py` against the FROZEN `config/backtest_config.json`,
the leak-free `data/features.parquet` (73 real-money markets x 3 horizons), and
the real outcomes (`data/market_outcomes.parquet`). Bets placed at the ACTUAL
historical quoted `decision_price`, fees/slippage subtracted, settled on the
real `contract_label`, walk-forward leave-one-cycle-out (expanding window;
2018 = null only). Both flat-unit and capped-fractional-Kelly staking.

Outputs: `backtest/results.json`, `data/backtest_ledger.parquet` (1476 bets across
all cells), `data/backtest_per_cycle.csv`.

### [DECISION] PnL convention = BOUNDED PER-SHARE, not odds-leverage.
First pass used `win/entry - 1` (binary-contract return per unit of risk). That
gave EV/bet up to +1.9 and Sharpe inflation because a 0.05 longshot win pays
+19x. Switched to the honest real-money convention: buy 1 share at cost
`entry_price` in [0,1], pays $1 on win / $0 on loss, PnL/bet in [-entry, 1-entry];
fees = (fee_roundtrip + slippage) of the $1 notional per share. This prevents
a few longshot hits from manufacturing apparent edge.

### PRIMARY CELL (logit_walkforward, T-7, thr=0.05, flat_unit), n=38
- EV/bet: **gross +0.4087, net +0.3521**
- Total PnL: **gross +15.529, net +13.379** (fees paid 2.150)
- Sharpe (net) **0.773**, max drawdown (net) **-1.620**
- 95% cycle-block bootstrap CI (10000 resamples, seed 20260605): **[-0.1867, +0.4636]**
- Per-cycle net PnL: 2019 +0.50 (n=1), **2020 -1.62 (n=5, 0/5 wins — all lost)**,
  2022 +11.75 (n=26), 2024 +2.75 (n=6). 2018 contributes 0 bets at this cell.
- Capped-Kelly twin: net EV/bet +0.0816, total +3.100, Sharpe 0.565, CI [-0.046, +0.115].

### [DECISION] FROZEN decision rule -> NOT cleared.
The rule declares POSITIVE EV only if the cycle-block CI lower bound > 0 at the
primary cell. It is **-0.1867 < 0**. -> "no edge / insufficient evidence."

### [SURPRISE / decisive] decision_price -> contract_label sign is CORRUPTED.
Data-integrity diagnostic on the actual backtest data:
- corr(decision_price, contract_label) = **-0.172 / -0.204 / -0.141** at T-7/T-30/T-1
- naive "price>0.5 => YES" accuracy = **0.41 / 0.41 / 0.48** (worse than a coin flip)
- raw-price Brier = 0.400 / 0.403 / 0.389

A FAITHFUL market price faces the same contract whose YES is labeled, so it would
show corr ~+0.7..+0.9 and ~85%+ accuracy. Here the price points the WRONG way at
every horizon. Root cause (per upstream recon): the canonical-contract picker
collapsed contracts and lost which SIDE the retained decision_price quotes, so
`decision_price` does not face `contract_label`. Therefore `logit_walkforward`
includes `decision_price` as a feature and its positive net EV is the model
LEARNING TO UNDO A BROKEN SIGN — a leakage / data-integrity artifact, NOT
tradeable forecasting alpha.

### [PAIN] HONEST HEADLINE VERDICT
**NO TRUSTWORTHY POSITIVE EV.** Two independent reasons, either of which is fatal:
1. The pre-registered primary decision rule does not clear (CI lower bound -0.19 <= 0).
2. Even the nominal +0.35/bet is built on a corrupted price->label sign, so it is
   not a real edge a bettor could capture in a faithful market.
The `market_null` H0 places 0 bets (price==model_p => 0 edge), as designed.
A valid edge test requires rebuilding features so `decision_price` is the price of
the SAME contract whose YES is labeled. Until then: insufficient evidence of any
real-money edge after fees. Power is also tiny (effective n ~5 cycle blocks; only
2 carry Polymarket), so wide CIs and "insufficient evidence" were pre-accepted.

## 2026-06-05 — PLACEBO + LEAKAGE AUDIT (adversarial)

Scripts: `backtest/placebo_permutation.py`, `backtest/leakage_audit.py`,
`backtest/diagnose_floor.py`, `backtest/confirm_baserate_floor.py`.
Report: `backtest/placebo_report.md`.

### [SURPRISE / decisive] PLACEBO DOES NOT COLLAPSE -> harness LEAKS.
Shuffled `contract_label` within (cycle,horizon), re-ran the exact backtester
(model re-fit each perm). PRIMARY net EV/bet: TRUE +0.3521 vs permutation NULL
mean **+0.190** (50-perm), corroborated +0.196 (200-shuffle diag) and +0.201
(400-shuffle). A leak-free EV harness must give null mean ~0. It does not.

### [DECISION] Root cause = METRIC leak (not timing, not feature).
The flat-stake bounded-per-share PnL harvests the YES base rate AND rewards
buying the cheap side regardless of outcome. Mechanical floor (Bernoulli(0.671),
side+entry fixed) = +0.222; matches the shuffle mean. Two-null split:
base-rate component +0.070, cheap-side component +0.131. Neither is skill.

### [SURPRISE] D-leak: contradictory cross-venue labels double-count n.
38 primary bets but only 28 unique race_ids. Of 17 multi-contract T-7 races, 11
resolve to OPPOSITE labels across venues (10/11 = polymarket->1, predictit->0).
74% of the +13.38 total PnL (+9.848) comes from the 20 bets on these 10
contradictory duplicate races. The 2022 positive cycle: 26 bets / 16 races.

### Leakage audit A/B/C = PASS.
A: all bets entry < election (PRIMARY min margin 7.0d; full-ledger min 1.0d; 0
violations). B: prices in [0.11,0.97], round-price==label rate 0.368 (not a
settlement). C: 0 forbidden/text inputs; max |corr(input,label)| 0.295.

## 2026-06-05 — ROUND-2 HARNESS REPAIR (3 defects fixed + proven)

[DECISION] Root cause of round-1 defects = corrupt is_inverted/p_win + coarse race_id
bucketing in election_arb.db. Rebuilt the whole feature path on the clean per-token
HuggingFace Polymarket dump (markets.parquet token1/token2 + outcome_prices; price
series from trades.parquet by asset_id==token1). token1 IS the canonical contract:
decision_price and label face the SAME token.

[SURPRISE] Data expansion is huge: 28 round-1 races -> 5,496 canonical resolved
markets w/ pre-resolution prices (4,583 at T-7), cycles 2020/2023/2024/2025/2026.

[RESULT] Defect #1 CONTRACT-MATCH: corr(decision_price,label) T-7 = +0.8630 (was -0.172),
naive acc 0.947. Gate asserts corr in [.6,.95] -> PASS.
Defect #2 DEDUP: 1 contract per market_id, 0 contradictory dupes.
Defect #3 SKILL EV: metric = (p-m)*(y-m), fee 1.5%. CONTROL no-skill (p=m) net EV = 0
exactly. PLACEBO (shuffle outcomes) null mean -0.0023 within-cycle / -0.0027 global ->
collapses to ~0. True debiased net EV +0.00023 ~ 0 => NO edge claimed (honest).

[PAIN] is_inverted is unreliable AND race_id collapses heterogeneous questions; the
arb-DB path could not be trusted for a faithful price<->label sign. HF per-token path
is the correct foundation. New modules: collector_hf.py, build_features_hf.py,
verify_contract_match.py, engine/predict_hf.py, backtest/skill_ev.py. See REPAIR_REPORT.md.
