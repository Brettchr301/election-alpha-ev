# Placebo + Leakage Audit — election-alpha-ev

**Date:** 2026-06-05
**Scope:** Adversarial audit of the EV backtester at `backtest/run_backtest.py` against
`config/backtest_config.json` + `data/features.parquet` (219 real-money market-rows,
38 executed primary bets). Two independent tracks: (1) a label-permutation PLACEBO,
(2) a from-scratch LEAKAGE audit (A–D). Scripts: `backtest/placebo_permutation.py`,
`backtest/leakage_audit.py`, `backtest/diagnose_floor.py`, `backtest/confirm_baserate_floor.py`.

---

## HEADLINE

**The placebo does NOT collapse to ~0, so the harness LEAKS.** Under within-stratum
label shuffles the PRIMARY net EV/bet null mean is **+0.19**, not 0. The leak is
**not** a future-peeking time leak (entry timing is clean) and **not** a smuggled
label feature — it is a **metric leak**: the flat-stake bounded-per-share PnL
convention harvests the YES base-rate (0.671) by systematically buying the cheap
side, so positive EV is manufactured even when outcomes are randomized. Compounding
it, the data has **contradictory cross-venue labels** that double-count races and
inflate n. The frozen +0.3521/bet is therefore **not trustworthy alpha**.

---

## (1) PERMUTATION / PLACEBO TEST

**Method.** Shuffle `contract_label` WITHIN each (cycle, horizon) stratum (preserves
per-cycle YES/NO balance and the walk-forward block structure), re-derive `outcome`,
and re-run the EXACT backtester functions (`predict_model` → `simulate` → `summarize`)
— the logit is RE-FIT on the shuffled training cycles every permutation. Statistic =
PRIMARY cell net EV/bet (logit_walkforward, T-7, thr=0.05, flat_unit).

**Result (primary cell):**

| quantity | value |
|---|---|
| TRUE net EV/bet | **+0.3521** |
| Permutation NULL mean net EV/bet | **+0.190** (50-perm) / +0.196 (200) / +0.201 (400) — robust |
| NULL std | ~0.119 |
| NULL 95% range | ~[-0.067, +0.367] |
| one-sided p(null ≥ true) | **0.04** (50-perm; 2000-perm run in progress, expected similar) |
| **collapsed to ~0?** | **NO** |

**Verdict: `placeboEvCollapsedToZero = FALSE` → the harness LEAKS.** A leak-free EV
harness must produce a null mean ≈ 0 (random outcomes → no EV). A +0.19 floor under
randomized outcomes is a structural leak.

> Note the Kelly cell is even worse: TRUE net EV +0.0816 vs NULL mean +0.0763
> (one-sided p≈0.48) — the placebo null reproduces essentially ALL of its EV. The
> capped-Kelly strategy has **no signal above the placebo floor**.

### WHERE the leak is (root cause, proven)

The non-collapse is the **YES base-rate harvested through flat-stake bounded PnL**:

- Model buys YES at **mean entry 0.330**, but marginal YES base rate = **0.671**.
  Buying a $0.33 YES that pays $1 with prob 0.67 has E[gross] = 0.67 − 0.33 = **+0.34**
  **regardless of which specific markets win** (`diagnose_floor.py`).
- Predicted mechanical floor (labels ~ Bernoulli(0.671), side+entry fixed):
  **E[net EV/bet] = +0.2219**. Observed shuffle mean (re-fit model) = **+0.1957**.
  They match → the floor is base-rate × cheap-side, not skill.
- Confirmatory two-null test (`confirm_baserate_floor.py`, 400+400 shuffles):
  - MARGINAL-preserving shuffle (keeps YES≈0.67) → mean net EV = **+0.2013**
    (matches the placebo null +0.190 — same mechanical floor).
  - BALANCED 50/50 shuffle (removes base rate) → mean net EV = **+0.1310**.
  - Floor attributable to YES base rate = **+0.0703**.
- The floor has TWO mechanical components, neither is skill:
  1. **Base-rate harvest** (+0.070): YES resolves 67% but is bought at ~0.33.
  2. **Cheap-side selection** (+0.131, the balanced-shuffle residual): the
     bounded-PnL + flat 1-share stake rewards buying ANY low-priced side — a $0.33
     contract pays 0.5−0.33 = +0.17 gross even at a coin-flip outcome. The edge rule
     systematically picks the cheap side, so flat EV is positive under random labels.

Signal genuinely above the placebo floor ≈ 0.3521 − 0.201 = **~+0.15/bet**, but its
own permutation p≈0.04 and the frozen CI lower bound (−0.19, from
`results.json`) already straddles 0, so even the above-floor remainder is **not**
established at p<0.05.

---

## (2) LEAKAGE AUDIT (independent re-derivation from features.parquet)

### A. Entry strictly before election — **PASS**
- PRIMARY (n=38): all `decision_time < election_date`. **min margin = 7.0 days**
  (T-7 by construction; min=max=median=7.0).
- Full executed ledger (1476 bets, all horizons): all strictly before;
  **min margin = 1.0 day** (the T-1 horizon). Bets with margin ≤ 0: **0**.
- Underlying real feature table: all before; min margin 1.0 day.
- No post-resolution settle-to-0/1 quote entered any bet. ✔

### B. No settlement values in price fields — **PASS**
- PRIMARY price range [0.11, 0.9695], mean 0.501. 0 prices within 0.02 of 0 or 1.
- All in filter band [0.02, 0.98]. Entry-price range [0.030, 0.647].
- Decisive: rounded-price == label rate = **0.368** (full ledger 0.388) — well below
  0.5. A settled price would match the label ~100%. **Prices are NOT settlements.** ✔
  (This is also the recon's "corrupted price→label sign": the price is genuinely a
  pre-resolution quote, but it does not face the labeled contract — see D.)

### C. No label / winner / text features in model inputs — **PASS**
- Logit inputs = price/time/cross-venue only. `forbidden_columns_used_as_input = []`,
  `text_or_winner_cols_used_as_input = []`.
- Max |corr(input, label)| = **0.295** (vol_30d); none ≥ 0.95. No smuggled label. ✔

### D. Duplicate markets inflating n — **FAIL (n-inflation + incoherent labels)**
- PRIMARY: **38 bets but only 28 unique race_ids** (0 duplicate market_ids).
  10 races carry 2 "canonical" contracts each → each counted as 2 independent bets.
- **The duplicates have CONTRADICTORY labels.** Of 17 multi-contract T-7 races, **11
  resolve to opposite labels across venues** — in 10/11 it is exactly
  `polymarket→label 1, predictit→label 0` (race 55 reversed). Examples:
  - race 37: polymarket price 0.965 → label 1; predictit price 0.91 → label 0
    (both priced the SAME outcome ~93% likely, yet labeled opposite).
  - race 35: polymarket 0.13 → label 1; predictit 0.77 → label 0.
  A single race has ONE winner; opposite labels per venue ⇒ the canonical-contract /
  `is_inverted` resolution is applied **inconsistently per venue** (a data-build bug),
  not real-world disagreement.
- **Effect on the result:** of the +13.379 total net PnL, **+9.848 (74%) comes from
  the 20 bets on these 10 contradictory duplicate races**; only +3.531 from
  single-contract races. The lone positive cycle (2022: +11.754) has **26 bets but
  only 16 unique races**. De-duplicating to one canonical contract per race would
  roughly halve the apparent edge and remove the structural double-count.

---

## SENSITIVITY (from frozen `results.json` grid + audit)

- **Fees/slippage:** gross +0.4087 → net +0.3521 (PredictIt 0.07/share, Polymarket
  0.04/share). Fee drag ≈ −0.057/bet; the edge "survives" fees only nominally because
  the underlying gross is itself the base-rate artifact.
- **Stake scheme:** flat_unit +0.3521 vs capped-Kelly **+0.0816** — a 4.3× swing.
  Kelly's +0.0816 ≈ its own placebo null (+0.0763) → no real signal. Result is
  highly stake-convention dependent.
- **Entry horizon:** T-1 +0.3316, T-7 +0.3521, T-30 +0.2107 — same sign, all sit on
  the same base-rate floor.
- **Edge threshold:** all positive cells share the floor; market_null (thr-equivalent)
  places 0 bets, confirming any positive EV comes only when the edge rule re-injects
  the base rate via side selection.
- **De-duplication (D):** removing contradictory duplicate races cuts ~74% of PnL.

## POWER

Effectively **~5 cycle blocks**, and only **2** carry Polymarket (2022, 2024). The
single positive cycle is 2022 (+11.75), itself 74%-driven by the 10 contradictory
duplicate races. After collapsing duplicates there are **~28 independent race-bets
across ~4 usable cycles** — far below what is needed to call a per-bet edge real at
p<0.05. The frozen cycle-block 95% CI is **[−0.1867, +0.4636]** (lower bound ≤ 0).
**Not enough power to declare an edge; "insufficient evidence" stands.**

---

## BOTTOM LINE

- `placeboEvCollapsedToZero`: **FALSE** → **harness LEAKS** (null mean +0.19).
- Leak location: **(i)** flat-stake bounded-PnL harvests the YES base-rate (metric
  leak); **(ii)** contradictory cross-venue labels double-count races (n + label-build
  leak in section D). NOT a timing leak (A clean) and NOT a feature leak (C clean).
- Edge does **not** survive as real alpha: nominal net +0.3521 is ~0.19 mechanical
  floor + an above-floor remainder whose CI straddles 0; Kelly variant ≈ pure floor.
- Edge is **concentrated in one cycle (2022)** and 74% in 10 contradictory duplicate
  races.

**No trustworthy positive EV. Insufficient evidence / no edge after fees + leakage.**
