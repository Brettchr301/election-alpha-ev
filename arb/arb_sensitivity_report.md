# Cross-Venue Arbitrage — Fee / Size / Robustness Sensitivity Report

**Date:** 2026-06-05
**Scope:** Stress-test the TRUE market-neutral arbs surviving the base run, across (A) fee assumptions, (B) the simultaneity window, and (C) a size/slippage haircut. Determine whether anything is robust across cycles and venue-pairs.
**Substrate:** `data/xvenue_panel.parquet` — 403 direction-normalized rows, 17 races, **one** venue pair only: `polymarket|predictit`. (Kalshi absent from all raw files; Manifold excluded as play-money.)
**Engine:** `arb/arb_sensitivity.py` (mirrors `arb_engine.py`'s `two_leg_lock_net`; deterministic; re-ran clean).
**Outputs:** `arb/arb_sensitivity_results.json`, this report.

---

## TL;DR

The base run found **0 true arbs under a real ≤1h simultaneity gate** and **6 apparent locks only in the relaxed ≤24h window**, all from a single race (2022 Senate NC). The sensitivity sweep confirms those 6 are **fragile, single-race, single-cycle, single-venue-pair stale-quote artifacts**, not a strategy:

1. **Pessimistic fees change nothing** — the binding cost is PredictIt's withdrawal fee, not Polymarket's taker.
2. **PredictIt's 10%/5% is THE killer** — removing it turns 6 arbs into 235; removing *just the 10% withdrawal* recovers 198. The strategy is dead because of one venue's cash-out tax.
3. **A 2.56-cent/leg slippage haircut wipes out every arb.** With NO depth data, that is well inside the plausible price-impact range on thin election books.
4. **Total concentration:** 6/6 arbs are one race, 2022, on the only venue pair that exists in the data.

**Verdict: NOT robust. One-pair, one-cycle, one-race, and only at a non-simultaneous (≤24h) window with frictions that real execution would erase.**

---

## (A) + (B) Fee × Simultaneity Grid

Cell = `n_true_arbs | total_net_locked_profit` (per $1 payout-unit), TRUE two-leg lock, net of round-trip fees on both legs, no size haircut. Gate is `dt_minutes ≤ X` between the two legs.

| Fee scenario | ≤30m | ≤60m | ≤120m | ≤360m | ≤720m | ≤1440m (24h) |
|---|---|---|---|---|---|---|
| **base** (Poly 2%, PI 5%+10%) | 0 \| 0.000 | **0 \| 0.000** | 0 \| 0.000 | 0 \| 0.000 | 1 \| 0.022 | **6 \| 0.133** |
| **pessimistic** (Poly **5%**, PI 5%+10%) | 0 \| 0.000 | **0 \| 0.000** | 0 \| 0.000 | 0 \| 0.000 | 1 \| 0.022 | **6 \| 0.133** |
| predictit_zero_fees (PI 0%+0%) | 2 \| 0.035 | 8 \| 0.156 | 15 \| 0.363 | 47 \| 1.586 | 98 \| 3.344 | **235 \| 8.282** |
| predictit_no_withdraw (PI 5%+**0%**) | 2 \| 0.035 | 4 \| 0.080 | 10 \| 0.262 | 38 \| 1.305 | 78 \| 2.809 | 198 \| 6.800 |
| predictit_no_profit (PI **0%**+10%) | 0 \| 0.000 | 0 \| 0.000 | 0 \| 0.000 | 0 \| 0.000 | 2 \| 0.056 | 12 \| 0.361 |
| all_zero_fees (frictionless) | 8 \| 0.085 | 24 \| 0.415 | 35 \| 0.795 | 95 \| 2.971 | 174 \| 6.104 | **402 \| 14.701** |

### Reading the grid

- **Base vs pessimistic are IDENTICAL in every cell.** Doubling-plus the Polymarket taker (2%→5%) does not destroy or create a single arb. **Polymarket fees are not the binding constraint.** The locked-profit margins here are large relative to a 3-point Poly fee swing because the cheap leg is usually Polymarket and the *complement* notional is small.

- **PredictIt's withdrawal fee is the venue-killer — isolated three ways:**
  - Zeroing **both** PredictIt fees: 6 → **235** arbs at 24h (and the first sub-hour arbs appear: 0 → 8 at ≤60m). 39× more arbs.
  - Zeroing **only the 10% withdrawal** (keep 5% profit): 6 → **198**. Recovers ~84% of the frictionless gain. **The withdrawal fee alone is responsible for the overwhelming majority of the deadness.**
  - Zeroing **only the 5% profit fee** (keep 10% withdrawal): 6 → 12. Trivial change. The profit fee barely matters next to the withdrawal tax.
  - Mechanism: a winner-side leg bought at price p returns, after PredictIt fees, `(p + (1-p)·0.95)·0.90`. To merely break even on that leg vs. its 1-p complement you need roughly a **16+ point** raw edge. Max ≤1h spread in the data is **7.2 points** — structurally impossible to clear.

- **Simultaneity is the other guillotine.** Under realistic fees (base/pessimistic), arbs exist **only** at ≤720m (1 arb) and ≤1440m (6 arbs). **At ≤360m: zero. At ≤120/60/30m: zero.** Even in the *frictionless* upper-bound row the count collapses from 402 (24h) to 8 (30m) — i.e., ~98% of even the idealized "arbs" are non-simultaneous and depend on pairing a fresh quote against a stale one.

---

## Simultaneity Enforced — Stale-Quote Audit

The 6 base-fee survivors carry these leg-to-leg time gaps (`dt_minutes`):

| race | dt_minutes (gap between legs) | gross spread | net locked/unit |
|---|---|---|---|
| 2022 SENATE NC | 1083.85 (≈18.1h) | 0.1824 | 0.0500 |
| 2022 SENATE NC | 1085.05 (≈18.1h) | 0.1637 | 0.0313 |
| 2022 SENATE NC | 491.37 (≈8.2h) | 0.1542 | 0.0218 |
| 2022 SENATE NC | 996.78 (≈16.6h) | 0.1259 | 0.0133 |
| 2022 SENATE NC | 1201.38 (≈20.0h) | 0.1451 | 0.0127 |
| 2022 SENATE NC | 995.38 (≈16.6h) | 0.1166 | 0.0040 |

**Max gap among "arbs" = ~20 hours; minimum = ~8.2 hours. ZERO are within a tradable window.** None survive a ≤6h gate; the *first* one appears only at ≤12h. The PredictIt leg in this race sat pinned at 0.72–0.77 across just 6 distinct timestamps while the Polymarket quote moved 0.54→0.85. Pairing a live Polymarket quote against a PredictIt quote 8–20h stale is the classic **fresh-vs-stale trap** (Hard Gate 2), not a lock you could have executed simultaneously. **All 6 base-fee "arbs" are stale-quote artifacts.**

---

## (C) Size / Slippage Haircut — modeling the missing depth

We have **NO order-book depth**. We proxy executable cost two ways on the 24h/base survivors:

- **`fill_frac`** — fraction of quoted size we can actually fill (depth unknown). Scales absolute profit linearly; per-$ return is invariant to fill fraction alone.
- **`slip_per_leg`** — cents of adverse price paid per leg from walking a thin book; added to entry cost on BOTH legs.

`total_net_locked_profit` (per $1 payout-unit) / `n_arbs`:

| slippage/leg | fill 100% | fill 50% | fill 25% | fill 10% | n_arbs |
|---|---|---|---|---|---|
| 0.0¢ | 0.1331 | 0.0666 | 0.0333 | 0.0133 | 6 |
| 0.5¢ | 0.0802 | 0.0401 | 0.0201 | 0.0080 | 5 |
| 1.0¢ | 0.0445 | 0.0222 | 0.0111 | 0.0044 | 3 |
| 2.0¢ | 0.0109 | 0.0055 | 0.0027 | 0.0011 | 1 |
| 3.0¢ | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |

**Slippage breakeven: a per-leg slip of just `0.0256` (2.56 cents) kills ALL six 24h arbs.** On thin election contracts a 2–3 cent walk-the-book is unremarkable. The entire edge lives in a sub-3-cent band of friction we cannot rule out without live depth.

Fill-fraction effect: even at the best (0¢ slip, 100% fill) the **total** locked profit across the whole 391-row 24h book is **$0.133 per $1 payout-unit on ~$5.11 of deployed capital (2.6%)**. If realistic depth caps fills at 10%, that whole-book profit is **~1.3 cents** — before slippage, before the capital sits locked ~55 days to resolution (annualizes to ~18.7% in the base run, but on a notional too small to matter).

---

## Robustness Across Cycles and Venue-Pairs

| dimension | value |
|---|---|
| TRUE arbs (base, 24h) | 6 |
| distinct races | **1** (`RACE|2022|SENATE|NC`) |
| distinct cycles | **1** (`2022`) |
| distinct venue pairs | **1** (`polymarket\|predictit` — the only pair in the data) |
| races in full panel | 17 |
| cycles in full panel | (2022 only in the computable substrate) |

**races_breakdown:** `{ "RACE|2022|SENATE|NC": 6 }` — 100% concentration.

This is the opposite of robust. Every surviving arb is the **same race**, the **same cycle**, on the **only venue pair the data can even form**. There is no second pair to diversify across (Polymarket|Kalshi = 0 obs, Kalshi|PredictIt = 0 obs — Kalshi is absent from the raw files; reported as zero, **not fabricated**). A genuine arb strategy would recur across many races/cycles/pairs; this recurs in one cell of one race.

---

## LIQUIDITY CAVEAT (plainly)

**What CANNOT be known from this data, full stop:**

- **No order-book depth exists anywhere in the dataset.** Every price is a single quoted level with **no size attached**. We cannot know how many contracts were available at 0.5376 on Polymarket or at 0.72 on PredictIt at any timestamp.
- Therefore **every "apparent arb" is apparent at the top-of-book quote only.** We cannot prove a single dollar was executable. The $0.133 whole-book figure assumes you could fill the full notional at the quoted price with zero impact — an assumption this data is structurally incapable of supporting.
- **Slippage is unmeasured and the edge is inside the noise.** The 2.56-cent/leg breakeven means a price impact smaller than one tick on a thin contract erases everything. We have no way to bound real impact without live books.
- **Capital lockup is real and unmodeled by venues.** Funds sit locked ~55 days to resolution; PredictIt also caps per-contract investment ($850/contract historically) and charges the 10% on withdrawal that already kills the math.
- **PredictIt withdrawal timing/queue, deposit limits, and the 8–20h quote staleness** mean the two legs could not have been crossed at the same instant in the first place.

**Bottom line:** Confirming *any* of these as a real, executable arb requires **live, simultaneous, depth-resolved order books on both venues** — exactly what is missing. Treat all figures here as upper bounds at quoted top-of-book.

---

## Conclusion

| Question | Answer |
|---|---|
| Survives PredictIt 10%/5% fees? | **No.** Removing PredictIt fees turns 6 arbs into 235; the 10% withdrawal alone explains ~84% of the deadness. With the fees, 0 arbs at any simultaneous window. |
| Survives pessimistic (Poly 5%) fees? | **Yes — but irrelevantly.** Identical to base in every cell; Polymarket fees are not the binding constraint. The strategy is already dead from PredictIt. |
| Simultaneity enforced? | **Yes.** 0 arbs at ≤6h; first at ≤12h; all 6 base arbs have 8–20h leg gaps. All are stale-quote artifacts. |
| Survives a depth/slippage haircut? | **No.** 2.56¢/leg of slippage kills all of them; 1¢ leaves 3; the entire edge is sub-3-cent. |
| Robust across cycles & venue-pairs? | **No.** 1 race, 1 cycle, 1 venue pair. Maximal concentration. |
| False positives found | The 6 "true arbs" are all false positives under a real simultaneity gate (stale-quote fresh-vs-stale trap). |

The cross-venue arbitrage lever is, on this historical multi-venue data, **a null**: no real, executable, simultaneous, fee-and-slippage-surviving market-neutral arb exists. The only positive numbers are non-simultaneous, single-race, PredictIt-fee-fragile, and depth-unconfirmable. This is consistent with the v2 finding that the forecasting lever was also a null.
