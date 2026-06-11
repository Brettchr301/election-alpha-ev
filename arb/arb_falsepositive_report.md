# Cross-Venue Arbitrage — False-Positive & Simultaneity Audit

**Date:** 2026-06-05
**Scope:** Every claimed TRUE market-neutral arb in `arb/true_arb_ledger.parquet` (built from `data/xvenue_panel.parquet`).
**Verdict:** **0 true arbs survive a strict (<=1h) simultaneity gate.** All 6 "locks" that survive fees in the relaxed <=24h window are **stale-quote artifacts** from a single race (2022 Senate NC), matched 8.2–20.0h apart. Engine is deterministic, leakage-free, and direction-normalized correctly.

---

## 1. What was audited

- Panel: 403 comparable rows, 17 races, **single venue pair only: `polymarket|predictit`**. Kalshi absent from all raw files (reported 0, not fabricated). Manifold excluded as play-money. All 403 rows `dir_ok_a & dir_ok_b == True`; all `days_to_election > 0` (no leakage). Both assertions in `arb_engine.py:main()` pass.
- Re-ran `python arb/arb_engine.py` from clean — **bit-identical** output (deterministic).

## 2. Gate 1 — Direction normalization (NOT a Dem-vs-Rep mismatch)

PASS. `winp = P(SAME winner side)` aligned across venues. Cross-venue agreement is strongly positive:

- `corr(winp_a, winp_b) = +0.951` over all 403 rows. A Dem-vs-Rep mismatch (round-1's false-arb trap) would produce strong **negative** correlation; we see the opposite.
- Late-window (<=3d to election) means: `winp_a = 0.766`, `winp_b = 0.790` — both lean toward the realized winner side, consistent with the +0.86 corr discipline.
- Spot-check NC 2022: winner_party = R (Budd beat Beasley); panel winp_b (PredictIt) = 0.72–0.77 = P(R wins). Orientation correct.

**No direction false-positives found.**

## 3. Gate 2 — Simultaneity (the decisive gate)

The 6 surviving "true arbs" are ALL from `RACE|2022|SENATE|NC`. Their leg timestamps:

| Polymarket as_of | PredictIt as_of | gap | net locked |
|---|---|---|---|
| 2022-09-13 09:40 | 2022-09-13 01:29 | **8.2h** | 0.0218 |
| 2022-08-29 11:47 | 2022-08-30 04:23 | **16.6h** | 0.0040 |
| 2022-08-29 11:46 | 2022-08-30 04:23 | **16.6h** | 0.0133 |
| 2022-09-13 19:33 | 2022-09-13 01:29 | **18.1h** | 0.0500 |
| 2022-09-13 19:34 | 2022-09-13 01:29 | **18.1h** | 0.0313 |
| 2022-09-13 21:30 | 2022-09-13 01:29 | **20.0h** | 0.0127 |

**Max time gap = 20.0h. Min = 8.2h. NONE are simultaneous.**

Sensitivity (engine-confirmed and independently re-derived):

| tolerance | n true arbs | net profit |
|---|---|---|
| <=15 min | **0** | 0 |
| <=60 min (1h) | **0** | 0 |
| <=6h | **0** | 0 |
| <=12h | 1 | 0.0218 |
| <=24h | 6 | 0.1331 |

**100% of the "arbs" vanish at <=1h and <=15m.** First one appears only at <=12h. Every claimed arb is a stale-quote artifact.

### Why they are stale-quote artifacts (fresh-vs-stale trap)
The PredictIt NC leg in the panel has only **6 distinct timestamps** pinned at 0.72–0.77 (Aug 30 – Oct 11), matched against a **moving** Polymarket quote (0.538 → 0.846, 17 distinct timestamps). The "spread" is the distance between a fresh Polymarket quote and a stale PredictIt quote hours away — not a co-existing price gap. (Note: the raw PredictIt R-general series actually had ~90 distinct timestamps; the panel's 6 is a downstream artifact of the 24h nearest-merge against sparse late-2022 Polymarket overlap — the staleness is intrinsic to that merge, not the raw feed.)

## 4. Gate — Both legs pre-resolution

PASS. All 403 panel rows `as_of < election_date`; min `days_to_election = 0.504`. The 6 NC arbs sit 55–70 days pre-election. No post-resolution leakage.

## 5. Gate — Complement is a genuinely tradeable contract (not synthesized)

PASS. PredictIt's NC 2022 Senate market is genuinely two-sided: both a "Republican" (P=0.54–0.87) and a "Democratic" (P=0.14–0.47) contract exist as separately tradeable contracts in `nat_other.parquet` (140 rows each). The engine's complement leg `(1 - exp_price)` corresponds to a real PredictIt NO/opposite-party contract — **not synthesized**. Fees on the complement leg are correctly charged as a PredictIt leg.

## 6. Fee robustness

A true lock requires net profit > 0 in BOTH resolution branches after round-trip fees on BOTH legs. Independently re-implemented the lock and stress-tested fees:

| fee scenario (poly / PI-profit / PI-withdraw) | <=15m | <=1h | <=24h |
|---|---|---|---|
| Baseline 2% / 5% / 10% | 0 | 0 | 6  (net 0.1331) |
| Pessimistic 3% / 7% / 10% | 0 | 0 | 4  (net 0.0725) |
| Very pessimistic 4% / 10% / 10% | 0 | 0 | 2  (net 0.0183) |

- **Survives PredictIt fees: NO at any real simultaneity window.** PredictIt's 5%-profit + 10%-withdrawal round-trip alone demands ~16pt of edge on a winner-side leg; the max <=1h gross spread is only **7.22pt**, and the best <=1h net locked is **−0.072 (a loss)**.
- **Survives pessimistic fees: NO** at <=1h. Even at <=24h the artifact count erodes 6 → 4 → 2.
- Zero-fee ceiling at <=1h: max gross spread = 0.0722 — even free trading wouldn't clear PredictIt's fee hurdle.

## 7. How many survive a strict audit?

**ZERO.** Requiring (a) correct direction, (b) <=1h simultaneity, (c) both pre-resolution, (d) net profit > 0 in both branches after fees, (e) a real tradeable complement — **no claimed arb survives.** Gates (a), (c), (e) pass cleanly; gate (b) eliminates all 6, and gate (d) independently confirms they'd be losses at <=1h regardless.

## 8. Convergence (relative-value) note

The reported convergence EV (+0.30/bet, 99% win) is correctly self-flagged in `arb_results.json` as **hindsight-contaminated**: `winp` is oriented to the realized winner, so it bets the already-known winner. Not a tradable signal; consistent with v2's null beat-the-line finding. Not counted as arb.

## 9. False positives found

1. **6 "true arbs" (2022 Senate NC, <=24h window)** — stale-quote artifacts, legs 8.2–20.0h apart. Eliminated by the <=1h gate.

No direction-mismatch, leakage, or synthesized-complement false positives were found. The engine's own headline (`verdict` field) already disclaims these 6 honestly; this audit confirms the disclaimer with independent numbers.

## 10. Liquidity caveat

No order-book depth exists in this historical data. Even the (non-surviving) <=24h artifacts are "apparent at the quoted price" only and would require live order-book confirmation plus a conservative max-size model with capital lockup to resolution. Not executable.

---
**Files:** `arb/arb_engine.py`, `arb/panel.py`, `arb/true_arb_ledger.parquet`, `arb/arb_results.json`, `data/xvenue_panel.parquet`, `data/nat_other.parquet`.
