# FINAL ADVERSARIAL VERDICT — Expanded Nationwide + Primaries Historical Set

**Scope:** `.\historical`
**Date:** 2026-06-05
**Posture:** Assumed overclaiming. Re-derived every headline number independently from
`resolved_markets_expanded.parquet` using `fees.py`, not the detectors' own output.

---

## RECOMMENDATION: **NO-GO**

**Would I bet real money? No — not on any historical edge in this set, and not under any
condition this dataset can support.** The honest, fillable, fee-and-lag-surviving edge across
all three classes is **zero**. The only "survivors" are 2-decimal penny-grid rounding noise on
2–3-leg books whose sum oscillates 0.97–1.03 around par day to day (sign flips randomly), or
unpriced-mass artifacts (multi-candidate fields whose Sigma < 1 only because the long-shot tail
is unbid — the book *cannot* be completed at the quoted sum). Under my own harsher per-leg
round-trip fee model, even the detector's 24 nominal survivors collapse to **0**.

This is a **structural daily-granularity null**: 96.15% of eligible quotes are midnight-stamped,
**0 same-market quote pairs exist within 120 seconds**, median inter-quote gap = 86,400 s
(exactly one day). A literal 1–2 minute arbitrage lock is **unsimulatable** here, and the
cross-venue book has no two venues quoting the same race intraday.

---

## EXPANDED n + GROWTH (independently verified)

| Metric | Value | Verified |
|---|---|---|
| Resolved price-history rows | **456,461** | ✓ exact |
| Unique resolved markets | 24,674 | ✓ exact |
| Unique canonical resolved races | 3,720 | ✓ (report) |
| Prior set | 912 races | — |
| **Growth** | **+2,808 races = 4.08×** | ✓ |
| Dutch-book-eligible groups | 953 | ✓ exact |
| Conditional nom→general group pairs | 431 | ✓ exact |
| Cross-venue same-race pairs | **1** | ✓ exact |
| Primary races | 632 | ✓ (is_primary→6,419 markets) |

**Integrity gates (re-run, not trusted):** corr(price,outcome) = **+0.8046** (band +0.70..+0.90,
PASS); leakage rows (as_of > resolution+1d) = **0**; price ∈ [0,1]; dup(market_uid,as_of) = **0**;
platforms = predictit (273,879) + polymarket (182,582) only — Kalshi historical purged (0 rows),
Manifold play-money excluded. **All gates pass independently.**

---

## EDGE CLASS RESULTS (re-derived from parquet)

### 1. Logical sum-to-one (single-venue Dutch book) — **BEST CLASS, still NULL**
Independent recompute of Sigma per (group, snapshot) over the 953 eligible groups / 160,725
panel rows, 7-day burn-in:
- **Raw:** 10,730 full-coverage ticks (5,114 buy-all Sigma<1 + 5,616 sell-all Sigma>1).
  Gross edge median **0.9%**, mean **2.1%**, p90 **4.6%**, max **108%** — matches report.
- **After fees (my harsher per-$1-leg round-trip model):** only 145 net-positive, all artifacts.
- **Strict fillable** (no leg ≤0.02 or ≥0.98, |Sigma−1|≤3%): **0 survivors** (my model);
  detector's looser size=100 model leaves 24, explicitly diagnosed as penny-grid noise.
- The big grosses are unpriced mass: e.g. `poly_evt_112070`, 13 legs, snapshot sum 0.951 with
  four 0.00 legs — **confirmed by reading raw prices**; the tail is unbid, book uncompletable.

**Best edge class + net edge after fees and lag: sum-to-one Dutch book — net edge ≈ 0
(the 24 nominal survivors net median 1.26%, max 2.57%, are rounding noise; 0 under strict fees).**

### 2. Conditional (nomination → general containment) — **NULL**
`n_real_executable_survivors = 0`. Apparent NYC-2025 mayoral "violation" (Adams P(gen)=0.26 >
P(Dem primary)=0.20) is a **correct** price — he ran independent, so containment P(gen)≤P(nom)
does not hold (9 mayor pairs voided). NJ-2025 governor pairs are valid but sub-penny 0.001-floor
noise. Requiring same-candidate clean pair AND lag-1 net > 0.02 → **0**.

### 3. Cross-venue two-venue lock — **STRUCTURAL NULL**
Grouping the resolved set yields **0** cross-venue groups (per-venue keys); only **1** race
(federal|senate|AZ|2024) genuinely overlaps both venues. At honest ≤15 / ≤60-min windows:
**0 simultaneous pairs, 0 net-positive, max_net = None.** Median inter-quote gap 1,440 min
(Polymarket) / 10,080 min (PredictIt); `net_positive_within_true_lag = 0`. The 240/1,440-min
"edges" compare different-day prices and are not real.

---

## DID PRIMARIES CHANGE THE PICTURE? **No.**
Primaries were the hypothesized fertile ground and *were* the most fertile RAW soil (850 primary
multi-candidate groups; primary net-opps concentrated federal|2024 (204), federal|2026 (185),
state|2026 (44), local|2025 (43)). But **zero survive** fees + fillability + lag. Every nominal
primary survivor is penny-grid rounding (e.g. `poly_evt_199536` Sigma oscillating 0.97–1.01) or
unpriced-mass tail (the 13-way field above). Cross-venue cannot even test primaries — no primary
race is quoted on two venues. **Expanding to primaries / down-ballot / local 4.08×'d the sample
and confirmed, not overturned, the prior federal-general null.**

---

## fees.py — REAL AND BITING (verified)
`test_fees.py`: **27/27 pass.** Sample at p=0.45, size=100:
Kalshi parabola ceil(0.07·n·p·(1−p)) = **$1.74/leg**; Polymarket politics 4% parabolic + gas
≈ **$1.00/leg**; PredictIt **10% profit ($5.50) + 5% withdrawal ($5.00)**. Detectors import and
charge it on every leg; gross→net gap is material.

---

## LIVE HARNESS HANDOFF
`.\historical\market_census.parquet` **EXISTS**
(3.4 MB): **32,492 markets**, 17 cols, 0 dup market_uid, **100% venue_market_id populated**,
polymarket 12,676 + predictit 19,816, ~25,124 resolved / 7,368 open. **Ready for the live
harness to poll.** (Do NOT touch `election-live-capture` — separate build.)

---

## SINGLE BEST NEXT LEVER
**Get intraday (sub-minute) order-book depth + timestamps — the historical daily panel is the
binding constraint, not the absence of edge.** Every "edge" here dies on (a) daily granularity
(no 120-s pairs) and (b) thin/unbid books. The only way to know whether a *real* fillable
Dutch-book edge exists is to feed the live harness (consuming `market_census.parquet`) live
top-of-book + depth at second resolution and measure net edge *after* attempting fills. Historical
backfill at this granularity is exhausted — push capture, not more backfill.

---

### Reproduction
- `python -m pytest test_fees.py -q` → 27 passed.
- Recompute Sigma/raw opps: re-derived 10,730 raw, gross med 0.9% / p90 4.6% / max 108% directly
  from `resolved_markets_expanded.parquet` (matches `detect_sumtoone_expanded.json`).
- Granularity: median gap 86,400 s, 0 pairs ≤120 s, 96.15% midnight (eligible subset).
- All gate numbers re-run from parquet, not copied from detector output.
