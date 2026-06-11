# FINAL ADVERSARIAL VERDICT — arb2 (election prediction-market arbitrage)

**Date:** 2026-06-05
**Scope:** Three edge classes (A cross-venue, B sum-to-one Dutch book + conditional/nested + head-to-head) under SIMULTANEITY + FEES + 1–2 min EXECUTION LAG + tradeability/legal screen.
**Stance:** Adversarial. Assumed overclaiming; key numbers independently re-derived from raw parquet, not trusted from the prior-phase reports.

---

## HEADLINE VERDICT: **NO-GO**

There is **no real, executable, fee-AND-lag-surviving, bot-tradeable, US-legal positive-EV arbitrage** in this dataset across any of the three edge classes. Two independent kill-shots, either of which is sufficient:

1. **EV kill-shot:** At a realistic 1–2 min execution lag, every positive-net candidate either (a) is not genuinely simultaneous (legs priced days apart), (b) is a direction/contract-labeling artifact, or (c) cannot be filled because the offsetting probability mass is unquoted (unbid loser leg / market-open transient). Standing overround on mature liquid partitions is **~0.8%, below the 2% minimum round-trip fee.**
2. **Tradeability/legal kill-shot:** 100% of lag-and-fee survivors sit on venues that are **not both bot-tradeable and US-legal** — they require a PredictIt leg (no order-placement API) and/or the international Polymarket CLOB (US-geoblocked). The two venues that ARE bot-tradeable + US-legal (Kalshi, Polymarket US / QCX DCM) have **zero edges in the dataset** (no Kalshi series was ever collected; Polymarket US post-dates the entire data window).

---

## Would I bet real money? — **No.** Not on any venue, under any condition this dataset supports.

The dataset contains no edge that is simultaneously (i) real, (ii) fee-surviving, (iii) lag-surviving at 1–2 min, (iv) fillable at the quoted offset, and (v) placeable by a bot on a US-legal venue. Any single one of those five gates kills every candidate; in practice multiple gates kill each one. I would only revisit the question with **live order-book data from Kalshi and/or Polymarket US**, which does not exist here.

---

## Best edge class and why it still fails

| Class | Best raw gross | Best net (fees) | Survives 1–2min lag? | Tradeable+legal? | Disposition |
|---|---|---|---|---|---|
| **A — Cross-venue** (Poly-intl × PredictIt) | 0.32 tight / 0.86 all-window | **+0.184 @ lag1 (1 survivor), 0 @ lag2** (tight) | No (0 at 2-min) | **No** (PredictIt = no API; Poly-intl = US-blocked) | Artifact + untradeable |
| **B — Sum-to-one** (single-venue Poly-intl) | 0.65 | **+0.50 @ lag1 (113 ticks)** — but all 0-of-N-real fill | No (unfillable) | **No** (Poly-intl US-blocked) | Unbid-leg / open transient |
| **Conditional / nested** (single-venue Poly) | 0.016 (1.6¢) | **−0.024 (negative), 0 survivors at every lag** | No | (moot) | Clean null even at **zero fees** |
| **Head-to-head** | — | — | — | — | 0 candidates (1 group, no separable component) |

**The "best" edge class on paper is B (sum-to-one)** — it has the largest nominal net edges (+0.50 at lag1). But every one of its 113 lag-1 "survivors" is a phantom: the apparent overround exists only because one or more legs are **unbid/unpriced**, so you cannot actually complete the basket. The mature, fully-quoted partitions show a median overround of **0.8%, below the 2% two-leg fee floor**. So B's true standing net edge is **negative**.

---

## Net edge after fees-and-lag (re-derived)

- **Cross-venue, genuinely-simultaneous (≤15 min) subset:** lag0 = 1 survivor (+0.251), lag1 = 1 survivor (+0.184), **lag2 = 0**, lag5 = 0. The single lag-1 survivor is **RACE|2022|SENATE|AZ**, and I traced it to raw quotes: Polymarket leg ≈ 0.338 vs PredictIt "Which party will win the 2022 U.S. Senate election in Arizona? :: Democratic" ≈ 0.66 (median 0.63 = P(Kelly)). The venues actually **agree** on P(Kelly) ≈ 0.5–0.66; the 0.32 "gap" is a **direction-normalization failure** where one leg is P(D=Kelly) and the other is P(R=Masters). Not arb. The base detector already flagged it `is_lock=False`. → **Net edge ≈ 0 / NULL.**
- **Cross-venue, all-window (≤240 min nominal, actually unbounded):** 1,425 "survivors" at lag1, max net +0.667 — **all fake.** I confirmed every top survivor has **dt_min = 6,935–39,727 minutes = 4.8 to 27.6 DAYS between the two venues' quotes.** These are stale-quote price-drift artifacts, not lockable simultaneous arbs. Of 8,445 gross-positive pairs, only **2 are within 1 min, 4 within 2 min, 11 within 5 min** — and that genuine simultaneous subset is net-negative at every lag including lag0.
- **Sum-to-one:** 113 net-positive ticks at lag1 (median +0.020, max +0.50) — **all 0-of-N-real fill mode** (unbid legs). Audited top survivor "Arkansas Governor Democratic Primary" (best net 0.63): a brand-new 2-leg 2026 market (opened 2025-12-05) where Love ≈ 0.13 and Xayprasith-Mays is stale-low; the missing ≈0.40 mass is simply unpriced, so the book cannot be completed. → **True standing net edge negative (0.8% gross < 2% fee).**
- **Conditional/nested:** **0 net survivors at every lag.** Max gross = 1.6¢ on near-zero-price longshot pairs (Michelle Obama P(pres) vs P(nom)); negative after any fee, and even at **zero fees** the largest lockable gross is 1.6¢ — microstructure noise, not a Dutch book.
- **Head-to-head:** structurally absent (1 group, no separable standalone component to cross-check). Honest null.

---

## Tradeable + legal screen (the second, independent kill-shot)

**Venues that are BOTH bot-tradeable AND US-legal as of June 2026:** only **Kalshi** (RSA-PSS-signed trading API, CFTC-regulated, automation encouraged) and **Polymarket US / QCX LLC DCM** (CFTC Amended Order of Designation 2025-11-25, launched 2025-12-03, Ed25519 Retail API, 23 REST + 2 WS endpoints).

**Mapping each surviving edge class to a venue:**
- **(A) Cross-venue survivors** are ALL `polymarket × predictit`. The **PredictIt leg has no order-placement API** (read-only public JSON feed; trades are web-UI only; CFTC no-action relief, not a DCM; ~$3,500/contract cap + 10% withdrawal + 5% profit fees). The **Polymarket leg is the international CLOB**, geoblocked for US IPs and ToS-barred for US persons since the 2022 CFTC settlement. So this class is **neither bot-executable nor US-legal.**
- **(B) Sum-to-one survivors** are single-venue **international Polymarket** — US-geoblocked.
- **Conditional / head-to-head:** 0 survivors anyway.

**The two clean venues have zero edges in the data:** empirically verified — the only real-money platforms present are `polymarket`, `polymarket_gh`, `predictit` (plus play-money `manifold`, excluded). **`kalshi` present = False.** Polymarket US (QCX) post-dates the entire data window, so an edge measured on the international CLOB does **not** automatically transfer (different order books, intermediated DCM model).

→ Even if an EV edge existed, it would be **un-capturable by a US bot.** This is fully independent of the EV null.

---

## Executable-size caveat (no historical depth)

**There is zero order-book depth in this dataset.** All price series are last-trade / mid quotes (nat_polymarket + PredictIt are **daily granularity** — 0.00% of consecutive gaps ≤5 min; nat_arbdb_github Polymarket is intraday, 57% gaps ≤60s). Therefore:
- The minute-lag stress on the daily legs is **haircut-driven, not real-requote** (no real quote exists inside a 1–2 min window for daily legs), modeled by moving fills toward leakage-free contemporaneous fair value (haircut 0.20/0.30/0.50 at 1/2/5 min).
- **No claim about executable notional size can be made.** Even the phantom sum-to-one "survivors" fail precisely because the offsetting leg has **no visible offer to lift** — which is itself a depth-zero condition. Any future GO would be strictly **GO-PENDING-LIVE-LIQUIDITY**, contingent on capturing real top-of-book + depth on a tradeable venue.

---

## Reproducibility (numbers are real)

All figures above were re-derived from raw parquet in `.\data\` and cross-checked against the arb2 detector outputs:
- Platforms present: `nat_polymarket`=[polymarket]; `nat_other`=[manifold, predictit]; `nat_arbdb_github`=[polymarket, polymarket_gh]; **kalshi absent.**
- Survivor venue pairs (lagstress.json): `{('polymarket','predictit')}` only.
- Survivor dt_min range: **6,935–39,727 min (4.8–27.6 days)** — confirms non-simultaneity.
- Simultaneity audit: ≤1min=2, ≤2min=4, ≤5min=11, ≤15min=33 of 8,445 gross-positive pairs.
- AZ Senate 2022 tight survivor: PredictIt `:: Democratic` = P(Kelly) median 0.63; Polymarket leg ≈ 0.338 ⇒ orientation artifact (one leg P(D), other P(R)).
- Sum-to-one gross full-coverage overround: **median 0.008 < 0.02 fee floor.** Arkansas Gov Dem Primary "0.63" = 2-leg market opened 2025-12-05, missing ≈0.40 mass unpriced.
- Conditional: max gross 0.016, max net −0.024, **0 survivors even at zero fees.**

Source artifacts: `arb2/lagstress.{py,json}`, `arb2/detect_xvenue.{py,json}`, `arb2/detect_sumtoone.{py,json}`, `arb2/detect_conditional.{py,json}`, `arb2/tradeability.md`, `arb2/data/market_groups.parquet`.

---

## SINGLE BEST NEXT LEVER

**Capture live, simultaneous, top-of-book + depth order-book snapshots from the two clean venues — Kalshi (signed trading API) and Polymarket US / QCX DCM (Retail API) — on overlapping 2026 contracts, sampled at sub-second-to-minute cadence.**

This is the only move that can flip the verdict, because:
- It puts a price series on the **only venues that are both bot-tradeable and US-legal** (eliminating the legal kill-shot).
- It provides **real depth**, so executable size and true post-lag fills can be measured instead of haircut-modeled (eliminating the depth caveat).
- Kalshi × Polymarket-US is a **genuine cross-venue pair on US-legal rails** — the structurally missing pair that this entire null rests on. If any real cross-venue divergence exists post-2025, it lives there and nowhere in this dataset.

Concretely: stand up a WS/REST capturer for matched Kalshi + Polymarket-US 2026 election contracts (presidential primaries, Senate/Governor races), log full L2 books with synchronized timestamps, then re-run the three detectors with **real simultaneity (sub-second), real depth, and real fills** — no haircuts. Until that data exists, the arbitrage thesis is **NO-GO / un-evidenced on tradeable rails.**
