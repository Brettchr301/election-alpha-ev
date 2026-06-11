# Tradeability + Legal-Access Assessment

**Date:** 2026-06-05
**Question:** For each venue, can a bot programmatically place orders, and can a US person legally/practically do so? Then: do the lag-&-fee-surviving edges from the prior phase sit on venues that are BOTH bot-tradeable AND US-legal?

**Bottom line (spoiler):** The cross-venue "survivors" are Polymarket-vs-PredictIt pairs. PredictIt has **no order-placement API** (read-only, manual web only), so that leg is **not bot-tradeable** regardless. The sum-to-one / conditional edges are **single-venue Polymarket**, and the price data came from the **US-geoblocked international Polymarket** (USDC-on-Polygon). Combined with the prior phase's finding that *no* edge survives a realistic 1-2 min lag + fees with real liquidity, **there is no surviving edge that sits on a venue pair that is both bot-tradeable and legally accessible to a US person.** The null stands on tradeability grounds independently of the EV null.

---

## 1. Venue feasibility matrix

| Venue | Bot order placement? | Auth / capital | Rate limits | ToS / automation stance | US legal access? |
|---|---|---|---|---|---|
| **Polymarket (international CLOB)** | YES — `clob.polymarket.com`, `py-clob-client` | L1 wallet private key (EIP-712) + L2 API creds; fund Polygon wallet w/ USDC; EOA needs allowances | Public reads unauth; documented order/cancel endpoints; per-key throttling | Automation explicitly supported (official `Polymarket/agents` framework, SDKs) | **NO — geoblocked for US IPs since the 2022 CFTC settlement; ToS bars US persons** |
| **Polymarket US (QCX LLC, DCM)** | YES — separate "Retail API" (23 REST + 2 WS endpoints), Python/TS SDKs | Ed25519 API credentials after KYC/identity verification; intermediated DCM model | Documented but tier details thin (new, launched Dec 3 2025) | Automation supported (order create/cancel endpoints, official SDKs) | **YES — CFTC-regulated DCM; the only Polymarket product US residents may lawfully use** |
| **Kalshi** | YES — official trading API | RSA-PSS SHA256 request signing (KALSHI-ACCESS-KEY/TIMESTAMP/SIGNATURE), JWT; no stated capital minimum | Token-bucket per tier: Basic 200 read/100 write per s; Advanced 300/300; Premier/Paragon/Prime higher (app required) | Automation fully supported and encouraged | **YES — CFTC-regulated exchange, US-legal** |
| **PredictIt** | **NO** — read-only public data feed only; all trades via web UI | N/A for trading (no trading API) | Public price feed not built for HF programmatic access | **No trading API; automation effectively manual-web-only.** Operates under CFTC no-action relief (Ltr 14-130, amended 25-20 Jul 2025), not a DCM | Legal to use (no-action relief), but caps: ~$3,500/contract/participant post-Jul-2025 (was $850); 5,000-trader/contract cap removed Jul 2025 |
| **Manifold** | YES — API places bets/limit orders (API key) | API key; tiered memberships for rate/mana | Free reads; per-tier rate limits | Automation supported | **N/A — PLAY MONEY (Mana, non-redeemable). EXCLUDED from any real-money / real-EV claim.** |

### Per-venue notes

**Polymarket — two distinct products, do not conflate.**
- *International CLOB* (`clob.polymarket.com`, `py-clob-client`, USDC-on-Polygon): fully bot-tradeable, but **US-blocked**. This is the venue our historical price data came from (HuggingFace dump + arbdb_github, daily granularity, USDC pricing). A US-based bot cannot lawfully trade it.
- *Polymarket US* (QCX, LLC d/b/a Polymarket US; CFTC Amended Order of Designation 2025-11-25; launched 2025-12-03): a separate CFTC-regulated DCM with its OWN Retail API (Ed25519, 23 REST + 2 WS endpoints, Python/TS SDKs). This is bot-tradeable AND US-legal — but it did not exist during our data window, so we have **no historical liquidity/price data on it**, and any edge measured on the international venue does not automatically transfer (different order books, intermediated model, likely different fees/liquidity).

**Kalshi** — cleanest case: official API, RSA-signed auth, US CFTC-regulated, automation encouraged, generous rate tiers, no stated capital floor. Any edge with a Kalshi leg is in principle both bot-tradeable and US-legal. (Our dataset's `nat_other` contains only manifold + predictit; **no Kalshi price series is present**, so we never detected an edge with a Kalshi leg to begin with.)

**PredictIt** — the disqualifier for the cross-venue class. Public JSON price feed exists (research/read-only), but there is **no order-submission endpoint**; trading is web-UI-only and the feed is not designed for programmatic trading. So even when the data shows a Polymarket-vs-PredictIt price gap, you cannot place the PredictIt leg with a bot. Add the small-cap ($3,500/contract) and 10% withdrawal + 5% profit fees and it's neither bot-executable nor fee-friendly.

**Manifold** — has a real, automatable bet/limit-order API, but Mana is non-redeemable play money (M100 = $1 charity only). Excluded from real-money EV by mandate.

---

## 2. Cross-reference: do the lag-&-fee survivors sit on tradeable + legal venues?

From the LAG STRESS phase, the "survivors" by class:

- **CROSS-VENUE tight (<=15m, genuinely simultaneous):** lag0=1, lag1=1, lag2=0, lag5=0. The single lag-1 survivor is the AZ race31 thin mis-oriented tick the base detector already flagged `is_lock=False`. **Venue pair: Polymarket × PredictIt.**
- **CROSS-VENUE all-window survivors** (lag1=1425, etc.): proven stale-quote ARTIFACTS — top survivors have dt_min of 6,000-40,000 min (4-28 days between the two venues' quotes). Also all **Polymarket × PredictIt**.
- **SUM-TO-ONE:** lag1=113 / lag2=97, but every one fills **0-of-N-real** (no in-window liquidity) — primary/endorsement market-open transients or unbid-loser books. **Single-venue Polymarket.**
- **CONDITIONAL:** 0 survivors at every lag. **Single-venue Polymarket.**

Mapping each surviving class onto the matrix:

| Edge class | Venue(s) | Bot-tradeable? | US-legal? | Verdict |
|---|---|---|---|---|
| Cross-venue (tight, 1 survivor) | Polymarket(intl) × **PredictIt** | **NO** (PredictIt has no order API) | PredictIt yes / Polymarket-intl **NO** | **Un-capturable**: PredictIt leg can't be botted; Poly leg is the US-blocked intl venue |
| Cross-venue (all-window artifacts) | Polymarket(intl) × **PredictIt** | **NO** (same) | same | Un-capturable AND not a real arb (4-28 days apart) |
| Sum-to-one (113/97, 0-of-N-real) | **Polymarket(intl)** single-venue | YES (intl CLOB) | **NO** (US-geoblocked intl) | Even ignoring no-liquidity: US person can't trade intl Poly; would need to re-detect on Polymarket US (no data) |
| Conditional | Polymarket(intl) single-venue | YES (intl) | **NO** (US-geoblocked) | 0 survivors anyway |

### The two independent kill-shots

1. **EV/liquidity (prior phase):** no depth-backed, fee-AND-lag-surviving positive-EV lock exists at a realistic 1-2 min delay. Cross-venue genuine-simultaneous subset is net-negative at every lag; sum-to-one survivors all fill 0-of-N-real (no liquidity); conditional 0 everywhere.

2. **Tradeability/legality (this phase):**
   - Every cross-venue survivor needs a **PredictIt** leg, which has **no order-placement API** — not bot-executable at all.
   - Every single-venue survivor (sum-to-one, conditional) is on the **international Polymarket**, which is **geoblocked from US persons** and is the venue our data came from.
   - The genuinely US-legal + bot-tradeable venues — **Kalshi** and **Polymarket US (QCX)** — have **no edges in our dataset** (Kalshi: no price series collected; Polymarket US: post-dates the data window).

**Conclusion (stated plainly):** An edge that exists only on the international Polymarket (US-blocked) or that requires a PredictIt leg (no API) is **effectively un-capturable by a US bot.** That describes 100% of the lag-stress survivors. Even if a positive-EV lock had survived (it didn't), it would not have been placeable by a US-based automated trader.

---

## 3. What WOULD be tradeable (forward-looking, not a claim of edge)

To have any shot at a bot-tradeable, US-legal edge, future detection must run on data from venues that are themselves bot-tradeable AND US-legal:
- **Kalshi** (official signed API, CFTC-regulated) — collect a real Kalshi price series first; none exists in the current dataset.
- **Polymarket US (QCX)** Retail API (Ed25519, CFTC DCM) — collect post-Dec-2025 data on the US product, not the geoblocked international CLOB.
- A **Kalshi × Polymarket-US** cross-venue scan would be the only pair where BOTH legs are simultaneously bot-tradeable and US-legal. No such data was available for this study, so no claim is made.

---

## Sources

- [Polymarket/py-clob-client (GitHub)](https://github.com/Polymarket/py-clob-client)
- [Polymarket Authentication docs](https://docs.polymarket.com/api-reference/authentication) / [Create Order](https://docs.polymarket.com/trading/orders/create)
- [Polymarket/agents (official autonomous-trading framework)](https://github.com/Polymarket/agents/)
- [Polymarket re-enters US — QuantVPS](https://www.quantvps.com/blog/polymarket-back-prediction-market-us-four-year-hiatus)
- [Polymarket US guide (TradingVPS) — Retail API: 23 REST + 2 WS, Ed25519](https://tradingvps.io/polymarket-us-guide/)
- [Polymarket US official site (QCX DCM)](https://polymarketexchange.com/)
- [CFTC Amended Order of Designation (PRNewswire)](https://www.prnewswire.com/news-releases/polymarket-receives-cftc-approval-of-amended-order-of-designation-enabling-intermediated-us-market-access-302625833.html)
- [Polymarket shuts out US to comply with CFTC settlement (The Defiant)](https://thedefiant.io/news/defi/polymarket-settlement-cftc)
- [Is Polymarket Legal in the US 2026 (Gambling Insider)](https://www.gamblinginsider.com/in-depth/106291/is-polymarket-legal-in-the-us)
- [Kalshi API rate limits & tiers](https://docs.kalshi.com/getting_started/rate_limits)
- [Kalshi API developer guide (Zuplo)](https://zuplo.com/learning-center/kalshi-api)
- [PredictIt — no trading API / read-only (apidog top-10 APIs)](https://apidog.com/blog/top-10-prediction-market-apis-2026/)
- [CFTC No-Action Letter 25-20 (Jul 14 2025)](https://www.cftc.gov/csl/25-20/download)
- [PredictIt review — $3,500 cap, fees (tech-insider)](https://tech-insider.org/prediction-markets/platforms/predictit-review/)
- [Manifold API docs (play-money Mana)](https://docs.manifold.markets/api) / [Manifold FAQ](https://docs.manifold.markets/faq)
