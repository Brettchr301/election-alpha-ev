# PRE-REGISTRATION — Election Prediction-Market EV Backtest

**Status: FROZEN 2026-06-05, BEFORE any PnL was computed.**
**Machine-readable twin:** `config/backtest_config.json` (the backtester reads that file; this doc is the prose specification of the same frozen decisions).

The single question: **would a prediction-market betting strategy on US elections produce
positive expected value with real money, after realistic fees?** Honest answers
"no edge after fees" and "insufficient evidence" are pre-accepted as valid outcomes.
Nothing in this pre-registration depends on realized outcomes.

All counts below are **provable from disk** (`data/features.parquet`, verified 2026-06-05),
not asserted from prose.

---

## 0. Provable n (the gate everything hangs on)

- **73** real-money resolved canonical markets, one bet each, each with a usable
  decision price at T-1 / T-7 / T-30 (all 73 have all 3 horizons; 0 null decision_price).
- Play money (Manifold) = **27**, tagged, **calibration only — never in real-money EV.**
- Real-money per cycle: **2018=16, 2019=4, 2020=10, 2022=32, 2024=11.**
- Real-money per (cycle, venue): 2018 PredictIt 16 · 2019 PredictIt 4 · 2020 PredictIt 10 ·
  2022 Polymarket 15 + PredictIt 17 · 2024 Polymarket 5 + PredictIt 6.
- Leak-free label balance (real): **49 YES / 24 NO** (`contract_label`).
- **No usable Kalshi history exists (n=0).** Kalshi fee params are frozen for completeness
  only; no Kalshi bets will be placed because there is no Kalshi data.

---

## 1. Decision time

- **Primary decision horizon: T-7** (7 days before election).
- Robustness horizons reported but NOT headline: **T-30, T-1.**
- T-7 chosen because it is late enough to have liquid, informative prices yet early enough
  to be a realistic actionable entry and to avoid the near-resolution price collapse that
  manufactures fake edge. The headline EV verdict is read off T-7.
- Every entry quote satisfies `as_of < election_date` and every `decision_time < election_date`
  (asserted in build; re-asserted by the backtester before any PnL).

## 2. Entry rule

At the decision horizon for each canonical market:

1. Compute `model_p_yes` from the walk-forward model (Section 4).
2. `edge = model_p_yes - decision_price` (decision_price = RAW fillable YES price).
3. `net_edge = |edge| - fee_roundtrip(platform) - slippage(platform)` (Section 5).
4. **Bet only if `net_edge >= threshold`.** Side = sign(edge):
   `edge > 0` → buy YES at `decision_price`; `edge < 0` → buy NO at `1 - decision_price`.
5. One bet per canonical market per horizon. Skip if `decision_price < 0.02` or `> 0.98`.

**Bet side and stake are chosen ONLY from price/time/cross-venue features and the
walk-forward model probability — never from `contract_label`.** This is the firewall
against the documented selection artifact (Section 6).

## 3. Edge thresholds to test

`{0.00, 0.02, 0.05, 0.08, 0.10}` in absolute probability units, applied to `net_edge`
(i.e. AFTER fees+slippage are subtracted). **Primary threshold = 0.05.** The other four are
reported as a sensitivity curve; the headline verdict uses 0.05.

## 4. Models (and the null)

Edge is always `model_p_yes - decision_price`.

- **`market_null` (H0):** `model_p_yes = decision_price` → edge is identically 0 → no trade
  ever clears any threshold. This is the efficient-market null. A candidate model must beat
  this to claim any edge. If only the null is supportable, the verdict is **"no edge."**
- **`logit_walkforward` (PRIMARY):** L2 logistic regression on price/time/cross-venue inputs
  (`decision_price, drift_7d, drift_30d, vol_30d, n_quotes_30d, hours_since_quote,
  edge_vs_consensus, dispersion, n_venues, days_to_resolution`), target `contract_label`,
  standardized inputs, `C ∈ {0.1, 1.0}`. `decision_price` is an input so the model can only
  ADD information beyond the market price; degenerating to identity reduces it to the null.
- **`consensus_tilt` (robustness):** rule tilting price toward multi-venue consensus when a
  single venue diverges. Pure cross-venue signal.

Forbidden inputs (hard-enforced): `contract_label, outcome, p_win, winner_party,
winner_name, question, race_type, state`.

## 5. Per-platform FIXED fee / slippage (frozen, conservative)

No historical spread/volume exists, so costs are **fixed constants, not data-derived.**
`fee_roundtrip` is a fraction of stake subtracted from gross edge per bet.

| Platform | Explicit fee | Effective drag modeled | Slippage | `fee_roundtrip` |
|---|---|---|---|---|
| **Polymarket** | ~0% | ~2% taker+gas | 1% | **0.03** |
| **PredictIt** | 5% profit + 10% withdrawal | ~5% haircut on winning gross | 1% | **0.06** |
| **Kalshi** | ~1% taker | 1% | 1% | **0.02** (no data → unused) |
| **Manifold** | — | play money | — | **excluded from real EV** |

PredictIt's 5%-of-profit + 10%-of-withdrawal structure is simplified to a flat **0.06**
round-trip drag on gross edge per bet — conservative for the backtest. Manifold is excluded
from all real-money EV.

## 6. Selection-artifact neutralization (mandatory)

The canonical-contract picker selects the highest-coverage contract per market; for flagship
races (esp. 2024 Polymarket presidential) that tends to be the eventual **winner's** contract,
so `contract_label` skews YES and a naive "buy YES at raw price" shows **+0.18 mean gross PnL
(2024 alone +0.62)**. **This is a selection artifact, not an edge.** It will be reported only
as a documented anti-pattern / null. The real strategy never uses `contract_label` to choose a
side, so it cannot inherit this artifact.

## 7. Stake sizing

- **`flat_unit` (PRIMARY):** 1 unit per qualifying bet.
- **`fractional_kelly_capped`:** quarter-Kelly (`fraction = 0.25`) from `model_p_yes` vs the
  fillable price, **hard-capped at 5% of bankroll per bet.** Capped because Kelly over-bets on
  tiny, noisy n. Reported alongside flat; **flat is the headline.**

## 8. Walk-forward scheme

**Leave-one-cycle-out, expanding chronological window.** For test cycle C, the model is fit
only on cycles strictly earlier than C. The earliest cycle (**2018**) has no training data, so
its bets use **`market_null` only** (no fitted edge). No future cycle informs any bet; no
within-cycle peeking. Cycle order: 2018 → 2019 → 2020 → 2022 → 2024.

## 9. Significance plan & power

- **Primary metric:** mean **net PnL per bet** (units), reported **PER CYCLE — never pooled
  into one p-value.** Per (cycle, venue) where n permits.
- **CI method:** **cycle-block bootstrap** — resample whole cycles with replacement (block =
  cycle) to preserve within-cycle outcome clustering; **10,000** resamples; **95% percentile
  CI** on mean net PnL/bet. `seed = 20260605`.
- **Decision rule:** declare **positive EV** only if the cycle-block-bootstrap 95% CI lower
  bound > 0 at **T-7, threshold 0.05, `logit_walkforward`, `flat_unit`.** Otherwise report
  **"no edge after fees"** or **"insufficient evidence."**
- **Power (pre-stated, for the achieved n):** 73 cycle-clustered bets across only 5 cycles,
  with Polymarket in just 2 of them. Effective independent units are closer to the **5 cycle
  blocks** than to 73 bets. This design detects only a **LARGE net edge (~8–12% per bet)**;
  wide CIs and an "insufficient evidence" verdict are the expected, acceptable outcomes — this
  is a constraint stated in advance, not a post-hoc excuse.

---

## Frozen-decision checklist

- [x] Decision time fixed (T-7 primary; T-30/T-1 robustness)
- [x] Entry rule fixed (net_edge ≥ threshold, side = sign(edge))
- [x] Edge thresholds fixed ({0,0.02,0.05,0.08,0.10}; 0.05 primary)
- [x] Per-platform fixed fees/slippage fixed (PM 0.03 / PI 0.06 / Kalshi 0.02 / Manifold excl.)
- [x] Stake sizing fixed (flat_unit primary; 0.25-Kelly capped 5%)
- [x] Walk-forward fixed (leave-one-cycle-out, expanding, 2018=null-only)
- [x] Significance fixed (per-cycle, cycle-block bootstrap 95% CI, seed 20260605)
- [x] Power stated honestly for n=73 / 5 cycles
- [x] Selection artifact neutralization specified
- [x] Backtester required to READ `config/backtest_config.json`; nothing depends on outcomes
