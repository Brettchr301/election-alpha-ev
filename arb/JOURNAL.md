# Cross-Venue Arbitrage Detector + Backtest — JOURNAL

Run date: 2026-06-05
Engine: `arb/arb_engine.py`  Panel: `data/xvenue_panel.parquet` (403 rows, builder `arb/panel.py`)
Output: `arb/arb_results.json`, `arb/true_arb_ledger.parquet`, `arb/convergence_ledger.parquet`

## Substrate (from panel)
- 17 races have >=2 real-money venues; the ONLY computable real-money pair is
  **Polymarket <-> PredictIt** (391 obs at <=24h, 12 obs at <=1h).
- Kalshi absent from all raw files -> Polymarket-Kalshi and Kalshi-PredictIt = 0 (no data, not fabricated).
- Manifold excluded (play money). All legs direction-verified (winp = P(same winner side)), all pre-resolution.

## [DECISION] Fee model (conservative, round-trip, per venue)
- Polymarket: 2% taker on notional (gas+spread proxy), no withdrawal fee.
- PredictIt: 5% on profit + 10% on withdrawal — the venue-killer. Needs ~16+ pts of edge to break even on a winner-side leg.
- Kalshi: 1% taker (never used; no data).
- A TRUE two-leg lock requires net profit > 0 in BOTH resolution branches.

## [RESULT] (1) TRUE MARKET-NEUTRAL ARB
- Relaxed 24h window: **6** apparent locks survive fees (all 2022 SENATE NC), total net locked
  profit 0.133/unit, capital-weighted return ~2.6%, capital-weighted annualized ~17% (cap-applied).
- **STRICT <=1h simultaneity window: 0** true arbs. Sensitivity: 0 at <=6h, first one appears only at <=12h.

## [SURPRISE / PAIN] The 6 "arbs" are stale-quote artifacts
- All 6 come from a SINGLE race (2022 Senate NC) where the PredictIt leg had only 6 distinct
  timestamps pinned at 0.72-0.77 while Polymarket moved 0.54->0.85.
- merge_asof paired a moving Polymarket quote against a PredictIt quote **8-22 hours away**
  (dt_minutes 491-1310). That is exactly HARD GATE 2's fresh-vs-stale trap, not a simultaneous lock.
- Under any honest simultaneity standard (<=1h) the locks vanish. Max <=1h |spread| is 7.2pt — far
  below the ~16pt PredictIt fees demand.

## [RESULT] (2) CONVERGENCE / RELATIVE VALUE (weaker, outcome-dependent)
- EV/bet (cluster CI, 17 races): <=24h = +0.299 [0.212, 0.385], win rate 99.2%;
  <=1h = +0.187 [0.086, 0.288], win rate 91.7%.
- [DECISION] These are flagged as a **hindsight UPPER BOUND, not tradable**: the panel's winp is
  oriented so the reference side IS the realized winner, so "bet the cheaper winner-side venue" is
  betting on the already-known winner. A real convergence test must choose the off-consensus side
  pre-resolution and average over winners AND losers — consistent with v2's null "beat-the-line" finding.
- Annualization floored at 7d / capped 100x to kill sub-week resolution-day overflow.

## VERDICT
**No real, executable, fee-surviving cross-venue arbitrage exists in this data.** Zero true
market-neutral locks survive a <=1h simultaneity gate. The only pair with data (Poly<->PredictIt)
is fee-poisoned by PredictIt; the apparent 24h locks are stale-quote pairing artifacts on one race.
The convergence EV is positive only under hindsight winner-orientation and is not a tradable signal.
Liquidity/depth is absent, so even the artifacts could not be claimed executable.
