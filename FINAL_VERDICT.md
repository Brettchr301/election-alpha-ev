# FINAL VERDICT — Holdout Confirmation of Discovery Survivors

Paper-only validation. No real money. Date: 2026-06-06.

## What was run

The broad screen (`dartboard/SCREEN_LEADERBOARD.json`) produced **133 discovery
survivors** — darts that, on the DISCOVERY partition of
`dartboard/split_full.parquet`, passed the full hardened gate:
BH-significant (FDR=0.10, global across 746 scored darts) AND not placebo-leak
AND n_clusters≥20 AND CI excludes zero AND net_ev>0.

Class breakdown of the 133 survivors: cross-domain 116, favorite-longshot 11,
carry 4, portfolio 2.

Every survivor was re-run on the **never-touched HOLDOUT partition** using the
IDENTICAL engines, scorer (`dartboard/score.py`: per-venue fees + slippage 0.005
+ lag re-price), cluster-robust stats (`dartboard/stats.py`), and within-cluster
outcome-relabel placebo. Driver: `holdout_confirm.py`. Results:
`holdout_confirm_results.json`.

Reproduction was verified faithful first: re-running top discovery survivors
through the holdout driver on the DISCOVERY split reproduces the leaderboard
numbers exactly (e.g. econ→politics beta_binom: +0.0922 CI[0.0655,0.1182] n=375;
liqtier vol tier0/3: +0.1086 CI[0.0587,0.1578] n=96).

## Holdout result — the literal gate

**114 of 133 survivors passed the literal holdout gate** (holdout net EV > 0,
cluster-robust 95% CI excludes 0, not placebo-leak):

| class | confirmed / tested (literal holdout gate) |
|---|---|
| cross-domain | 99 / 116 |
| favorite-longshot | 11 / 11 |
| carry | 4 / 4 |
| portfolio | 0 / 2 |
| **total** | **114 / 133** |

The placebos collapse cleanly on holdout (mean cross-domain placebo null −0.045
vs mean holdout EV +0.041; nulls frequently go negative), so these are NOT
outcome-readers in the relabel sense. The two portfolio `calibgap` darts flipped
to **negative** EV on holdout and were correctly flagged placebo-leak → did not
confirm. That portion of the gate behaved exactly as designed.

On its face this looks like a strong positive result. **It is not, and the
reason is transactability, not statistics.**

## The decisive audit — the "edge" is untradeable

Every confirming dart enters at a price (`last_price` for the allcat/FLB corpus,
`mid` for carry) drawn from the **terminal settled snapshot** of Kalshi markets.
A direct liquidity audit of the politics target universe shows that snapshot is
almost never a price you could have transacted at:

- **Only 2.7%** of politics markets have a real two-sided book (yes_bid>0 AND
  yes_ask<1) at the terminal snapshot. The other ~97% show bid 0 / ask 1 — an
  empty book. Median bid-ask spread across the universe = **1.00** (the whole
  [0,1] range).
- `corr(last_price, yes_label) = 0.903`. For entries < 0.10, the market wins
  ~0.2% of the time; for entries > 0.90 it wins ~98.8%. The "edge" is the
  textbook favorite-longshot bias — real as a statistical fact, but the modeled
  entry price is the **last settlement-convergent print**, not a live quote.
- For liquid low-band longshots, mean `yes_bid` = 0.027 vs mean `last_price` =
  0.062. To bet NO you receive the bid (~0.027), not `last_price` (~0.062). The
  scorer enters at `last_price + slippage`, **overstating the achievable price by
  ~3.5¢ — larger than the entire single-digit-cent edge.**
- `mean |last_price − mid| = 0.255`; corr(last_price, mid) = 0.54. The "mid" used
  by the carry darts is the degenerate midpoint of an empty book, not a quote.

**Re-running the 109 allcat-politics cross-domain survivors on holdout with a
liquidity gate (real two-sided book only): 1/109 nominally positive, and that one
has n_clusters=16 < 20 (fails power).** Every other survivor either drops below 20
clusters in the liquid sub-sample or flips to placebo-leak (the few with EV are
ncl=1–3 settlement reads, EV +0.5 to +0.7 — obvious artifacts). The same gate
guts the FLB band darts (FLB238: 430 markets → 19 liquid) and leaves the carry
darts with too few liquid clusters to clear the power bar (28/64 liquid).

## Honest bottom line

**MIXED, and the honest reading is NO TRADEABLE EDGE.**

- As a pure statistical exercise, 114/133 discovery survivors did reproduce
  positive, CI-excludes-zero, placebo-clean EV out-of-sample on the holdout. The
  favorite-longshot / calibration-transfer signal is a genuine, stable property
  of the resolved-market data and survives BH + holdout + the relabel placebo.
- But the EV is an **artifact of entering at terminal settled prices in markets
  that had no liquid two-sided book to trade against**. Only 2.7% of the politics
  target universe is genuinely transactable; once you require a real book, the
  modeled slippage (entering at `last_price`+0.005 rather than the actual bid)
  exceeds the edge, the survivable cluster count collapses below the n≥20 power
  floor, and effectively zero darts confirm. This is the same failure mode flagged
  in the prior NO-GO post-mortem (apparent edge from an untradeable price column),
  surfacing here as a liquidity/entry-price artifact rather than a label leak.

**Verdict: do not deploy any of these strategies with real money.** The screen +
holdout machinery is working correctly (the placebo veto and the portfolio
calibgap flip prove the gate has teeth); the binding constraint is now **market
microstructure / liquidity**, not sample size or leakage. The favorite-longshot
bias is real but is not harvestable at the prices the corpus records.

**To convert this into a genuine edge you would need:** intraday order-book /
quote data (live bid/ask with depth) on the politics markets at the moment of
entry, so EV can be scored against the price you could actually get filled at —
not the terminal `last_price`. Until then, treat this as a powered, honest
near-null: the only "edge" found is one you cannot trade.

### Power note (for the classes that confirmed nothing tradeable)
Per `DATA_SUFFICIENCY.md`, the well-powered classes (favorite_longshot /
longshot_fade / stat_arb) have MDE ≈ 0.39%, carry ≈ 1.5%, event_driven ≈ 1.9%.
So the liquid-market null is meaningful, not underpowered: had a ~0.4%
*tradeable* favorite-longshot edge existed in the liquid sub-universe, we had the
resolution to see it. We did not — the apparent edge lives entirely in the
untradeable 97% of the snapshot.

## Artifacts
- `holdout_confirm.py` — holdout-confirmation driver (re-uses frozen scorer/stats/placebo).
- `holdout_confirm_results.json` — per-survivor discovery vs holdout EV/CI/placebo.
- `dartboard/SCREEN_LEADERBOARD.json` — discovery screen + 133 survivors.
- Liquidity audit reproduced inline against `data/kalshi_allcat_resolved.parquet`.
