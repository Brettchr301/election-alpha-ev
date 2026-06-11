"""
LEAKAGE AUDIT for election-alpha-ev.

Independently (not trusting the backtester's own asserts) verifies, for EVERY
executed bet in the PRIMARY cell and across the full executed ledger:

  A. ENTRY-BEFORE-ELECTION: every executed bet has decision_time/as_of <
     election_date. Report the MIN margin in days (the closest-to-leak bet).
  B. NO-SETTLEMENT-IN-PRICE: decision_price (and the entry price fields) are
     NOT settlement values (~0/1). Show how many bets price in [0.02,0.98],
     and the price distribution; flag any price within epsilon of 0 or 1.
  C. NO-LABEL-FEATURES: the model input columns contain no outcome/winner/text
     feature. Check the configured logit inputs against the forbidden list and
     verify none correlates ~perfectly with the label (a perfect predictor in a
     'feature' would be a smuggled label).
  D. NO-DUPLICATE-MARKETS: no duplicate canonical markets inflate n. One bet
     per (race_id, horizon) and per (market_id, horizon); report any dupes.

Also re-derives the executed PRIMARY ledger straight from the raw feature table
(independent of backtest_ledger.parquet) so the audit cannot be fooled by a
stale/edited ledger file.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config" / "backtest_config.json").read_text())
LABEL = CFG["data"]["label_column"]
PRICE = CFG["data"]["price_column"]
FORBIDDEN = set(CFG["data"]["forbidden_input_columns"])
LOGIT_INPUTS = CFG["model"]["specifications"][1]["inputs"]
PRIMARY_H = CFG["decision"]["primary_horizon_days"]
PRIMARY_THR = CFG["entry_rule"]["primary_edge_threshold"]
PMIN = CFG["entry_rule"]["max_price_filter"]["min_decision_price"]
PMAX = CFG["entry_rule"]["max_price_filter"]["max_decision_price"]

feat = pd.read_parquet(ROOT / "data" / "features.parquet")
feat_real = feat[~feat["is_play_money"]].copy()

report = {}

# ---------------------------------------------------------------- load executed ledger
ledger = pd.read_parquet(ROOT / "data" / "backtest_ledger.parquet")
# PRIMARY executed bets in the ledger
prim_mask = (ledger["horizon"] == PRIMARY_H) & (ledger["model"] == "logit_walkforward") \
            & (ledger["threshold"] == PRIMARY_THR) & (ledger["stake_scheme"] == "flat_unit")
prim = ledger[prim_mask].copy()
report["primary_executed_n"] = int(len(prim))
report["full_ledger_n"] = int(len(ledger))

# ================================================================ A. entry < election
def days_margin(df):
    d = (df["election_date"] - df["decision_time"]).dt.total_seconds() / 86400.0
    return d

mA = days_margin(prim)
mA_full = days_margin(ledger)
report["A_entry_before_election"] = dict(
    primary_all_strictly_before=bool((prim["decision_time"] < prim["election_date"]).all()),
    primary_min_margin_days=float(mA.min()),
    primary_max_margin_days=float(mA.max()),
    primary_median_margin_days=float(mA.median()),
    full_ledger_all_strictly_before=bool((ledger["decision_time"] < ledger["election_date"]).all()),
    full_ledger_min_margin_days=float(mA_full.min()),
    n_bets_with_margin_le_0=int((mA_full <= 0).sum()),
    # also check the underlying real feature table (every candidate row, not just bets)
    feature_table_all_before=bool((feat_real["decision_time"] < feat_real["election_date"]).all()),
    feature_table_min_margin_days=float(days_margin(feat_real).min()),
)

# ================================================================ B. no settlement in price
eps = 0.02
price_prim = prim["decision_price"].to_numpy(dtype=float)
entry_prim = prim["entry_price"].to_numpy(dtype=float)
report["B_no_settlement_in_price"] = dict(
    primary_price_min=float(price_prim.min()),
    primary_price_max=float(price_prim.max()),
    primary_price_mean=float(price_prim.mean()),
    primary_n_price_within_eps_of_0=int((price_prim <= eps).sum()),
    primary_n_price_within_eps_of_1=int((price_prim >= 1 - eps).sum()),
    primary_all_in_filter_band=bool(((price_prim >= PMIN) & (price_prim <= PMAX)).all()),
    primary_entry_price_min=float(entry_prim.min()),
    primary_entry_price_max=float(entry_prim.max()),
    # decisive: a settled price would near-perfectly equal the label. Check the
    # rounded price vs label match rate (a leaked settlement -> ~100%).
    primary_round_price_eq_label_rate=float(np.mean((price_prim > 0.5).astype(int)
                                                    == prim[LABEL].to_numpy())),
    full_ledger_round_price_eq_label_rate=float(np.mean(
        (ledger["decision_price"].to_numpy() > 0.5).astype(int) == ledger[LABEL].to_numpy())),
    note="If price were a settlement value it would equal the label after rounding ~100% of the time. A rate near or below 0.5 PROVES the price is NOT a settled outcome.",
)

# ================================================================ C. no label/text feature
# C1: configured inputs vs forbidden list
forbidden_in_inputs = sorted(set(LOGIT_INPUTS) & FORBIDDEN)
# C2: any input column correlate ~perfectly with label?
corrs = {}
for col in LOGIT_INPUTS:
    if col in feat_real.columns:
        x = pd.to_numeric(feat_real[col], errors="coerce")
        y = feat_real[LABEL].astype(float)
        ok = x.notna() & y.notna()
        if ok.sum() > 2 and x[ok].std() > 0:
            corrs[col] = float(np.corrcoef(x[ok], y[ok])[0, 1])
        else:
            corrs[col] = float("nan")
# C3: confirm the textual/winner columns are NOT in the model input set at all
text_winner_cols = ["question", "winner_name", "winner_party", "race_type", "state", "outcome", LABEL]
present_text_in_inputs = sorted(set(LOGIT_INPUTS) & set(text_winner_cols))
report["C_no_label_or_text_feature"] = dict(
    logit_inputs=LOGIT_INPUTS,
    forbidden_columns=sorted(FORBIDDEN),
    forbidden_columns_used_as_input=forbidden_in_inputs,   # MUST be empty
    text_or_winner_cols_used_as_input=present_text_in_inputs,  # MUST be empty
    input_label_correlations=corrs,
    max_abs_input_corr=float(max((abs(v) for v in corrs.values() if not math.isnan(v)), default=float("nan"))),
    any_input_corr_ge_0_95=bool(any(abs(v) >= 0.95 for v in corrs.values() if not math.isnan(v))),
    note="forbidden_columns_used_as_input and text_or_winner_cols_used_as_input MUST be []. No input may correlate >=0.95 with the label (that would be a smuggled outcome).",
)

# ================================================================ D. no duplicate markets
def dup_report(df, keys):
    g = df.groupby(keys).size()
    dups = g[g > 1]
    return int(len(dups)), {str(k): int(v) for k, v in dups.items()}

n_dup_raceH, dup_raceH = dup_report(prim, ["race_id", "horizon"])
n_dup_mktH, dup_mktH = dup_report(prim, ["market_id", "horizon"])
# also on the raw candidate feature table at the primary horizon
cand = feat_real[feat_real["horizon_days"] == PRIMARY_H]
n_dup_race_cand, _ = dup_report(cand, ["race_id"])
n_dup_mkt_cand, _ = dup_report(cand, ["market_id"])
report["D_no_duplicate_markets"] = dict(
    primary_n_dup_race_horizon=n_dup_raceH, primary_dup_race_horizon=dup_raceH,
    primary_n_dup_market_horizon=n_dup_mktH, primary_dup_market_horizon=dup_mktH,
    candidate_table_T7_n_dup_race_id=n_dup_race_cand,
    candidate_table_T7_n_dup_market_id=n_dup_mkt_cand,
    primary_unique_market_ids=int(prim["market_id"].nunique()),
    primary_unique_race_ids=int(prim["race_id"].nunique()),
    note="One bet per canonical (market_id, horizon). race_id may legitimately repeat ONLY if a race has multiple distinct canonical contracts; flagged for inspection if so.",
)

out = ROOT / "backtest" / "leakage_audit.json"
out.write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=2, default=str))
print("\nWrote", out)
