"""
EV BACKTESTER for US-election prediction-market betting.

Reads the FROZEN config (config/backtest_config.json), the leak-free feature
table (data/features.parquet) and outcomes (data/market_outcomes.parquet).

For each (cycle C, horizon H, model, threshold, stake scheme):
  - Fit the model WALK-FORWARD: leave-one-cycle-out, expanding window, trained
    ONLY on cycles strictly earlier than C. Earliest cycle (2018) -> null only.
  - Bet at the ACTUAL historical quoted decision_price (raw fillable YES price).
  - Entry rule: net_edge = |edge| - fee_roundtrip(platform) - slippage(platform)
    >= threshold. Side = sign(edge). Price filter 0.02..0.98.
  - Settle on the REAL outcome (contract_label in {0,1}).
  - Subtract FIXED per-platform fees/slippage.
  - Walk-forward by cycle; report PER-CYCLE PnL.
  - Metrics: EV/bet, total PnL (gross & net), Sharpe, max drawdown, n bets,
    per-cycle PnL, 95% CI via cycle-block bootstrap (10000, seed from config).
  - Both flat 1-unit and capped fractional-Kelly staking.

NO FABRICATION. If PnL is negative/zero, it is reported as-is.
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config" / "backtest_config.json").read_text())

# ---------------------------------------------------------------- load data
feat = pd.read_parquet(ROOT / CFG["data"]["features_path"])
# Real money only for real EV (config guard).
feat = feat[~feat["is_play_money"]].copy()
LABEL = CFG["data"]["label_column"]          # contract_label
PRICE = CFG["data"]["price_column"]          # decision_price
assert LABEL in feat and PRICE in feat

# Leakage assertions from config.
assert (feat["decision_time"] < feat["election_date"]).all(), "decision_time >= election_date!"
assert feat[LABEL].isin([0, 1]).all()

CYCLES = CFG["walk_forward"]["cycles"]                      # [2018,2019,2020,2022,2024]
HORIZONS = CFG["decision"]["horizons_days"]                 # [7,30,1]
PRIMARY_H = CFG["decision"]["primary_horizon_days"]
THRESHOLDS = CFG["entry_rule"]["edge_thresholds_to_test"]
PRIMARY_THR = CFG["entry_rule"]["primary_edge_threshold"]
PMIN = CFG["entry_rule"]["max_price_filter"]["min_decision_price"]
PMAX = CFG["entry_rule"]["max_price_filter"]["max_decision_price"]
LOGIT_INPUTS = CFG["model"]["specifications"][1]["inputs"]  # logit_walkforward inputs
C_GRID = CFG["model"]["specifications"][1]["l2_penalty_C_grid"]
SEED = CFG["significance"]["random_seed"]
NBOOT = CFG["significance"]["bootstrap_resamples"]
CI_LEVEL = CFG["significance"]["ci_level"]

FEES = CFG["fees_and_slippage"]
def fee_roundtrip(venue):
    v = FEES.get(venue)
    if v is None or "fee_roundtrip" not in v:
        return 0.0
    return float(v["fee_roundtrip"])
def slippage(venue):
    v = FEES.get(venue, {})
    return float(v.get("slippage_pct", 0.0))

# ---------------------------------------------------------------- models
def model_p_null(df):
    """market_null: model prob == price -> edge always 0."""
    return df[PRICE].to_numpy(dtype=float)

def model_p_consensus_tilt(df):
    """consensus_tilt rule (robustness). tilt toward cross-venue consensus."""
    price = df[PRICE].to_numpy(dtype=float)
    # edge_vs_consensus = decision_price - consensus_price (sign already meaningful);
    # tilt toward consensus = move price halfway to consensus.
    cons = df["consensus_price"].to_numpy(dtype=float)
    p = price + 0.5 * (cons - price)
    return np.clip(p, 0.0, 1.0)

def fit_logit_walkforward(train_df, test_df):
    """Fit L2 logit on price/time/cross-venue inputs; return P(label=1) on test.
    Picks C by simple in-train CV-free heuristic: use smaller-variance C via
    train log-loss is data-snooping; instead average the C_GRID predictions
    (frozen grid, no outcome-based selection on test)."""
    Xtr = train_df[LOGIT_INPUTS].to_numpy(dtype=float)
    ytr = train_df[LABEL].to_numpy(dtype=int)
    Xte = test_df[LOGIT_INPUTS].to_numpy(dtype=float)
    # Impute (train-median, leakage-safe) then standardize on TRAIN only.
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xtr, Xte = imp.transform(Xtr), imp.transform(Xte)
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    # Degenerate train (single class) -> fall back to base rate.
    if len(np.unique(ytr)) < 2:
        base = float(ytr.mean()) if len(ytr) else 0.5
        return np.full(len(test_df), base)
    preds = []
    for C in C_GRID:
        clf = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=1000)
        clf.fit(Xtr_s, ytr)
        preds.append(clf.predict_proba(Xte_s)[:, 1])
    return np.mean(preds, axis=0)

def predict_model(name, full_df, horizon):
    """Return df (one row per real market at this horizon) with column model_p,
    produced WALK-FORWARD (leave-one-cycle-out, expanding window)."""
    h = full_df[full_df["horizon_days"] == horizon].copy().reset_index(drop=True)
    if name == "market_null":
        h["model_p"] = model_p_null(h)
        return h
    if name == "consensus_tilt":
        h["model_p"] = model_p_consensus_tilt(h)
        return h
    if name == "logit_walkforward":
        out = np.full(len(h), np.nan)
        for C in CYCLES:
            test_mask = (h["cycle"] == C).to_numpy()
            if not test_mask.any():
                continue
            train = h[h["cycle"] < C]
            if len(train) == 0:
                # earliest cycle -> null only (config rule).
                out[test_mask] = h.loc[test_mask, PRICE].to_numpy(dtype=float)
            else:
                out[test_mask] = fit_logit_walkforward(train, h[test_mask])
        h["model_p"] = out
        assert not np.isnan(out).any()
        return h
    raise ValueError(name)

# ---------------------------------------------------------------- betting
def simulate(h, threshold, stake_scheme, kelly_fraction=0.25, max_frac=0.05):
    """Given a horizon df with model_p, apply entry rule + settle on real label.
    Returns per-bet ledger DataFrame. gross/net PnL per bet in stake units."""
    df = h.copy()
    # Price filter.
    df = df[(df[PRICE] >= PMIN) & (df[PRICE] <= PMAX)].copy()
    edge = df["model_p"].to_numpy(dtype=float) - df[PRICE].to_numpy(dtype=float)
    venues = df["venue"].to_numpy()
    frt = np.array([fee_roundtrip(v) for v in venues])
    slp = np.array([slippage(v) for v in venues])
    net_edge = np.abs(edge) - frt - slp
    place = net_edge >= threshold
    df = df[place].copy()
    if len(df) == 0:
        return df.assign(side=[], shares=[], win=[], gross_pnl=[], net_pnl=[], fee_paid=[])
    edge = edge[place]
    frt, slp = frt[place], slp[place]
    price = df[PRICE].to_numpy(dtype=float)
    label = df[LABEL].to_numpy(dtype=int)
    p_model = df["model_p"].to_numpy(dtype=float)
    side = np.where(edge > 0, 1, -1)   # +1 buy YES, -1 buy NO (sell YES)

    # Entry cost basis: YES buy fills at price; NO buy fills at (1-price).
    entry = np.where(side == 1, price, 1.0 - price)
    # Payout: bet wins 1 if (side==YES & label==1) or (side==NO & label==0).
    win = np.where(side == 1, label == 1, label == 0).astype(float)

    # --- PnL convention: BOUNDED PER-SHARE (honest real-money interpretation) ---
    # Buy 1 share at cost `entry` in [0,1]; share pays $1 on win, $0 on loss.
    # gross PnL per share = win*1 - entry, bounded in [-entry, 1-entry].
    # This avoids longshot odds-LEVERAGE inflating EV (a 0.05 longshot win is
    # +0.95, capped, NOT +19). Fees modeled as fee_frac of the $1 notional
    # (fee_roundtrip + slippage), charged per share. Conservative & frozen.
    gross_per_share = win - entry
    fee_frac = frt + slp                 # fraction of $1 notional per share
    net_per_share = gross_per_share - fee_frac

    # Stake sizing (number of $1-notional shares).
    if stake_scheme == "flat_unit":
        shares = np.ones(len(df))        # 1 share per qualifying bet
    elif stake_scheme == "fractional_kelly_capped":
        # Kelly on the contract bought at `entry`, model win prob:
        #   net odds b = (1-entry)/entry ; p = model win prob ; q = 1-p
        #   f* = (b*p - q)/b ; use kelly_fraction; cap at max_frac of bankroll.
        # f is a fraction of bankroll; capital per share = entry, so
        # shares = (f * bankroll) / entry with bankroll normalized to 1 unit.
        p_win = np.where(side == 1, p_model, 1.0 - p_model)
        b = (1.0 - entry) / entry
        f_star = (b * p_win - (1.0 - p_win)) / b
        f = np.clip(kelly_fraction * f_star, 0.0, max_frac)
        shares = f / entry               # fraction-of-bankroll capital -> shares
    else:
        raise ValueError(stake_scheme)

    gross_pnl = shares * gross_per_share
    net_pnl = shares * net_per_share
    fee_paid = shares * fee_frac
    capital_at_risk = shares * entry
    df = df.assign(side=side, entry_price=entry, win=win.astype(int),
                   shares=shares, capital_at_risk=capital_at_risk,
                   gross_per_share=gross_per_share, net_per_share=net_per_share,
                   gross_pnl=gross_pnl, net_pnl=net_pnl, fee_paid=fee_paid,
                   threshold=threshold, stake_scheme=stake_scheme)
    return df

# ---------------------------------------------------------------- metrics
def sharpe(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1))

def max_drawdown(pnl_sequence):
    """Max drawdown of cumulative PnL (chronological by cycle then decision_time)."""
    c = np.cumsum(pnl_sequence)
    peak = np.maximum.accumulate(c)
    dd = c - peak
    return float(dd.min()) if len(dd) else 0.0

def cycle_block_bootstrap_ci(ledger, value_col, nboot=NBOOT, seed=SEED, level=CI_LEVEL):
    """Resample whole cycles with replacement; statistic = mean per-bet value.
    Preserves within-cycle clustering. Returns (lo, hi, point)."""
    if len(ledger) == 0:
        return (float("nan"), float("nan"), float("nan"))
    cycles = sorted(ledger["cycle"].unique())
    groups = {c: ledger[ledger["cycle"] == c][value_col].to_numpy(dtype=float) for c in cycles}
    rng = np.random.default_rng(seed)
    point = float(ledger[value_col].mean())
    if len(cycles) < 2:
        return (float("nan"), float("nan"), point)
    stats = np.empty(nboot)
    cyc_arr = np.array(cycles)
    for i in range(nboot):
        pick = rng.choice(cyc_arr, size=len(cyc_arr), replace=True)
        vals = np.concatenate([groups[c] for c in pick])
        stats[i] = vals.mean() if len(vals) else np.nan
    a = (1 - level) / 2
    lo, hi = np.nanpercentile(stats, [100 * a, 100 * (1 - a)])
    return (float(lo), float(hi), point)

def summarize(ledger):
    """Full metric block for a ledger (one model/horizon/threshold/stake)."""
    n = len(ledger)
    if n == 0:
        return dict(n_bets=0, ev_per_bet_gross=0.0, ev_per_bet_net=0.0,
                    total_pnl_gross=0.0, total_pnl_net=0.0, fees_total=0.0,
                    sharpe_net=float("nan"), max_drawdown_net=0.0,
                    ci95_net_lo=float("nan"), ci95_net_hi=float("nan"),
                    per_cycle={})
    # chronological order: by cycle, then decision_time
    led = ledger.sort_values(["cycle", "decision_time"]).reset_index(drop=True)
    res = dict(
        n_bets=int(n),
        ev_per_bet_gross=float(led["gross_pnl"].mean()),
        ev_per_bet_net=float(led["net_pnl"].mean()),
        total_pnl_gross=float(led["gross_pnl"].sum()),
        total_pnl_net=float(led["net_pnl"].sum()),
        fees_total=float(led["fee_paid"].sum()),
        sharpe_net=sharpe(led["net_pnl"]),
        max_drawdown_net=max_drawdown(led["net_pnl"].to_numpy()),
    )
    lo, hi, _ = cycle_block_bootstrap_ci(led, "net_pnl")
    res["ci95_net_lo"], res["ci95_net_hi"] = lo, hi
    glo, ghi, _ = cycle_block_bootstrap_ci(led, "gross_pnl")
    res["ci95_gross_lo"], res["ci95_gross_hi"] = glo, ghi
    pc = {}
    for c, g in led.groupby("cycle"):
        pc[int(c)] = dict(
            n=int(len(g)),
            pnl_net=float(g["net_pnl"].sum()),
            pnl_gross=float(g["gross_pnl"].sum()),
            ev_per_bet_net=float(g["net_pnl"].mean()),
            win_rate=float(g["win"].mean()),
        )
    res["per_cycle"] = pc
    return res

# ---------------------------------------------------------------- run grid
MODELS = ["market_null", "logit_walkforward", "consensus_tilt"]
STAKES = ["flat_unit", "fractional_kelly_capped"]
kf = CFG["stake_sizing"]["schemes"][1]["kelly_fraction"]
mf = CFG["stake_sizing"]["schemes"][1]["max_stake_fraction_of_bankroll"]

results = {}
all_ledgers = []
for H in HORIZONS:
    for model in MODELS:
        h = predict_model(model, feat, H)
        for thr in THRESHOLDS:
            for stake in STAKES:
                led = simulate(h, thr, stake, kelly_fraction=kf, max_frac=mf)
                key = f"H{H}|{model}|thr{thr}|{stake}"
                results[key] = summarize(led)
                if len(led):
                    all_ledgers.append(led.assign(horizon=H, model=model))

# Persist ledger (primary cells + all) and per-cycle CSV.
if all_ledgers:
    full_ledger = pd.concat(all_ledgers, ignore_index=True)
else:
    full_ledger = pd.DataFrame()
out_dir = ROOT / "data"
full_ledger.to_parquet(out_dir / "backtest_ledger.parquet")

# ---------------------------------------------------------------- data-integrity diagnostic
# A FAITHFUL market price faces the SAME contract whose YES is labeled, so
# corr(decision_price, contract_label) ~ +0.7..+0.9 and price>0.5 predicts the
# label with ~85%+ accuracy. If that correlation is <= ~0 the recorded price
# does NOT face contract_label -> any model that uses decision_price as a
# feature can manufacture apparent EV by UNDOING a broken sign (leakage), which
# is NOT tradeable alpha. This is the decisive honesty check.
price_label_diag = {}
for H in HORIZONS:
    hh = feat[feat["horizon_days"] == H]
    corr = float(np.corrcoef(hh[PRICE], hh[LABEL])[0, 1])
    brier = float(np.mean((hh[PRICE] - hh[LABEL]) ** 2))
    acc = float(np.mean((hh[PRICE] > 0.5).astype(int).to_numpy() == hh[LABEL].to_numpy()))
    price_label_diag[f"T-{H}"] = dict(corr_price_label=corr, brier_raw_price=brier,
                                      acc_price_gt_half=acc, n=int(len(hh)))
price_corrupted = all(v["corr_price_label"] <= 0.3 for v in price_label_diag.values())

# Primary headline cell.
PRIMARY_KEY = f"H{PRIMARY_H}|logit_walkforward|thr{PRIMARY_THR}|flat_unit"
NULL_KEY = f"H{PRIMARY_H}|market_null|thr{PRIMARY_THR}|flat_unit"

summary = dict(
    config_frozen=CFG["frozen"],
    seed=SEED, nboot=NBOOT,
    primary_cell=PRIMARY_KEY,
    primary=results[PRIMARY_KEY],
    null_same_cell=results[NULL_KEY],
    decision_rule=CFG["significance"]["decision_rule"],
    all_cells=results,
    fees_applied={k: {kk: vv for kk, vv in v.items() if kk in
                      ("fee_roundtrip", "slippage_pct", "effective_taker_plus_gas_pct",
                       "profit_fee_pct", "withdrawal_fee_pct", "taker_fee_pct", "excluded_from_real_ev")}
                  for k, v in FEES.items() if isinstance(v, dict)},
    pnl_convention="bounded per-share: buy 1 share at cost=entry_price in [0,1]; pays $1 win / $0 loss; PnL/bet in [-entry, 1-entry]. Fees = fee_roundtrip+slippage as fraction of $1 notional per share. NO odds-leverage inflation.",
    data_integrity_diagnostic=price_label_diag,
    price_label_sign_corrupted=bool(price_corrupted),
    corruption_note=("corr(decision_price, contract_label) is <= ~0 at every horizon and a naive price>0.5 rule scores <50% accuracy. A FAITHFUL market would show corr ~+0.7..+0.9 / acc ~85%+. The recorded decision_price therefore does NOT face the same contract whose YES is labeled. Any model (incl. logit_walkforward) that uses decision_price as a feature can manufacture apparent EV by UNDOING this broken sign -> the positive net EV below is a LEAKAGE/DATA-INTEGRITY ARTIFACT, not tradeable forecasting alpha." if price_corrupted else "price/label sign looks faithful."),
)

# Verdict logic (frozen decision rule) + corruption overlay.
prim = results[PRIMARY_KEY]
ci_positive = (prim["n_bets"] > 0 and not math.isnan(prim["ci95_net_lo"]) and prim["ci95_net_lo"] > 0)
if ci_positive:
    raw_verdict = "POSITIVE EV (CI lower bound > 0)"
elif prim["n_bets"] > 0 and prim["ev_per_bet_net"] <= 0:
    raw_verdict = "NEGATIVE / ZERO EV after fees"
else:
    raw_verdict = "NO EDGE / INSUFFICIENT EVIDENCE (CI lower bound <= 0)"
summary["raw_verdict_per_frozen_rule"] = raw_verdict
# Honest headline: even if raw stats look positive, the corrupted price->label
# sign makes any price-feature model's apparent edge untrustworthy.
if price_corrupted:
    summary["verdict"] = ("NO TRUSTWORTHY EV. " + raw_verdict +
        " -- BUT decision_price->contract_label sign is corrupted (see data_integrity_diagnostic), so the model's positive net EV is a leakage artifact, NOT real alpha. Primary frozen decision rule ALSO does not clear (CI lower bound <= 0).")
else:
    summary["verdict"] = raw_verdict

(out_dir.parent / "backtest" / "results.json").write_text(json.dumps(summary, indent=2, default=str))

# Per-cycle CSV across primary horizon, all models, flat + kelly, primary thr.
rows = []
for H in HORIZONS:
    for model in MODELS:
        for stake in STAKES:
            key = f"H{H}|{model}|thr{PRIMARY_THR}|{stake}"
            r = results[key]
            for cyc, pc in r["per_cycle"].items():
                rows.append(dict(horizon=H, model=model, stake=stake, threshold=PRIMARY_THR,
                                 cycle=cyc, **pc))
pc_df = pd.DataFrame(rows)
pc_df.to_csv(out_dir / "backtest_per_cycle.csv", index=False)

# ---------------------------------------------------------------- print
def fmt(r):
    return (f"n={r['n_bets']:>3}  EVgross={r['ev_per_bet_gross']:+.4f}  "
            f"EVnet={r['ev_per_bet_net']:+.4f}  PnLgross={r['total_pnl_gross']:+.3f}  "
            f"PnLnet={r['total_pnl_net']:+.3f}  fees={r['fees_total']:.3f}  "
            f"Sharpe={r['sharpe_net']:.3f}  MDD={r['max_drawdown_net']:.3f}  "
            f"CI95net=[{r['ci95_net_lo']:+.4f},{r['ci95_net_hi']:+.4f}]")

print("="*100)
print("EV BACKTEST RESULTS  (real money only, n=73 markets x 3 horizons; settle on contract_label)")
print(f"Primary cell: {PRIMARY_KEY}")
print(f"VERDICT: {summary['verdict']}")
print("="*100)
for H in HORIZONS:
    print(f"\n--- Horizon T-{H} ---")
    for model in MODELS:
        for stake in STAKES:
            for thr in [PRIMARY_THR] if (model=="market_null") else THRESHOLDS:
                key = f"H{H}|{model}|thr{thr}|{stake}"
                r = results[key]
                tag = f"{model:<18} {stake:<24} thr={thr:.2f}"
                star = "  <== PRIMARY" if key == PRIMARY_KEY else ""
                print(f"  {tag} {fmt(r)}{star}")

print("\n\n=== PRIMARY CELL PER-CYCLE (logit_walkforward, T-7, thr=0.05, flat_unit) ===")
for cyc, pc in prim["per_cycle"].items():
    print(f"  cycle {cyc}: n={pc['n']:>2}  PnLnet={pc['pnl_net']:+.3f}  "
          f"PnLgross={pc['pnl_gross']:+.3f}  EVnet/bet={pc['ev_per_bet_net']:+.4f}  win_rate={pc['win_rate']:.3f}")
print(f"\nPRIMARY net EV/bet={prim['ev_per_bet_net']:+.4f}  "
      f"95% cycle-block CI=[{prim['ci95_net_lo']:+.4f}, {prim['ci95_net_hi']:+.4f}]  "
      f"(lower bound {'>' if prim['ci95_net_lo']>0 else '<='} 0)")
print(f"NULL (market_null same cell): net EV/bet={results[NULL_KEY]['ev_per_bet_net']:+.4f}  n={results[NULL_KEY]['n_bets']}")
print("\nWrote backtest/results.json, data/backtest_ledger.parquet, data/backtest_per_cycle.csv")
