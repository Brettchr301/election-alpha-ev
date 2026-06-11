#!/usr/bin/env python
"""
election-alpha-ev :: predict_v2.py
==================================
PREDICTION ENGINE v2 on the UNIFIED leak-free feature table
(data/features_v2.parquet, built by build_features_v2.py).

Goal: build calibrated, WALK-FORWARD P(outcome) models (train strictly-earlier
cycles -> predict a held-out later cycle) and score them OUT OF SAMPLE against
the raw market price, by Brier + log-loss + reliability, with a cycle-clustered
bootstrap CI on the Brier improvement. State plainly whether ANYTHING beats the
market baseline OOS.

Label  = features_v2.label  (per-contract YES resolution; never a feature).
Inputs:
  * price / time / cross-platform  : decision_price, consensus_price,
    consensus_spread, drift_7d, drift_30d, vol_30d, n_quotes_30d,
    hours_since_quote  (all known at decision_time < election_date).
  * fundamentals (state-level rows only, has_fundamentals==1):
    state_pres_margin_prior, state_pres_margin_prior2, state_pres_trend_2cyc,
    nat_pres_margin_prior, partisan_lean_vs_nat, turnout_change,
    pres_incumbent_party_D, is_pres_on_ballot.

Models
------
  1. market         : raw decision_price as the probability. THE BAR.
  2. market_debias  : favorite-longshot logit de-bias + cross-platform
                      consensus + recency/vol, with Platt (logistic) OR isotonic
                      calibration, fit walk-forward, frozen per held-out cycle.
                      (market_debias = Platt, market_debias_iso = isotonic.)
  3. fund_blend     : market_debias blended with a fundamentals logistic
                      (price + fundamentals features), defined ONLY on rows where
                      has_fundamentals==1. The real shot at beating the market.

Leakage controls
----------------
  * Re-assert decision_time < election_date for every row.
  * A held-out cycle is NEVER in its own training set; only strictly-earlier
    cycles train it. Calibrators fit on training cycles, frozen for the held-out.

Outputs
-------
  data/predictions_v2.parquet
    (market_uid, decision_time, horizon_days, cycle, office, platform,
     has_fundamentals, model, p_hat, outcome)
  Prints real Brier / log-loss / reliability per model/horizon, pooled OOS,
  per held-out cycle, with a cycle-block bootstrap 95% CI on Brier improvement
  vs the market, and an explicit beats-market verdict.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")

DATA = Path(r".\data")
EPS = 1e-6
RNG = np.random.default_rng(20260605)

# minimum prior-cycle training rows (with both labels present) to fit a model
MIN_TRAIN = 40
MIN_TRAIN_FUND = 30  # fundamentals subset is smaller


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def clip01(p):
    return np.clip(np.asarray(p, float), EPS, 1 - EPS)


def logit(p):
    p = clip01(p)
    return np.log(p / (1 - p))


def brier(y, p):
    p = clip01(p)
    return float(np.mean((p - np.asarray(y, float)) ** 2))


def logloss(y, p):
    p = clip01(p)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(y, p, bins=10):
    """Mean |empirical - predicted| over equal-count bins (calibration error)."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    order = np.argsort(p)
    p, y = p[order], y[order]
    n = len(p)
    if n < bins:
        bins = max(1, n)
    edges = np.linspace(0, n, bins + 1).astype(int)
    errs, wts = [], []
    for i in range(bins):
        a, b = edges[i], edges[i + 1]
        if b <= a:
            continue
        errs.append(abs(y[a:b].mean() - p[a:b].mean()))
        wts.append(b - a)
    return float(np.average(errs, weights=wts)) if errs else float("nan")


# ---------------------------------------------------------------------------
# feature builders
# ---------------------------------------------------------------------------
# price / time / cross-platform features (the de-bias model)
PRICE_COLS = [
    "decision_price",
    "consensus_price",
    "consensus_spread",
    "drift_7d",
    "drift_30d",
    "vol_30d",
    "n_quotes_30d",
    "hours_since_quote",
]
FUND_COLS = [
    "state_pres_margin_prior",
    "state_pres_margin_prior2",
    "state_pres_trend_2cyc",
    "nat_pres_margin_prior",
    "partisan_lean_vs_nat",
    "turnout_change",
    "pres_incumbent_party_D",
    "is_pres_on_ballot",
]


def make_X_price(df):
    X = df[PRICE_COLS].copy()
    # favorite-longshot correction: feed price logit so a linear model can bend
    # the price->prob curve.
    X["price_logit"] = logit(df["decision_price"].values)
    return X.fillna(0.0).values


def make_X_fund(df):
    """price features + fundamentals (used on the has_fundamentals subset)."""
    Xp = df[PRICE_COLS].copy()
    Xp["price_logit"] = logit(df["decision_price"].values)
    Xf = df[FUND_COLS].copy()
    X = pd.concat([Xp, Xf], axis=1)
    return X.fillna(0.0).values


def _platt(raw_tr, ytr):
    cal = LogisticRegression(C=1e6, max_iter=2000)
    cal.fit(logit(raw_tr).reshape(-1, 1), ytr)
    return lambda raw: cal.predict_proba(logit(raw).reshape(-1, 1))[:, 1]


def _iso(raw_tr, ytr):
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    cal.fit(raw_tr, ytr)
    return lambda raw: cal.predict(raw)


def fit_calibrated(train, make_X, calib="platt"):
    """Logistic base model on make_X(train), then Platt/iso calibrate, both fit
    on TRAIN only. Returns a predict(df)->p function."""
    Xtr = make_X(train)
    ytr = train["label"].values.astype(int)
    base = LogisticRegression(C=1.0, max_iter=3000)
    base.fit(Xtr, ytr)
    raw_tr = base.predict_proba(Xtr)[:, 1]
    calfn = _iso(raw_tr, ytr) if calib == "iso" else _platt(raw_tr, ytr)
    return lambda df: calfn(base.predict_proba(make_X(df))[:, 1])


# ---------------------------------------------------------------------------
# walk-forward driver
# ---------------------------------------------------------------------------
def walk_forward(feats):
    cycles = sorted(feats["cycle"].unique())
    horizons = sorted(feats["horizon_days"].unique())
    rows = []
    for H in horizons:
        fh = feats[feats["horizon_days"] == H]
        for cyc in cycles:
            train = fh[fh["cycle"] < cyc]
            test = fh[fh["cycle"] == cyc]
            if test.empty:
                continue

            # (1) market baseline -- always available, no fitting
            for _, r in test.iterrows():
                rows.append(_row(r, "market", clip01(r["decision_price"]), H))

            # (2) market de-bias (Platt + isotonic), trained on earlier cycles
            ok_train = len(train) >= MIN_TRAIN and train["label"].nunique() == 2
            if ok_train:
                pred_p = fit_calibrated(train, make_X_price, "platt")
                pred_i = fit_calibrated(train, make_X_price, "iso")
                pp = pred_p(test)
                pi = pred_i(test)
                for (_, r), a, b in zip(test.iterrows(), pp, pi):
                    rows.append(_row(r, "market_debias", a, H))
                    rows.append(_row(r, "market_debias_iso", b, H))
            else:
                # not enough history -> fall back to raw market so the row still
                # has a debias entry (degenerate, equals market). We DO record it
                # so pooled n stays comparable, but flag via p==price.
                pp = clip01(test["decision_price"].values)
                for (_, r), a in zip(test.iterrows(), pp):
                    rows.append(_row(r, "market_debias", a, H))
                    rows.append(_row(r, "market_debias_iso", a, H))

            # (3) FUNDAMENTALS + market blend (only on has_fundamentals rows,
            #     trained on has_fundamentals rows from earlier cycles)
            tr_f = train[train["has_fundamentals"] == 1]
            te_f = test[test["has_fundamentals"] == 1]
            if (len(te_f) > 0 and len(tr_f) >= MIN_TRAIN_FUND
                    and tr_f["label"].nunique() == 2):
                pred_fund = fit_calibrated(tr_f, make_X_fund, "platt")
                # market-debias predictions on the SAME fundamentals test rows
                if ok_train:
                    pdeb = pred_p(te_f)
                else:
                    pdeb = clip01(te_f["decision_price"].values)
                pf = pred_fund(te_f)
                pblend = 0.5 * pdeb + 0.5 * pf
                for (_, r), f, b in zip(te_f.iterrows(), pf, pblend):
                    rows.append(_row(r, "fundamentals", f, H))
                    rows.append(_row(r, "fund_blend", b, H))
    return pd.DataFrame(rows)


def _row(r, model, p, H):
    return dict(
        market_uid=str(r["canonical_market_uid"]),
        decision_time=r["decision_time"],
        horizon_days=int(H),
        cycle=int(r["cycle"]),
        office=str(r["office"]),
        platform=str(r["platform"]),
        has_fundamentals=int(r["has_fundamentals"]),
        model=model,
        p_hat=float(clip01(p)),
        outcome=int(r["label"]),
    )


# ---------------------------------------------------------------------------
# significance: cycle-clustered bootstrap on Brier improvement vs market
# ---------------------------------------------------------------------------
def cluster_bootstrap_diff(preds, model, ref="market", H=7, n=3000,
                           restrict_fund=False):
    """Bootstrap (resample whole cycles with replacement) the Brier improvement
    (ref_Brier - model_Brier) on the COMMON market set at horizon H.
    diff>0 => model has LOWER Brier (better). Returns (point, lo, hi, n_common)."""
    sub = preds[(preds.horizon_days == H) & (preds.model.isin([model, ref]))]
    piv = sub.pivot_table(index="market_uid", columns="model",
                          values="p_hat").dropna()
    if piv.empty or model not in piv.columns:
        return (np.nan, np.nan, np.nan, 0)
    meta = (preds[preds.horizon_days == H]
            .drop_duplicates("market_uid")
            .set_index("market_uid")[["outcome", "cycle", "has_fundamentals"]])
    piv = piv.join(meta).dropna()
    if restrict_fund:
        piv = piv[piv.has_fundamentals == 1]
    if piv.empty:
        return (np.nan, np.nan, np.nan, 0)
    point = brier(piv.outcome, piv[ref]) - brier(piv.outcome, piv[model])
    cycles = piv.cycle.unique()
    diffs = []
    for _ in range(n):
        samp = RNG.choice(cycles, size=len(cycles), replace=True)
        bs = pd.concat([piv[piv.cycle == c] for c in samp])
        diffs.append(brier(bs.outcome, bs[ref]) - brier(bs.outcome, bs[model]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (point, float(lo), float(hi), len(piv))


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def report(preds):
    print("\n" + "=" * 80)
    print("WALK-FORWARD OUT-OF-SAMPLE SCORES (real-money unified v2 markets)")
    print("Each held-out cycle scored using ONLY strictly-earlier cycles to train.")
    print("=" * 80)

    model_order = ["market", "market_debias", "market_debias_iso",
                   "fundamentals", "fund_blend"]

    for H in sorted(preds.horizon_days.unique()):
        ph = preds[preds.horizon_days == H]
        # Only count cycles where a fitted (non-degenerate) model exists, i.e.
        # drop the earliest cycle(s) that had no training history. We detect this
        # as cycles where market_debias != market for at least one row -> but for
        # honest pooled OOS we restrict to cycles that had >=1 trained model.
        trained_cycles = _trained_cycles(ph)
        pht = ph[ph.cycle.isin(trained_cycles)]
        print(f"\n----- horizon T-{H}  | trained-OOS cycles={sorted(trained_cycles)} -----")
        print(f"{'model':<20}{'n':>6}{'Brier':>10}{'LogLoss':>10}{'Reliab':>9}")
        for m in model_order:
            d = pht[pht.model == m]
            if d.empty:
                continue
            print(f"{m:<20}{len(d):>6}{brier(d.outcome,d.p_hat):>10.4f}"
                  f"{logloss(d.outcome,d.p_hat):>10.4f}"
                  f"{reliability(d.outcome,d.p_hat):>9.4f}")

    # ---- beats-market test at each horizon ----
    print("\n" + "=" * 80)
    print("BEATS-MARKET TEST: Brier improvement vs raw price, cycle-block "
          "bootstrap 95% CI")
    print("(point>0 => lower Brier; CI_lo>0 => robustly beats the market OOS)")
    print("=" * 80)
    any_beat = False
    summary = []
    for H in sorted(preds.horizon_days.unique()):
        trained_cycles = _trained_cycles(preds[preds.horizon_days == H])
        ph = preds[(preds.horizon_days == H) & (preds.cycle.isin(trained_cycles))]
        print(f"\n--- T-{H} (all common markets) ---")
        print(f"{'model':<20}{'dBrier':>10}{'CI_lo':>10}{'CI_hi':>10}{'n':>7}   verdict")
        for m in ["market_debias", "market_debias_iso", "fundamentals",
                  "fund_blend"]:
            pt, lo, hi, nc = cluster_bootstrap_diff(ph, m, "market", H)
            if np.isnan(pt):
                continue
            beats = lo > 0
            any_beat = any_beat or beats
            v = ("BEATS market" if beats else
                 ("better pt-est, CI spans 0" if pt > 0 else "worse"))
            print(f"{m:<20}{pt:>10.4f}{lo:>10.4f}{hi:>10.4f}{nc:>7}   {v}")
            summary.append((H, m, pt, lo, hi, nc, beats))

        # fundamentals-only subset (apples-to-apples where fundamentals defined)
        print(f"--- T-{H} (FUNDAMENTALS subset: has_fundamentals==1 only) ---")
        for m in ["market_debias", "fundamentals", "fund_blend"]:
            pt, lo, hi, nc = cluster_bootstrap_diff(ph, m, "market", H,
                                                    restrict_fund=True)
            if np.isnan(pt) or nc == 0:
                continue
            beats = lo > 0
            any_beat = any_beat or beats
            v = ("BEATS market" if beats else
                 ("better pt-est, CI spans 0" if pt > 0 else "worse"))
            print(f"{m+'[fund]':<20}{pt:>10.4f}{lo:>10.4f}{hi:>10.4f}{nc:>7}   {v}")
            summary.append((H, m + "[fund]", pt, lo, hi, nc, beats))

    # ---- per-cycle Brier (T-7, common markets) ----
    H = 7
    print("\n" + "=" * 80)
    print(f"PER-CYCLE OOS Brier @ T-{H} (held-out cycle; common-market set)")
    print("=" * 80)
    trained_cycles = _trained_cycles(preds[preds.horizon_days == H])
    ph = preds[(preds.horizon_days == H) & (preds.cycle.isin(trained_cycles))]
    for cyc in sorted(ph.cycle.unique()):
        c = ph[ph.cycle == cyc]
        mk = c[c.model == "market"]
        line = f"cycle {cyc} (n={len(mk):>3}): "
        for m in ["market", "market_debias", "fundamentals", "fund_blend"]:
            d = c[c.model == m]
            line += (f"{m}={brier(d.outcome,d.p_hat):.3f}  " if len(d)
                     else f"{m}=  -    ")
        print(line)

    # ---- verdict ----
    print("\n" + "=" * 80)
    print("VERDICT (out-of-sample, vs the raw market price baseline)")
    print("=" * 80)
    if any_beat:
        print("At least one model's Brier-improvement 95% CI is strictly > 0 vs the")
        print("raw market price => evidence of OOS forecasting edge. See rows above.")
    else:
        print("NO model's Brier-improvement 95% CI clears 0 vs the raw market price")
        print("at any horizon (full set OR fundamentals subset).")
        print("=> NO model beats the market baseline out of sample.")
        print("   The raw market price is the best available probability estimate;")
        print("   calibration tweaks and fundamentals do not add robust OOS skill")
        print("   on this data once cycle-clustered uncertainty is accounted for.")
    return any_beat


def _trained_cycles(ph):
    """Cycles in this horizon slice that had >=1 strictly-earlier training cycle
    (i.e. were genuinely held out with a real fitted model). The earliest cycle
    has no history and is excluded from OOS scoring to avoid degenerate
    market==debias rows inflating n."""
    cycles = sorted(ph.cycle.unique())
    return set(cycles[1:])  # drop the very first cycle (no prior training data)


def main():
    feats = pd.read_parquet(DATA / "features_v2.parquet")
    # real-money only for any edge claim
    feats = feats[~feats["is_play_money"]].copy()
    # LEAK re-assertion
    assert (feats["decision_time"] < feats["election_date"]).all(), \
        "LEAK: decision_time >= election_date"
    # corr sanity (contract-match sign gate) at T-7
    s7 = feats[feats.horizon_days == 7]
    corr7 = float(np.corrcoef(s7.decision_price, s7.label)[0, 1])
    assert 0.70 <= corr7 <= 0.90, f"contract-match corr off-band: {corr7:.4f}"
    print(f"[predict_v2] loaded {feats.canonical_market_uid.nunique()} real-money "
          f"markets x {feats.horizon_days.nunique()} horizons = {len(feats)} rows")
    print(f"[predict_v2] T-7 corr(decision_price,label)={corr7:+.4f} (gate +0.70..+0.90 PASS)")
    print(f"[predict_v2] cycles={sorted(feats.cycle.unique())}, "
          f"has_fundamentals rows={int(feats.has_fundamentals.sum())}")

    preds = walk_forward(feats)
    out_cols = ["market_uid", "decision_time", "horizon_days", "cycle",
                "office", "platform", "has_fundamentals", "model", "p_hat",
                "outcome"]
    preds[out_cols].to_parquet(DATA / "predictions_v2.parquet", index=False)
    print(f"[predict_v2] wrote {len(preds)} prediction rows -> "
          f"data/predictions_v2.parquet  models={sorted(preds.model.unique())}")

    beats = report(preds)
    return beats


if __name__ == "__main__":
    main()
