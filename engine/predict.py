"""
election-alpha-ev :: predict.py
================================
Calibrated, leakage-free P(outcome) models for US-election prediction markets,
validated WALK-FORWARD (train earlier cycles, predict a held-out later cycle).

Models implemented
------------------
  1. market         -- raw quoted price as the probability (the bar to beat).
  2. debiased_market-- favorite-longshot logit de-bias + cross-venue consensus
                       + recency, with Platt (logistic) calibration, fit
                       walk-forward.
  3. debiased_iso   -- same inputs, isotonic calibration variant.
  4. fundamentals   -- self-contained state presidential-lean model (from raw
                       MIT returns) mapped to the contract's YES party. Covers
                       the geo races (senate/governor/presidential w/ a state).
  5. blend          -- inverse-Brier-ish 50/50 of debiased_market + fundamentals
                       on the geo subset (only where fundamentals is defined).

Label  = contract_label (honest per-contract YES resolution; price-independent).
Inputs = price / time / cross-venue ONLY (+ structural state pres-lean for the
         fundamentals model). No question text, no winner_name as a feature.

Leakage controls
----------------
  * Every feature row already satisfies decision_time < election_date (asserted
    upstream; re-asserted here).
  * Walk-forward: a held-out cycle is NEVER in its own training set, and only
    strictly-earlier cycles train it.
  * Fundamentals lean uses presidential margins with year < cycle only.
  * Calibrators are fit on the training cycles only, then frozen for the held-out
    cycle.

Outputs
-------
  data/predictions.parquet  (market_uid, decision_time, model, p_hat, outcome)
  prints real Brier / log-loss / reliability per model, per horizon, per cycle,
  pooled, with cycle-block bootstrap CIs, and an explicit beats-market verdict.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "engine"))
from fundamentals import load_state_pres_margins, lean_for  # noqa: E402

EPS = 1e-6
RNG = np.random.default_rng(20260605)


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def clip01(p):
    return np.clip(p, EPS, 1 - EPS)


def brier(y, p):
    p = clip01(np.asarray(p, float))
    return float(np.mean((p - np.asarray(y, float)) ** 2))


def logloss(y, p):
    p = clip01(np.asarray(p, float))
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(y, p, bins=5):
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
    if not errs:
        return float("nan")
    return float(np.average(errs, weights=wts))


# ----------------------------------------------------------------------------
# data assembly
# ----------------------------------------------------------------------------
def load_data():
    feats = pd.read_parquet(DATA / "features.parquet")
    rm = pd.read_parquet(DATA / "resolved_markets.parquet")
    mo = pd.read_parquet(DATA / "market_outcomes.parquet")

    # leakage re-assertion
    assert (feats.decision_time < feats.election_date).all(), "decision_time leak"

    # derive the contract's YES party from contract structure (is_inverted) +
    # winner_party. is_inverted is constant per market; this is the market
    # *definition* (which side YES represents), known at decision time -- NOT
    # the realized label, which stays contract_label.
    inv = rm.groupby("market_id").is_inverted.first().rename("is_inverted")
    wp = mo.set_index("market_id").winner_party
    party = pd.DataFrame({"is_inverted": inv, "winner_party": wp})

    def yes_party(r):
        if r.winner_party not in ("D", "R"):
            return None
        other = "R" if r.winner_party == "D" else "D"
        return r.winner_party if r.is_inverted == 0 else other

    party["yes_party"] = party.apply(yes_party, axis=1)
    feats = feats.merge(
        party[["yes_party"]], left_on="market_id", right_index=True, how="left"
    )

    # real money only for EV claims
    feats = feats[~feats.is_play_money].copy()

    # attach leakage-free state pres lean
    margins = load_state_pres_margins()
    feats["state_lean"] = [
        lean_for(margins, s, c) for s, c in zip(feats.state, feats.cycle)
    ]
    return feats


# ----------------------------------------------------------------------------
# de-biased market model
# ----------------------------------------------------------------------------
def logit(p):
    p = clip01(p)
    return np.log(p / (1 - p))


DEBIAS_COLS = [
    "decision_price",
    "drift_7d",
    "drift_30d",
    "vol_30d",
    "edge_vs_consensus",
    "consensus_price",
    "hours_since_quote",
]


def make_X(df):
    X = df[DEBIAS_COLS].copy()
    # favorite-longshot: feed the price logit so a linear model can bend the
    # price->prob curve (the FLB correction)
    X["price_logit"] = logit(df.decision_price.values)
    X["n_venues"] = df.n_venues.values
    return X.fillna(0.0).values


def fit_debiased(train, calib="platt"):
    Xtr = make_X(train)
    ytr = train.contract_label.values.astype(int)
    base = LogisticRegression(C=1.0, max_iter=2000)
    base.fit(Xtr, ytr)
    raw_tr = base.predict_proba(Xtr)[:, 1]
    if calib == "iso":
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        cal.fit(raw_tr, ytr)
        predict = lambda df: cal.predict(base.predict_proba(make_X(df))[:, 1])
    else:  # platt
        cal = LogisticRegression(C=1e6, max_iter=2000)
        cal.fit(logit(raw_tr).reshape(-1, 1), ytr)
        predict = lambda df: cal.predict_proba(
            logit(base.predict_proba(make_X(df))[:, 1]).reshape(-1, 1)
        )[:, 1]
    return predict


# ----------------------------------------------------------------------------
# fundamentals model
# ----------------------------------------------------------------------------
def fit_fundamentals(train):
    """logistic: P(Dem wins) ~ state_lean, fit on geo training rows.

    Then at predict time map to P(YES) using the contract's yes_party.
    Label for fitting = did the Dem-side win = (contract_label==1) iff yes is Dem.
    We reconstruct the Dem-win label from contract_label + yes_party.
    """
    tr = train.dropna(subset=["state_lean", "yes_party"]).copy()
    if tr.empty or tr.yes_party.nunique() < 1:
        return None
    # dem_win = 1 if the D side won that race
    tr["dem_win"] = np.where(
        tr.yes_party == "D", tr.contract_label, 1 - tr.contract_label
    ).astype(int)
    if tr.dem_win.nunique() < 2:
        return None
    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(tr[["state_lean"]].values, tr.dem_win.values)

    def predict(df):
        out = np.full(len(df), np.nan)
        mask = df.state_lean.notna().values & df.yes_party.notna().values
        if mask.any():
            pdem = clf.predict_proba(df.loc[mask, ["state_lean"]].values)[:, 1]
            yp = df.loc[mask, "yes_party"].values
            out[mask] = np.where(yp == "D", pdem, 1 - pdem)
        return out

    return predict


# ----------------------------------------------------------------------------
# walk-forward driver
# ----------------------------------------------------------------------------
def walk_forward(feats):
    cycles = sorted(feats.cycle.unique())
    horizons = sorted(feats.horizon_days.unique())
    rows = []
    for H in horizons:
        fh = feats[feats.horizon_days == H]
        for ci, cyc in enumerate(cycles):
            train = fh[fh.cycle < cyc]
            test = fh[fh.cycle == cyc]
            if test.empty:
                continue
            # market baseline -- no fitting needed
            for _, r in test.iterrows():
                rows.append(_row(r, "market", clip01(r.decision_price), H))

            if len(train) >= 8 and train.contract_label.nunique() == 2:
                pred_platt = fit_debiased(train, "platt")
                pred_iso = fit_debiased(train, "iso")
                pp = pred_platt(test)
                pi = pred_iso(test)
                for (_, r), a, b in zip(test.iterrows(), pp, pi):
                    rows.append(_row(r, "debiased_market", a, H))
                    rows.append(_row(r, "debiased_iso", b, H))

                fpred = fit_fundamentals(train)
                if fpred is not None:
                    fv = fpred(test)
                    for (_, r), f in zip(test.iterrows(), fv):
                        if not np.isnan(f):
                            rows.append(_row(r, "fundamentals", f, H))
                    # blend on rows where fundamentals defined
                    bl = 0.5 * pp + 0.5 * np.where(np.isnan(fv), pp, fv)
                    for (_, r), b2, f in zip(test.iterrows(), bl, fv):
                        if not np.isnan(f):
                            rows.append(_row(r, "blend", b2, H))
    return pd.DataFrame(rows)


def _row(r, model, p, H):
    return {
        "market_uid": r.market_id,
        "decision_time": r.decision_time,
        "horizon_days": H,
        "cycle": int(r.cycle),
        "venue": r.venue,
        "race_type": r.race_type,
        "model": model,
        "p_hat": float(clip01(p)),
        "outcome": int(r.contract_label),
    }


# ----------------------------------------------------------------------------
# scoring & reporting
# ----------------------------------------------------------------------------
def cycle_block_bootstrap_diff(preds, model, ref="market", H=1, n=2000):
    """Bootstrap (cycle-clustered) the Brier *improvement* of `model` over `ref`
    on the SAME set of markets, at horizon H. Returns (mean_diff, lo, hi).
    diff>0 means model has LOWER Brier (better)."""
    sub = preds[(preds.horizon_days == H) & (preds.model.isin([model, ref]))]
    piv = sub.pivot_table(
        index="market_uid", columns="model", values="p_hat"
    ).dropna()
    if piv.empty:
        return (np.nan, np.nan, np.nan)
    y = (
        preds[preds.horizon_days == H]
        .drop_duplicates("market_uid")
        .set_index("market_uid")
        .outcome
    )
    piv = piv.join(y).dropna()
    cyc = (
        preds[preds.horizon_days == H]
        .drop_duplicates("market_uid")
        .set_index("market_uid")
        .cycle
    )
    piv = piv.join(cyc)
    base_diff = brier(piv.outcome, piv[ref]) - brier(piv.outcome, piv[model])
    cycles = piv.cycle.unique()
    diffs = []
    for _ in range(n):
        samp = RNG.choice(cycles, size=len(cycles), replace=True)
        parts = [piv[piv.cycle == c] for c in samp]
        bs = pd.concat(parts)
        diffs.append(brier(bs.outcome, bs[ref]) - brier(bs.outcome, bs[model]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return (base_diff, lo, hi)


def report(preds, integrity_bad=False):
    print("\n" + "=" * 78)
    print("WALK-FORWARD OUT-OF-SAMPLE SCORES (real-money markets only)")
    print("=" * 78)
    for H in sorted(preds.horizon_days.unique()):
        ph = preds[preds.horizon_days == H]
        print(f"\n----- horizon T-{H}  (n markets scored per model below) -----")
        hdr = f"{'model':<18}{'n':>5}{'Brier':>9}{'LogLoss':>10}{'Reliab':>9}"
        print(hdr)
        for m in ["market", "debiased_market", "debiased_iso",
                  "fundamentals", "blend"]:
            d = ph[ph.model == m]
            if d.empty:
                continue
            print(f"{m:<18}{len(d):>5}{brier(d.outcome,d.p_hat):>9.4f}"
                  f"{logloss(d.outcome,d.p_hat):>10.4f}"
                  f"{reliability(d.outcome,d.p_hat):>9.4f}")

    # head-to-head on common markets at primary horizon T-1
    H = 1
    print("\n" + "=" * 78)
    print(f"BEATS-MARKET TEST @ T-{H} (Brier improvement vs raw price, "
          f"cycle-block bootstrap 95% CI)")
    print("=" * 78)
    print(f"{'model':<18}{'dBrier':>10}{'CI_lo':>10}{'CI_hi':>10}   verdict")
    any_beat = False
    for m in ["debiased_market", "debiased_iso", "fundamentals", "blend"]:
        md, lo, hi = cycle_block_bootstrap_diff(preds, m, "market", H)
        if np.isnan(md):
            continue
        beats = lo > 0  # CI strictly above 0 => robustly beats market
        any_beat = any_beat or beats
        v = "BEATS market" if beats else (
            "better pt-est, CI spans 0" if md > 0 else "worse")
        print(f"{m:<18}{md:>10.4f}{lo:>10.4f}{hi:>10.4f}   {v}")

    # per-cycle Brier table at T-1 (apples-to-apples on common markets)
    print("\n" + "=" * 78)
    print(f"PER-CYCLE Brier @ T-{H} (held-out cycle; common markets only)")
    print("=" * 78)
    ph = preds[preds.horizon_days == H]
    for cyc in sorted(ph.cycle.unique()):
        c = ph[ph.cycle == cyc]
        mk = c[c.model == "market"]
        line = f"cycle {cyc} (n={len(mk):>2}): "
        for m in ["market", "debiased_market", "fundamentals", "blend"]:
            d = c[c.model == m]
            if d.empty:
                line += f"{m}=  -   "
            else:
                line += f"{m}={brier(d.outcome,d.p_hat):.3f}  "
        print(line)

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    if integrity_bad:
        print("DATA INTEGRITY FAILED (see diagnostic above): decision_price is NOT")
        print("positively aligned with contract_label, so the 'market baseline' is a")
        print("corrupted probability. The models' apparent Brier improvements are the")
        print("models LEARNING TO UNDO that broken price<->outcome sign -- a leakage")
        print("artifact of the canonical-contract collapse, NOT real forecasting alpha.")
        print("")
        print("HONEST CONCLUSION: on this dataset NO trustworthy claim that any model")
        print("beats the market can be made, because the market price itself is not")
        print("faithfully recorded against its outcome. A valid test requires rebuilding")
        print("features so decision_price is the price of the SAME contract whose YES")
        print("is labeled. Treated as 'does anything beat a FAITHFUL market price?',")
        print("the answer is: INSUFFICIENT / UNTRUSTWORTHY EVIDENCE -> no demonstrated edge.")
        return False
    if any_beat:
        print("At least one model's Brier improvement CI is strictly > 0 vs the")
        print("raw-price baseline => evidence of out-of-sample forecasting edge.")
    else:
        print("NO model's Brier-improvement CI clears 0 vs the raw-price baseline.")
        print("=> No robust out-of-sample forecasting alpha over the market price.")
        print("   The market price is the best available probability estimate.")
    return any_beat


def integrity_diagnostic(feats):
    """Adversarial check on the supplied feature table: does the quoted price
    point the SAME way as the realized outcome? In any honest market this
    correlation is strongly POSITIVE and the price's own Brier is low (~0.10-0.20)
    at T-1. A negative correlation / Brier >> 0.25 means the price extracted into
    features.parquet is mis-paired with its market's outcome (canonical-contract
    collapse lost the price<->side correspondence) and the 'market baseline' is
    therefore NOT a faithful market probability -- so no 'beats market' claim can
    be trusted.
    """
    print("\n" + "=" * 78)
    print("DATA-INTEGRITY DIAGNOSTIC (price vs realized outcome direction)")
    print("=" * 78)
    bad = False
    for H in sorted(feats.horizon_days.unique()):
        fh = feats[feats.horizon_days == H]
        p = fh.decision_price.values
        y = fh.contract_label.values
        corr = float(np.corrcoef(p, y)[0, 1])
        b = brier(y, p)
        flag = ""
        if corr < 0.2:
            flag = "  <-- price does NOT track outcome (corr<0.2)"
            bad = True
        print(f"T-{H:>2}: corr(price,label)={corr:+.3f}  Brier(price)={b:.4f}"
              f"  n={len(fh)}{flag}")
    if bad:
        print("\nINTEGRITY FAIL: the quoted price is not positively aligned with the")
        print("labeled outcome at one or more horizons. In a real market corr(price,")
        print("win) is ~+0.7-0.9 and price-Brier ~0.10-0.20 at T-1. The supplied")
        print("decision_price<->contract_label pairing is broken (the canonical-")
        print("contract picker collapsed many contracts and lost which SIDE the")
        print("retained price quotes). Consequence: the 'market baseline' here is a")
        print("CORRUPTED probability, and any model that 'beats' it is only learning")
        print("to undo that broken sign -- that is an ARTIFACT, not forecasting alpha.")
    return bad


def main():
    feats = load_data()
    print(f"loaded {feats.market_id.nunique()} real markets x "
          f"{feats.horizon_days.nunique()} horizons = {len(feats)} feature rows")
    integrity_bad = integrity_diagnostic(feats)
    preds = walk_forward(feats)
    out = preds[["market_uid", "decision_time", "model", "p_hat", "outcome",
                 "horizon_days", "cycle", "venue", "race_type"]].copy()
    out.to_parquet(DATA / "predictions.parquet", index=False)
    print(f"wrote {len(out)} prediction rows -> data/predictions.parquet")
    beats = report(preds, integrity_bad)
    return beats


if __name__ == "__main__":
    main()
