#!/usr/bin/env python
"""
ROUND-2 ENGINE on clean per-token HF contracts.
Walk-forward, leak-free P(token1 YES). Label = features_hf.label (token1 resolution).
Inputs = price/time features only (decision_price, drifts, vol, staleness, volume).

Models:
  market    -- raw decision_price as the probability (the bar to beat).
  debiased  -- logistic on [price_logit, drifts, vol, log volume, staleness] with
               Platt calibration, fit on strictly-earlier cycles, frozen per held-out.

Outputs: data/predictions_hf.parquet (market_uid, horizon_days, cycle, model, p_hat, outcome)
"""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
DATA = Path(r".\data")
EPS = 1e-6


def clip01(p):
    return np.clip(p, EPS, 1 - EPS)


def logit(p):
    p = clip01(p)
    return np.log(p / (1 - p))


COLS = ["decision_price", "drift_7d", "drift_30d", "vol_30d", "hours_since_quote", "volume"]


def make_X(df):
    X = df[COLS].copy()
    X["price_logit"] = logit(df["decision_price"].values)
    X["log_volume"] = np.log1p(df["volume"].fillna(0).values)
    return X.fillna(0.0).values


def fit_debiased(train):
    Xtr = make_X(train)
    ytr = train["label"].values.astype(int)
    base = LogisticRegression(C=1.0, max_iter=2000)
    base.fit(Xtr, ytr)
    raw = base.predict_proba(Xtr)[:, 1]
    cal = LogisticRegression(C=1e6, max_iter=2000)
    cal.fit(logit(raw).reshape(-1, 1), ytr)
    return lambda df: cal.predict_proba(
        logit(base.predict_proba(make_X(df))[:, 1]).reshape(-1, 1))[:, 1]


def main():
    feat = pd.read_parquet(DATA / "features_hf.parquet")
    assert (feat["decision_time"] < feat["end_date"]).all(), "LEAK"
    cycles = sorted(feat["cycle"].unique())
    rows = []
    for H in sorted(feat["horizon_days"].unique()):
        fh = feat[feat["horizon_days"] == H]
        for cyc in cycles:
            train = fh[fh["cycle"] < cyc]
            test = fh[fh["cycle"] == cyc]
            if test.empty:
                continue
            for _, r in test.iterrows():
                rows.append(_row(r, "market", clip01(r["decision_price"]), H))
            if len(train) >= 50 and train["label"].nunique() == 2:
                pred = fit_debiased(train)
                ph = pred(test)
                for (_, r), a in zip(test.iterrows(), ph):
                    rows.append(_row(r, "debiased", a, H))
    out = pd.DataFrame(rows)
    out.to_parquet(DATA / "predictions_hf.parquet", index=False)
    print(f"[predict_hf] wrote {len(out)} rows, models {sorted(out['model'].unique())}, "
          f"cycles {cycles}")
    # quick Brier per model/horizon
    for H in sorted(out["horizon_days"].unique()):
        for m in sorted(out["model"].unique()):
            d = out[(out["horizon_days"] == H) & (out["model"] == m)]
            if len(d) < 10:
                continue
            br = np.mean((clip01(d["p_hat"]) - d["outcome"]) ** 2)
            print(f"  T-{H} {m:<10} n={len(d):<5} Brier={br:.4f}")


def _row(r, model, p, H):
    return dict(market_uid=str(r["market_id"]), horizon_days=int(H),
                cycle=int(r["cycle"]), model=model,
                p_hat=float(clip01(p)), outcome=int(r["label"]))


if __name__ == "__main__":
    main()
