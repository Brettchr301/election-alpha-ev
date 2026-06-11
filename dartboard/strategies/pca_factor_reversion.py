"""
pca_factor_reversion -- National-environment PCA factor residual reversion.

Catalog dart #2 (class: factor-model). Hypothesis under test:

  On any given day MANY simultaneous races co-move because they share a national
  political "environment" (a generic-ballot / partisan tide factor). A market
  whose price moves AWAY from what that common factor explains has an
  IDIOSYNCRATIC residual. If markets over-react idiosyncratically, that residual
  MEAN-REVERTS: a race whose YES price ran up far more than peers (large positive
  residual z) is over-priced and should resolve YES LESS often than its price
  implies (fade it -> buy NO), and a race whose price slumped idiosyncratically
  (large negative residual z) is under-priced (buy YES).

Construction (STRICTLY CAUSAL -- no lookahead anywhere):
  - Work WITHIN an election cycle (the set of races that share a national
    environment). Build a daily wide matrix of LOGIT(yes_price) per market.
  - Daily returns = first difference of logit-price.
  - TRAILING-WINDOW PCA: on each decision day t, fit PCA on returns observed in
    the trailing `pca_window` days using ONLY rows up to and including t. Take the
    top `n_factors` principal components as the national factor(s).
  - For each market, regress its trailing returns on the trailing factor scores
    (OLS, trailing window) -> beta. The residual return each day is
    r_it - beta_i . factor_t. The market's idiosyncratic state is the trailing
    cumulative residual, standardised by its trailing residual vol -> z_it.
  - ENTRY at z (|z|>z_entry): fade the residual.
        z >= +z_entry  (price ran up idiosyncratically) -> BUY NO
        z <= -z_entry  (price slumped idiosyncratically) -> BUY YES
    Beta-hedge the factor to ~0 is implicit: by trading the RESIDUAL (factor
    component removed), the dart is, by construction, factor-neutral at entry.
  - One entry per market (first day it triggers, no earlier than the trailing
    window is filled and no later than T-`min_days_to_res`). Held to resolution
    (the harness settles every trade to $0/$1), so the EV claim is purely about
    whether the faded/backed side wins MORE than the entry price implied.

Causality guarantees:
  - PCA, betas, residual vol, and z all use ONLY data with as_of <= decision day.
  - The factor sign is arbitrary in PCA; we never use it directionally -- only the
    market's own residual z (sign of the residual is well-defined) drives the side.
  - Resolution labels are NEVER read in trade generation; they only enter at
    scoring/placebo. The placebo (label shuffle) MUST collapse this dart's EV.

This is a v0 factor dart: a directional reversion probe, not a tuned book. The
honest question is whether idiosyncratic residual reversion survives fees +
cluster-robust CI + the outcome-relabel placebo on DISCOVERY. Report the real
numbers; if the CI spans 0, it is NOT signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Strategy, trades_from_panel, empty_trades
from ..data import DartData

# --- knobs (pre-registered, not tuned against the holdout) ------------------
PCA_WINDOW = 21          # trailing days for PCA + beta + residual stats
MIN_RACES = 10           # require >=10 simultaneous races to define a factor
N_FACTORS = 1            # top-k national factors removed (national tide)
Z_ENTRY = 2.0            # |residual z| > 2 triggers a fade
MIN_OBS_REG = 8          # min trailing return obs to estimate a market's beta
MIN_DAYS_TO_RES = 14     # no entries inside T-14 (exit-by-T-14 spirit)
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1.0 - p))


class PcaFactorReversion(Strategy):
    name = "pca_factor_reversion"
    description = ("Trailing-window PCA on logit-price returns across >=10 "
                   "simultaneous races; fade idiosyncratic residual |z|>2 "
                   "(z>0->buy NO, z<0->buy YES), factor-neutral, no entries "
                   "inside T-14. Strictly causal.")
    requires_real_money = True

    def generate_trades(self, data: DartData, split: str = "discovery") -> pd.DataFrame:
        panel = data.for_split(split)
        panel = panel[~panel["is_play_money"].astype(bool)].copy()
        if panel.empty:
            return empty_trades()

        panel["as_of"] = pd.to_datetime(panel["as_of"], utc=True)
        panel["day"] = panel["as_of"].dt.floor("D")
        # one quote per (market, day): last quote that day
        panel = (panel.sort_values(["canonical_market_uid", "as_of"])
                       .groupby(["canonical_market_uid", "day"], as_index=False)
                       .last())

        picks = []   # list of (market_uid, decision_day, side)
        for cyc, sub in panel.groupby("cycle", dropna=True):
            picks.extend(self._cycle_signals(sub))

        if not picks:
            return empty_trades()

        # Realize each pick as a trade on the panel row at its decision day.
        sel = pd.DataFrame(picks, columns=["canonical_market_uid", "day", "side"])
        merged = sel.merge(
            panel[["canonical_market_uid", "day", "as_of", "yes_price",
                   "race_cluster", "venue", "yes_label", "cycle",
                   "is_play_money", "fee_free_politics"]],
            on=["canonical_market_uid", "day"], how="left",
        )
        merged = merged.dropna(subset=["yes_price", "yes_label", "race_cluster"])
        if merged.empty:
            return empty_trades()

        yes = merged[merged["side"] == "YES"]
        no = merged[merged["side"] == "NO"]
        parts = []
        if not yes.empty:
            parts.append(trades_from_panel(yes, side="YES", size=1.0,
                                           strat_name=self.name))
        if not no.empty:
            parts.append(trades_from_panel(no, side="NO", size=1.0,
                                           strat_name=self.name))
        if not parts:
            return empty_trades()
        out = pd.concat(parts, ignore_index=True)
        # one entry per market (first trigger). Guard against any dup.
        out = out.sort_values("entry_as_of").drop_duplicates("market_uid", keep="first")
        return out.reset_index(drop=True)

    # ---------------------------------------------------------------------
    def _cycle_signals(self, sub: pd.DataFrame):
        """Strictly-causal residual-reversion signals within one cycle.

        Returns list of (market_uid, decision_day, side). One signal per market:
        the FIRST day its idiosyncratic residual |z|>Z_ENTRY (with enough
        trailing history and outside T-14)."""
        sub = sub.copy()
        sub["dtr"] = sub["days_to_resolution"].astype(float)

        # wide logit-price matrix: rows=day, cols=market
        wide = sub.pivot_table(index="day", columns="canonical_market_uid",
                               values="yes_price", aggfunc="last").sort_index()
        if wide.shape[1] < MIN_RACES or wide.shape[0] < PCA_WINDOW + 2:
            return []
        days = wide.index.to_numpy()
        mkts = wide.columns.to_numpy()

        logit = pd.DataFrame(_logit(wide.to_numpy()), index=wide.index,
                             columns=wide.columns)
        rets = logit.diff()                      # daily logit returns

        # days_to_resolution per (day, market) for the T-14 gate
        dtr_wide = sub.pivot_table(index="day", columns="canonical_market_uid",
                                   values="dtr", aggfunc="last").reindex(
                                       index=wide.index, columns=wide.columns)

        signaled = set()
        results = []
        day_list = list(wide.index)
        # iterate decision days from the point we have a full trailing window
        for ti in range(PCA_WINDOW, len(day_list)):
            t = day_list[ti]
            win_days = day_list[ti - PCA_WINDOW:ti + 1]   # trailing incl. t
            R = rets.loc[win_days]                          # (window, markets)
            # markets present (non-na) across the whole trailing window
            valid_cols = R.columns[R.notna().sum(axis=0) >= MIN_OBS_REG]
            if len(valid_cols) < MIN_RACES:
                continue
            Rv = R[valid_cols]
            # fill return gaps with 0 (no move) so PCA/regression are defined;
            # uses only in-window observed returns -> causal.
            Rf = Rv.fillna(0.0)
            X = Rf.to_numpy()                               # (W, M) raw returns

            # PCA derives the FACTOR DIRECTION from the cross-sectionally centred
            # returns (center across MARKETS each day so the factor captures
            # CO-MOVEMENT, not a market's own drift). The factor SCORES are then
            # the projection of the *raw* returns onto that direction, so betas
            # and residuals are computed on raw returns -> the cumulative residual
            # is a genuine idiosyncratic logit DRIFT (does not vanish by
            # construction). All quantities use only window data -> causal.
            day_mean = X.mean(axis=1, keepdims=True)        # national mean move/day
            Xc = X - day_mean                               # cross-section demeaned
            try:
                U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            except np.linalg.LinAlgError:
                continue
            k = min(N_FACTORS, S.shape[0])
            if k < 1 or S[0] <= EPS:
                continue
            loadings = Vt[:k, :]                            # (k, M) factor dirs
            # factor scores per day = raw cross-section move projected on dirs.
            F = X @ loadings.T                              # (W, k) factor scores
            # per-market OLS on the factor with NO intercept: r_it = beta_i.F_t +
            # resid_it. Omitting the intercept is deliberate -- it lets the
            # cumulative residual carry the market's idiosyncratic DRIFT (an
            # intercept would absorb it and force sum(resid)=0, killing the
            # signal). Beta absorbs only the common national co-movement.
            try:
                FtF_inv = np.linalg.inv(F.T @ F + EPS * np.eye(k))
            except np.linalg.LinAlgError:
                continue
            Hat = FtF_inv @ F.T                              # (k, W)
            for j, m in enumerate(valid_cols):
                # market already signalled? skip
                if m in signaled:
                    continue
                # T-14 gate: must be outside min_days_to_res at decision day
                dtr_t = dtr_wide.at[t, m] if m in dtr_wide.columns else np.nan
                if not (isinstance(dtr_t, (int, float)) and dtr_t == dtr_t):
                    continue
                if dtr_t < MIN_DAYS_TO_RES:
                    continue
                y = X[:, j]                                 # raw returns
                beta = Hat @ y                              # (k,) factor loading
                resid = y - F @ beta                        # (W,) idiosyncratic
                rstd = resid.std(ddof=1)
                if not (rstd == rstd) or rstd <= EPS:
                    continue
                # cumulative idiosyncratic logit move over the window vs its own
                # vol -> z. Mean-reversion fades a large |z|.
                cum_resid = resid.sum()
                z = cum_resid / (rstd * np.sqrt(len(resid)))
                if z >= Z_ENTRY:
                    # ran up idiosyncratically -> overpriced -> fade -> buy NO
                    results.append((m, t, "NO"))
                    signaled.add(m)
                elif z <= -Z_ENTRY:
                    # slumped idiosyncratically -> underpriced -> buy YES
                    results.append((m, t, "YES"))
                    signaled.add(m)
        return results
