"""
snooping.py -- Data-snooping corrections over the FROZEN N=512 trial universe.

Implements the three pre-registered tests; a candidate must survive ALL THREE
on the held-out cycle:
  1. White's Reality Check  (stationary bootstrap, Politis-Romano, B=5000, block 10)
  2. Hansen's SPA           (consistent, studentized, B=5000)
  3. Deflated Sharpe Ratio  (Bailey & Lopez de Prado 2014, trials=N)

All tests operate on a TxN matrix of per-period "performance" series, one column
per strategy. Here each strategy's series is its vector of per-trade NET returns
on the held-out cycle (the loss relative to a zero benchmark = the return itself,
since the benchmark is "don't trade", value 0). We test H0: max_k E[f_k] <= 0.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Stationary bootstrap (Politis & Romano 1994)
# ---------------------------------------------------------------------------
def stationary_bootstrap_indices(n: int, block_mean_len: float, rng: np.random.Generator) -> np.ndarray:
    """Return n resampled indices via the stationary bootstrap with mean block
    length `block_mean_len` (geometric block lengths, prob p=1/L of a new start).
    """
    p = 1.0 / block_mean_len
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(0, n)
    for t in range(1, n):
        if rng.random() < p:
            idx[t] = rng.integers(0, n)
        else:
            idx[t] = (idx[t - 1] + 1) % n
    return idx


def _align_panel(series_list: list[np.ndarray]) -> np.ndarray:
    """Build a TxN matrix by padding each strategy's return vector to the max
    length with its own mean (so padding is mean-zero in deviations and does not
    bias the column mean). Strategies with 0 trades become an all-zero column.
    """
    n = len(series_list)
    T = max((len(s) for s in series_list), default=0)
    if T == 0:
        return np.zeros((0, n))
    M = np.zeros((T, n))
    for k, s in enumerate(series_list):
        if len(s) == 0:
            M[:, k] = 0.0
        elif len(s) == T:
            M[:, k] = s
        else:
            M[:len(s), k] = s
            M[len(s):, k] = s.mean()
    return M


def whites_reality_check(series_list: list[np.ndarray], B: int = 5000,
                         block_mean_len: float = 10.0, seed: int = 7) -> dict:
    """White's Reality Check p-value for H0: best strategy has E[f]<=0.

    f_k = per-trade net return of strategy k vs the zero ("no-trade") benchmark.
    Statistic V = max_k sqrt(T) * mean(f_k). Bootstrap the centered statistic.
    """
    rng = np.random.default_rng(seed)
    M = _align_panel(series_list)
    T, N = M.shape
    if T == 0:
        return {"p_value": 1.0, "V": 0.0, "best_k": -1, "N": N, "T": 0}
    means = M.mean(axis=0)
    V = np.sqrt(T) * means.max()
    best_k = int(np.argmax(means))

    count = 0
    for _ in range(B):
        idx = stationary_bootstrap_indices(T, block_mean_len, rng)
        Mb = M[idx, :]
        # centered bootstrap statistic
        boot_means = Mb.mean(axis=0) - means
        Vb = np.sqrt(T) * boot_means.max()
        if Vb >= V:
            count += 1
    p = (count + 1) / (B + 1)
    return {"p_value": float(p), "V": float(V), "best_k": best_k, "N": int(N), "T": int(T)}


def hansen_spa(series_list: list[np.ndarray], B: int = 5000,
               block_mean_len: float = 10.0, seed: int = 11) -> dict:
    """Hansen's SPA test (consistent, studentized) p-value for H0: no strategy
    beats the zero benchmark.

    Studentized statistic T_SPA = max_k sqrt(T)*mean(f_k)/std(f_k).
    Consistent recentering: only strategies with mean >= -A_T*std (the
    "consistent" threshold) keep their sample mean in the bootstrap null; clearly
    bad strategies are recentered to 0 (down-weighted), giving a less
    conservative, consistent test.
    """
    rng = np.random.default_rng(seed)
    M = _align_panel(series_list)
    T, N = M.shape
    if T == 0:
        return {"p_value": 1.0, "T_spa": 0.0, "best_k": -1, "N": N, "T": 0}
    means = M.mean(axis=0)
    sds = M.std(axis=0, ddof=1)
    sds_safe = np.where(sds < 1e-12, np.inf, sds)  # zero-variance -> infinite std -> studentized 0
    z = np.sqrt(T) * means / sds_safe
    T_spa = float(np.nanmax(z))
    best_k = int(np.nanargmax(z))

    # consistent recentering threshold A_T = sqrt(2 log log T) (Hansen 2005)
    A_T = np.sqrt(2.0 * np.log(np.log(max(T, 3))))
    keep = means >= -(sds * A_T / np.sqrt(T))   # which means survive into the null
    g = np.where(keep, means, 0.0)              # recentered means for the null

    count = 0
    for _ in range(B):
        idx = stationary_bootstrap_indices(T, block_mean_len, rng)
        Mb = M[idx, :]
        boot_means = Mb.mean(axis=0) - g         # recenter by g (not raw mean)
        zb = np.sqrt(T) * boot_means / sds_safe
        Tb = np.nanmax(zb)
        if Tb >= T_spa:
            count += 1
    p = (count + 1) / (B + 1)
    return {"p_value": float(p), "T_spa": float(T_spa), "best_k": best_k,
            "N": int(N), "T": int(T)}


def deflated_sharpe_ratio(best_series: np.ndarray, all_sharpes: np.ndarray,
                          trials_N: int) -> dict:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    best_series : per-trade net returns of the candidate (the selected strategy).
    all_sharpes : array of the (non-annualized, per-trade) Sharpe ratios of ALL
                  N trials -- used for the variance-of-trial-Sharpes term.
    trials_N    : number of independent trials (=512 frozen).

    Returns the DSR (a probability) and the expected-max-Sharpe threshold SR0.
    DSR > 0.95 => the candidate's Sharpe survives the multiple-testing inflation.
    """
    r = np.asarray(best_series, dtype=float)
    T = len(r)
    if T < 3:
        return {"dsr": 0.0, "sr_hat": 0.0, "sr0": np.inf, "T": T, "trials": trials_N}
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 1e-12 else 0.0
    g = stats.skew(r)
    k = stats.kurtosis(r, fisher=False)  # non-excess kurtosis

    var_sr = np.nanvar(all_sharpes[np.isfinite(all_sharpes)], ddof=1) if np.isfinite(all_sharpes).sum() > 1 else 0.0
    sigma_sr = np.sqrt(var_sr)

    # expected maximum of N independent trial Sharpes (Bailey-LdP eq.):
    # SR0 = sigma_SR * [ (1-gamma) Z^-1(1-1/N) + gamma Z^-1(1-1/(N e)) ]
    euler = 0.5772156649
    N = max(trials_N, 2)
    z1 = stats.norm.ppf(1.0 - 1.0 / N)
    z2 = stats.norm.ppf(1.0 - 1.0 / (N * np.e))
    sr0 = sigma_sr * ((1.0 - euler) * z1 + euler * z2)

    # DSR = Z( (SR_hat - SR0) * sqrt(T-1) / sqrt(1 - g*SR_hat + (k-1)/4 * SR_hat^2) )
    denom = 1.0 - g * sr + (k - 1.0) / 4.0 * sr * sr
    denom = max(denom, 1e-9)
    stat = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(denom)
    dsr = float(stats.norm.cdf(stat))
    return {"dsr": dsr, "sr_hat": float(sr), "sr0": float(sr0),
            "sigma_sr": float(sigma_sr), "skew": float(g), "kurt": float(k),
            "T": int(T), "trials": int(trials_N)}
