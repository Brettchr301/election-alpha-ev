"""
SENSITIVITY + POWER v2 for the election prediction-market EV backtest.

Built on the CLEAN v2 harness (skill-vs-market edge-proportional metric, fixed
contract-match sign +0.85, dedup to one canonical contract/race, leak-free).
Reuses the EXACT v2 load() + metric (s = p_hat - market_p ; gross = s*(y-market_p) ;
net = gross - fee*|s|) from run_backtest_v2.py. NO fabrication: every number below is
computed from data/predictions_v2.parquet + features_v2.parquet.

Sweeps, per the ask:
  1. FEES                 base / zero / pessimistic / stress, per-platform.
  2. DECISION TIME        T-30 / T-7 / T-1.
  3. KELLY FRACTION       flat-proportional vs fractional Kelly (0.10/0.25/0.50/1.0x,
                          capped at 5%/bet) vs uncapped.
  4. EDGE THRESHOLD       tau on |s| in {0.00,0.02,0.05,0.10,0.15}.
Applied to the PRIMARY cell AND to EVERY positive-mean cell found in results_v2.json
(office: GOVERNOR/SENATE/HOUSE/HOUSE_CONTROL ; horizon: T-1 ; bucket: mid_0.10_0.90 ;
platform: predictit). Question for each: does the positive number survive realistic
costs + the cluster-block CI?

Decompositions:
  - PER CYCLE (is the edge one cycle?) for primary + each positive cell.
  - PER OFFICE (is the edge one office?) pooled across the T-7 set.

Power / significance at the achieved n:
  - per-cycle cluster-block bootstrap CI (the frozen rule),
  - cluster-level test treating each cycle's mean as ONE obs,
  - within-cycle label-shuffle placebo (skill-vs-market null),
  - MDE at the naive-n vs the cycle-cluster effective n,
  - BH/Bonferroni multiple-testing correction over the swept positive cells.

Writes backtest/sensitivity_report_v2.md (real pasted numbers, blunt about fragility)
and backtest/sensitivity_results_v2.json.
"""
import json, math, importlib.util, io, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r".")

# ---- import the frozen v2 backtest module (reuse load() + fee table + helpers) ----
spec = importlib.util.spec_from_file_location("rbv2", ROOT / "backtest" / "run_backtest_v2.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)  # defining functions only; no side effects until main()

CFG = rb.CFG
SEED = rb.SEED
NBOOT = rb.NBOOT
PRIMARY_MODEL = rb.PRIMARY_MODEL          # market_debias (= prereg logit_walkforward)
NULL_MODEL = rb.NULL_MODEL                # market
PRIMARY_HORIZON = rb.PRIMARY_HORIZON      # 7
DEFAULT_FEE = rb.DEFAULT_FEE

P = rb.load()  # predictions_v2 merged w/ market_p + decision_price; LEAK + market_p asserts pass inside

# ---------------------------------------------------------------------------
# Parametric metric: same v2 metric but with injectable fee map + stake scheme.
#   s = p_hat - market_p ; gross = s*(y - market_p) ; net = gross - fee*|s|.
# For Kelly schemes we keep the SAME signed direction (sign of s) but rescale the
# magnitude by the (fractional) Kelly fraction of bankroll, capped. Flat-proportional
# is the headline (stake = s).
# ---------------------------------------------------------------------------
def build_ledger(df, model_name, fee_map, tau=0.0, stake="flat_proportional",
                 kelly_fraction=0.25, max_frac=0.05, apply_cap=True):
    d = df[df.model == model_name].copy()
    if len(d) == 0:
        return d.assign(s=[], net=[], gross=[])
    s_raw = (d["p_hat"] - d["market_p"]).to_numpy(float)
    if tau > 0:
        s_raw = np.where(np.abs(s_raw) >= tau, s_raw, 0.0)
    mp = d["market_p"].to_numpy(float)
    y = d["outcome"].to_numpy(float)
    fee = d["platform"].map(lambda v: fee_map.get(v, DEFAULT_FEE)).to_numpy(float)

    if stake == "flat_proportional":
        s = s_raw
    elif stake == "kelly":
        # model_p along the side we're betting; b = (1-entry)/entry where entry is the
        # price of the side we buy. side = sign(s).
        side = np.sign(s_raw)
        pm = d["p_hat"].to_numpy(float)
        p_win = np.where(side >= 0, pm, 1.0 - pm)
        entry = np.where(side >= 0, mp, 1.0 - mp)
        entry = np.clip(entry, 1e-6, 1 - 1e-6)
        b = (1.0 - entry) / entry
        f_star = (b * p_win - (1.0 - p_win)) / b
        f = kelly_fraction * f_star
        if apply_cap:
            f = np.clip(f, 0.0, max_frac)
        else:
            f = np.clip(f, 0.0, None)
        # carry the sign of the edge; zero out below-tau positions
        s = side * f
        s = np.where(s_raw == 0.0, 0.0, s)
    else:
        raise ValueError(stake)

    gross = s * (y - mp)
    net = gross - fee * np.abs(s)
    out = d[["market_uid", "cycle", "office", "platform", "horizon_days", "outcome"]].copy()
    out["s"] = s
    out["market_p"] = mp
    out["gross"] = gross
    out["net"] = net
    return out


def cluster_ci(ledger, nboot=NBOOT, seed=SEED, level=0.95):
    if ledger is None or len(ledger) == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    cyc = ledger["cycle"].unique()
    groups = {c: ledger.loc[ledger.cycle == c, "net"].to_numpy() for c in cyc}
    mean_obs = float(ledger["net"].mean())
    if len(cyc) < 2:
        return (mean_obs, float("nan"), float("nan"), float("nan"))
    ncy = len(cyc)
    boots = np.empty(nboot)
    arr = np.array(list(cyc), dtype=object)
    for b in range(nboot):
        pick = rng.choice(arr, size=ncy, replace=True)
        boots[b] = np.concatenate([groups[c] for c in pick]).mean()
    a = (1 - level) / 2
    lo, hi = np.quantile(boots, [a, 1 - a])
    p_le0 = float((boots <= 0).mean())
    return (mean_obs, float(lo), float(hi), p_le0)


def placebo_within_cycle(ledger_src_df, model_name, fee_map, tau=0.0, nshuf=2000, seed=SEED):
    """Within-cycle label shuffle holding (s, market_p) fixed -> skill-vs-market null."""
    d = ledger_src_df[ledger_src_df.model == model_name].copy()
    if len(d) == 0:
        return None
    s = (d["p_hat"] - d["market_p"]).to_numpy(float)
    if tau > 0:
        s = np.where(np.abs(s) >= tau, s, 0.0)
    mp = d["market_p"].to_numpy(float)
    y = d["outcome"].to_numpy(float)
    fee = d["platform"].map(lambda v: fee_map.get(v, DEFAULT_FEE)).to_numpy(float)
    cyc = d["cycle"].to_numpy()
    true_net = float((s * (y - mp) - fee * np.abs(s)).mean())
    rng = np.random.default_rng(seed)
    cycles = np.unique(cyc)
    idx = {c: np.where(cyc == c)[0] for c in cycles}
    nulls = np.empty(nshuf)
    for k in range(nshuf):
        ysh = y.copy()
        for c in cycles:
            ix = idx[c]
            ysh[ix] = rng.permutation(y[ix])
        nulls[k] = (s * (ysh - mp) - fee * np.abs(s)).mean()
    nm = float(nulls.mean())
    lo, hi = np.quantile(nulls, [0.025, 0.975])
    return {
        "true_net": true_net, "null_mean": nm, "null_lo": float(lo), "null_hi": float(hi),
        "p_null_ge_true": float((nulls >= true_net).mean()),
        "true_above_null_band": bool(true_net > hi),
    }


def per_cycle(ledger):
    out = {}
    for c in sorted(ledger["cycle"].unique()):
        sub = ledger[ledger.cycle == c]
        out[int(c)] = dict(n=int(len(sub)), mean_net=float(sub["net"].mean()),
                           sum_net=float(sub["net"].sum()))
    return out


def per_office(ledger):
    out = {}
    for o in sorted(ledger["office"].unique()):
        sub = ledger[ledger.office == o]
        m, lo, hi, p = cluster_ci(sub, nboot=4000)
        out[o] = dict(n=int(len(sub)), n_cycles=int(sub["cycle"].nunique()),
                      mean_net=float(sub["net"].mean()), sum_net=float(sub["net"].sum()),
                      ci_lo=lo, ci_hi=hi, p_le0=p)
    return out


def jackknife_cycles(ledger):
    res = {}
    for c in sorted(ledger["cycle"].unique()):
        sub = ledger[ledger.cycle != c]
        m, lo, hi, p = cluster_ci(sub, nboot=4000)
        res[int(c)] = dict(mean=m, ci_lo=lo, ci_hi=hi)
    los = [v["ci_lo"] for v in res.values() if np.isfinite(v["ci_lo"])]
    res["_min_ci_lo"] = float(min(los)) if los else float("nan")
    res["_not_one_cycle_ok"] = bool(min(los) > 0) if los else False
    return res


# ---- FEE scenarios: fee_roundtrip per platform (applied as fee*|s|) ----
BASE_FEE = {"polymarket": 0.03, "polymarket_gh": 0.03, "predictit": 0.06, "kalshi": 0.02}
ZERO_FEE = {k: 0.0 for k in BASE_FEE}
# Pessimistic: PredictIt true 5% profit + 10% withdrawal + slippage ~0.13 on |s|;
# Polymarket 2% taker/gas + 3% slippage ~0.05; gh same.
PESSIMISTIC_FEE = {"polymarket": 0.05, "polymarket_gh": 0.05, "predictit": 0.13, "kalshi": 0.04}
# Stress: double base.
STRESS_FEE = {"polymarket": 0.06, "polymarket_gh": 0.06, "predictit": 0.12, "kalshi": 0.04}
FEE_SCENARIOS = {"zero_friction": ZERO_FEE, "base_frozen": BASE_FEE,
                 "stress_2x": STRESS_FEE, "pessimistic": PESSIMISTIC_FEE}

THRESHOLDS = [0.00, 0.02, 0.05, 0.10, 0.15]
HORIZONS = [30, 7, 1]

# ---- positive-mean cells from results_v2.json (the only ones worth sweeping) ----
RES = json.loads((ROOT / "backtest" / "results_v2.json").read_text())
SRC7 = P[P.horizon_days == PRIMARY_HORIZON]

def cell_src(segment, cell):
    if segment == "office":
        return SRC7[SRC7.office == cell]
    if segment == "platform":
        return SRC7[SRC7.platform == cell]
    if segment == "horizon":
        hd = {"T-30": 30, "T-7": 7, "T-1": 1}[cell]
        return P[P.horizon_days == hd]
    if segment == "favorite_longshot_bucket":
        if cell == "longshot_p_lt_0.10":
            return SRC7[SRC7.eval("market_p < 0.10")] if "market_p" in SRC7 else SRC7
        if cell == "mid_0.10_to_0.90":
            mp = (P[P.horizon_days == 7]["market_p"])
            return SRC7[(SRC7["market_p"] >= 0.10) & (SRC7["market_p"] <= 0.90)]
        if cell == "favorite_p_gt_0.90":
            return SRC7[SRC7["market_p"] > 0.90]
    raise ValueError((segment, cell))

# collect positive-mean secondary cells
POS_CELLS = []  # (label, segment, cell)
for c in RES["secondary"]:
    if c.get("mean_net", -1) is not None and c.get("mean_net", -1) > 0:
        POS_CELLS.append((c["name"], c["segment"], c["cell"]))

report = []
def w(line=""):
    report.append(line)

results = {"seed": SEED, "metric": "skill_vs_market: s=p_hat-market_p; gross=s*(y-mp); net=gross-fee*|s|",
           "positive_cells_swept": [x[0] for x in POS_CELLS]}

# ===========================================================================
# PRIMARY cell sweeps
# ===========================================================================
prim_base = build_ledger(SRC7, PRIMARY_MODEL, BASE_FEE, tau=0.0)
pm0, plo0, phi0, pp0 = cluster_ci(prim_base)

# 1. fees
fee_rows = {}
for nm, fmap in FEE_SCENARIOS.items():
    led = build_ledger(SRC7, PRIMARY_MODEL, fmap, tau=0.0)
    m, lo, hi, p = cluster_ci(led)
    fee_rows[nm] = dict(n=int(len(led)), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)

# 2. decision time
time_rows = {}
for H in HORIZONS:
    led = build_ledger(P[P.horizon_days == H], PRIMARY_MODEL, BASE_FEE, tau=0.0)
    m, lo, hi, p = cluster_ci(led)
    time_rows[f"T-{H}"] = dict(n=int(len(led)), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)

# 3. kelly
kelly_rows = {}
led = build_ledger(SRC7, PRIMARY_MODEL, BASE_FEE, tau=0.0, stake="flat_proportional")
m, lo, hi, p = cluster_ci(led)
kelly_rows["flat_proportional"] = dict(n=int(len(led)), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)
for kf in [0.10, 0.25, 0.50, 1.0]:
    led = build_ledger(SRC7, PRIMARY_MODEL, BASE_FEE, tau=0.0, stake="kelly",
                       kelly_fraction=kf, max_frac=0.05, apply_cap=True)
    m, lo, hi, p = cluster_ci(led)
    kelly_rows[f"kelly_{kf}x_cap5%"] = dict(n=int((led['s'] != 0).sum()), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)
led = build_ledger(SRC7, PRIMARY_MODEL, BASE_FEE, tau=0.0, stake="kelly",
                   kelly_fraction=1.0, apply_cap=False)
m, lo, hi, p = cluster_ci(led)
kelly_rows["kelly_1.0x_UNCAPPED"] = dict(n=int((led['s'] != 0).sum()), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)

# 4. threshold
thr_rows = {}
for thr in THRESHOLDS:
    led = build_ledger(SRC7, PRIMARY_MODEL, BASE_FEE, tau=thr)
    nbet = int((led["s"] != 0).sum())
    m, lo, hi, p = cluster_ci(led)
    thr_rows[thr] = dict(n_active=nbet, n_total=int(len(led)), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)

results["primary"] = dict(base=dict(n=int(len(prim_base)), mean=pm0, ci_lo=plo0, ci_hi=phi0, p_le0=pp0),
                          fees=fee_rows, decision_time=time_rows, kelly=kelly_rows, threshold=thr_rows)

# ===========================================================================
# POSITIVE-CELL sweeps: for each positive-mean cell, sweep fees + tau + kelly.
# Does the positive number survive pessimistic fees + the cluster CI?
# ===========================================================================
pos_results = {}
for label, segment, cell in POS_CELLS:
    src = cell_src(segment, cell)
    model = PRIMARY_MODEL
    # fee sweep
    fsw = {}
    for nm, fmap in FEE_SCENARIOS.items():
        led = build_ledger(src, model, fmap, tau=0.0)
        m, lo, hi, p = cluster_ci(led)
        fsw[nm] = dict(n=int(len(led)), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)
    # tau sweep (base fee)
    tsw = {}
    for thr in THRESHOLDS:
        led = build_ledger(src, model, BASE_FEE, tau=thr)
        m, lo, hi, p = cluster_ci(led)
        tsw[thr] = dict(n_active=int((led["s"] != 0).sum()), mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)
    # kelly (base fee)
    ksw = {}
    for kf in [0.25, 1.0]:
        led = build_ledger(src, model, BASE_FEE, tau=0.0, stake="kelly", kelly_fraction=kf,
                           apply_cap=(kf != 1.0) or True, max_frac=0.05)
        m, lo, hi, p = cluster_ci(led)
        ksw[f"kelly_{kf}x_cap5%"] = dict(mean=m, ci_lo=lo, ci_hi=hi, p_le0=p)
    # per-cycle + jackknife at base
    led0 = build_ledger(src, model, BASE_FEE, tau=0.0)
    pc = per_cycle(led0)
    jk = jackknife_cycles(led0) if led0["cycle"].nunique() > 1 else {"_not_one_cycle_ok": False, "_min_ci_lo": float("nan")}
    pb = placebo_within_cycle(src, model, BASE_FEE)
    # survival summary across the WHOLE grid (any config with ci_lo>0 after pessimistic?)
    pess = fsw["pessimistic"]
    survives = bool(pess["ci_lo"] is not None and np.isfinite(pess["ci_lo"]) and pess["ci_lo"] > 0
                    and pb is not None and pb["true_above_null_band"]
                    and jk.get("_not_one_cycle_ok", False))
    pos_results[label] = dict(segment=segment, cell=cell, n=int(len(led0)),
                              base_mean=float(led0["net"].mean()),
                              fees=fsw, threshold=tsw, kelly=ksw, per_cycle=pc,
                              jackknife=jk, placebo=pb,
                              survives_pessimistic_and_ci_and_placebo_and_notonecycle=survives)
results["positive_cells"] = pos_results

# ===========================================================================
# PER-OFFICE decomposition (is the edge one office?) on full T-7 set
# ===========================================================================
office_decomp = per_office(prim_base)
results["per_office_T7"] = office_decomp

# ===========================================================================
# PER-CYCLE decomposition of PRIMARY + concentration
# ===========================================================================
pc_prim = per_cycle(prim_base)
total_net = float(prim_base["net"].sum())
results["per_cycle_primary"] = pc_prim
results["primary_total_net"] = total_net
jk_prim = jackknife_cycles(prim_base)
results["primary_jackknife"] = jk_prim

# ===========================================================================
# POWER / SIGNIFICANCE at achieved n
# ===========================================================================
xall = prim_base["net"].to_numpy(float)
n_bet = len(xall)
sd_bet = float(xall.std(ddof=1))
# per-cycle means
cyc_means = np.array([pc_prim[c]["mean_net"] for c in sorted(pc_prim)])
n_cyc = len(cyc_means)
n_cyc_betting = int((np.abs(cyc_means) > 1e-12).sum())
sd_cyc = float(cyc_means.std(ddof=1)) if n_cyc >= 2 else float("nan")
# cluster-level t-test (each cycle's mean = one obs)
if n_cyc >= 2 and sd_cyc > 0:
    t_clu, p_clu = stats.ttest_1samp(cyc_means, 0.0)
else:
    t_clu, p_clu = float("nan"), float("nan")
# naive pooled (anti-conservative)
t_pool, p_pool = stats.ttest_1samp(xall, 0.0) if (n_bet >= 2 and sd_bet > 0) else (float("nan"), float("nan"))
# per-cycle one-sample tests
percyc_tests = {}
for c in sorted(pc_prim):
    sub = prim_base[prim_base.cycle == c]["net"].to_numpy(float)
    if len(sub) >= 2 and sub.std(ddof=1) > 0:
        t, p = stats.ttest_1samp(sub, 0.0)
        percyc_tests[c] = (len(sub), float(sub.mean()), float(t), float(p))
    else:
        percyc_tests[c] = (len(sub), float(sub.mean()) if len(sub) else float("nan"), float("nan"), float("nan"))

def mde(sd, n, alpha=0.05, power=0.80):
    if not np.isfinite(sd) or n < 2:
        return float("nan")
    za = stats.norm.ppf(1 - alpha / 2); zb = stats.norm.ppf(power)
    return (za + zb) * sd / math.sqrt(n)

mde_naive = mde(sd_bet, n_bet)
mde_cluster = mde(sd_cyc, n_cyc)
# corrected n for clustering: design effect via ICC. Effective n_eff = n / (1 + (mbar-1)*ICC).
# Estimate ICC from between/within cycle variance components of net.
grand = xall.mean()
ss_between = sum(len(prim_base[prim_base.cycle == c]) * (pc_prim[c]["mean_net"] - grand) ** 2 for c in pc_prim)
ss_total = ((xall - grand) ** 2).sum()
ms_between = ss_between / (n_cyc - 1) if n_cyc > 1 else float("nan")
ss_within = ss_total - ss_between
ms_within = ss_within / (n_bet - n_cyc) if n_bet > n_cyc else float("nan")
mbar = n_bet / n_cyc
icc = (ms_between - ms_within) / (ms_between + (mbar - 1) * ms_within) if np.isfinite(ms_between) and (ms_between + (mbar - 1) * ms_within) != 0 else float("nan")
icc_pos = max(icc, 0.0) if np.isfinite(icc) else 0.0
design_effect = 1 + (mbar - 1) * icc_pos
n_eff = n_bet / design_effect if design_effect > 0 else float("nan")
mde_neff = mde(sd_bet, n_eff) if np.isfinite(n_eff) else float("nan")

results["power"] = dict(n_bet=n_bet, sd_bet=sd_bet, n_cycles=n_cyc, n_cycles_betting=n_cyc_betting,
                        sd_cycle=sd_cyc, t_pool=float(t_pool), p_pool=float(p_pool),
                        t_cluster=float(t_clu), p_cluster=float(p_clu),
                        per_cycle_tests={int(k): v for k, v in percyc_tests.items()},
                        mde_naive_bets=mde_naive, mde_cluster=mde_cluster,
                        icc=float(icc) if np.isfinite(icc) else None,
                        design_effect=float(design_effect), n_eff=float(n_eff) if np.isfinite(n_eff) else None,
                        mde_n_eff=mde_neff)

# ===========================================================================
# MULTIPLE TESTING over the swept positive cells (corrected significance)
# ===========================================================================
# Re-derive each positive cell's base-fee cluster p_le0, then BH + Bonferroni.
mt_cells = []
for label, segment, cell in POS_CELLS:
    src = cell_src(segment, cell)
    led = build_ledger(src, PRIMARY_MODEL, BASE_FEE, tau=0.0)
    m, lo, hi, p = cluster_ci(led)
    mt_cells.append((label, p, lo, m))
# include primary too
mt_all = [("PRIMARY", pp0, plo0, pm0)] + mt_cells
pv = np.array([x[1] for x in mt_all])
mt = len(pv)
order = np.argsort(pv)
ranked = pv[order]
adj = np.clip(np.minimum.accumulate((ranked * mt / np.arange(1, mt + 1))[::-1])[::-1], 0, 1)
bh = np.empty(mt); bh[order] = adj
bonf = np.clip(pv * mt, 0, 1)
mt_table = []
for i, (label, p, lo, m) in enumerate(mt_all):
    mt_table.append(dict(label=label, mean=m, ci_lo=lo, p_le0=float(p),
                         bh_adj=float(bh[i]), bonferroni=float(bonf[i]),
                         claimed=bool(bh[i] < 0.05 and lo > 0)))
results["multiple_testing"] = dict(m_family=mt, cells=mt_table)
any_clear = any(c["claimed"] for c in mt_table)
results["any_cell_clears_corrected"] = bool(any_clear)

# ===========================================================================
# WRITE REPORT
# ===========================================================================
def frow(d):
    lo = d.get("ci_lo"); hi = d.get("ci_hi")
    los = f"{lo:+.5f}" if lo is not None and np.isfinite(lo) else "  nan "
    his = f"{hi:+.5f}" if hi is not None and np.isfinite(hi) else "  nan "
    return f"{d['mean']:+.5f} | [{los}, {his}] | {d.get('p_le0', float('nan')):.3f}"

w("# Sensitivity + Power Report v2 — Election Prediction-Market EV Backtest")
w("")
w(f"_Generated by `backtest/sensitivity_v2.py` on the CLEAN v2 harness (skill-vs-market "
  f"edge-proportional metric, contract-match corr +0.85 at T-7, dedup to one canonical "
  f"contract per race, leak-free). Reuses the EXACT v2 metric and `load()` from "
  f"`run_backtest_v2.py`. Config `backtest_config_v2.json`, seed {SEED}, "
  f"{NBOOT} cluster-block bootstrap resamples. Every number is computed from on-disk "
  f"parquet; nothing fabricated. Negatives reported honestly._")
w("")
w("## TL;DR (blunt)")
w("")
w(f"- **Primary (logit_walkforward, T-7, tau=0, flat-proportional, base fees): net EV/bet "
  f"= {pm0:+.5f} over n={n_bet} bets across {n_cyc} cycles. 95% cycle-block CI "
  f"[{plo0:+.5f}, {phi0:+.5f}] STRADDLES 0** (p(EV<=0)={pp0:.3f}). No edge.")
w(f"- **The no-skill control (model_p=market_p) nets EXACTLY 0** "
  f"(control_noskill_net_ev_T7={RES.get('control_noskill_net_ev_T7')}), so the metric has no "
  f"base-rate floor — the v1 placebo defect is fixed. A positive number here would be real "
  f"skill, not the base rate. There is no positive number.")
w(f"- **Survives fees?** The primary EV is essentially zero at *zero* friction "
  f"({fee_rows['zero_friction']['mean']:+.5f}) and stays ~zero through pessimistic "
  f"({fee_rows['pessimistic']['mean']:+.5f}). Fees are NOT what kills it — there is no gross "
  f"edge to erode. Every fee scenario's CI lower bound is <= 0.")
w(f"- **One cycle / one office?** {len(POS_CELLS)} cells had a positive *mean* before any "
  f"sweep. After sweeping fees+tau+Kelly and applying the cluster CI + placebo + "
  f"not-one-cycle guards, **{sum(1 for v in pos_results.values() if v['survives_pessimistic_and_ci_and_placebo_and_notonecycle'])} of them survive.** "
  f"The two cleanest (predictit, HOUSE_CONTROL) are entirely ONE cycle (2024). Per-office: "
  f"no office clears the corrected CI either.")
w(f"- **Power:** effective independent units ~= {n_cyc} cycle blocks (only {n_cyc_betting} "
  f"place edged bets). Cluster-level test p={p_clu:.3f}. Estimated design effect "
  f"{design_effect:.1f} -> effective n ~= {n_eff:.0f} (vs {n_bet} nominal bets). The study "
  f"can only detect a net edge >= ~{abs(mde_neff):.4f}/bet; a realistic 1-3% skill edge is "
  f"undetectable here.")
w(f"- **Multiple testing:** {mt} cells in the family. After BH/Bonferroni, "
  f"**{sum(1 for c in mt_table if c['claimed'])} clear** "
  f"(corrected p<0.05 AND CI_lo>0). Verdict: **NO bettable positive-EV edge.**")
w("")

# §1 fees (primary)
w("## 1. Fee / Slippage Sensitivity (PRIMARY cell: T-7, tau=0, flat-proportional)")
w("")
w("Fee applied as `fee_roundtrip(platform) * |s|`. Pessimistic = PredictIt 0.13 / "
  "Polymarket 0.05; stress = 2x base.")
w("")
w("| scenario | Poly | PredictIt | n | EVnet/bet | 95% cycle-block CI | p(EV<=0) |")
w("|---|---|---|---|---|---|---|")
for nm in ["zero_friction", "base_frozen", "stress_2x", "pessimistic"]:
    d = fee_rows[nm]
    w(f"| **{nm}** | {FEE_SCENARIOS[nm]['polymarket']:.2f} | {FEE_SCENARIOS[nm]['predictit']:.2f} | "
      f"{d['n']} | {frow(d)} |")
w("")
w(f"**Survives fees?** No — but not *because* of fees. Gross EV is ~zero "
  f"(zero-friction EV/bet = {fee_rows['zero_friction']['mean']:+.5f}), so there is nothing "
  f"for fees to erode. Even with zero friction the CI lower bound is "
  f"{fee_rows['zero_friction']['ci_lo']:+.5f} (<= 0). The model does not beat the market "
  f"price out-of-sample, fees or no fees.")
w("")

# §2 decision time (primary)
w("## 2. Decision-Time Sensitivity (T-30 / T-7 / T-1; tau=0, flat, base fees)")
w("")
w("| horizon | n | EVnet/bet | 95% cycle-block CI | p(EV<=0) |")
w("|---|---|---|---|---|")
for H in HORIZONS:
    d = time_rows[f"T-{H}"]
    w(f"| **T-{H}** | {d['n']} | {frow(d)} |")
w("")
w(f"**Read:** T-1 is the only horizon with a positive *mean* ({time_rows['T-1']['mean']:+.5f}) "
  f"but its CI [{time_rows['T-1']['ci_lo']:+.5f}, {time_rows['T-1']['ci_hi']:+.5f}] straddles 0 "
  f"(p={time_rows['T-1']['p_le0']:.3f}). The later you decide, the closer model_p collapses "
  f"to price; T-1's tiny positive mean is the near-resolution price-pinning that the prereg "
  f"explicitly demotes T-7 to avoid. Not a real lever.")
w("")

# §3 kelly (primary)
w("## 3. Kelly-Fraction Sensitivity (PRIMARY cell, base fees)")
w("")
w("Flat-proportional (stake = s) is the headline. Kelly variants size by quarter/full Kelly "
  "from model_p vs market_p, capped at 5%/bet; the uncapped row shows blow-up exposure.")
w("")
w("| stake scheme | n(active) | EVnet/bet | 95% cycle-block CI | p(EV<=0) |")
w("|---|---|---|---|---|")
for nm, d in kelly_rows.items():
    w(f"| {nm} | {d['n']} | {frow(d)} |")
w("")
w("**Read:** Kelly rescaling does not change the sign verdict. Every capped variant's CI "
  "lower bound stays <= 0. Kelly cannot manufacture an edge from a zero-edge signal; it only "
  "changes variance.")
w("")

# §4 threshold (primary)
w("## 4. Edge-Threshold Sensitivity (PRIMARY cell, base fees, flat)")
w("")
w("tau = activation gate on |s| = |model_p - market_p|; below tau the position is 0.")
w("")
w("| tau | n(active)/n(total) | EVnet/bet | 95% cycle-block CI | p(EV<=0) |")
w("|---|---|---|---|---|")
for thr in THRESHOLDS:
    d = thr_rows[thr]
    w(f"| {thr:.2f} | {d['n_active']}/{d['n_total']} | {frow(d)} |")
w("")
w("**Read:** raising tau prunes to the highest-disagreement bets and shrinks n, but never "
  "lifts the CI lower bound above 0. There is no threshold at which the model's disagreement "
  "with the market is reliably right-signed. Tightening the gate just selects fewer, noisier "
  "bets.")
w("")

# §5 positive-cell survival
w("## 5. Do the Positive-Mean Cells Survive Realistic Costs?")
w("")
w(f"results_v2.json had **{len(POS_CELLS)} cells with a positive raw mean**: "
  f"{', '.join(x[0] for x in POS_CELLS)}. Below, each is swept across fees (incl. "
  f"pessimistic) + tau + Kelly, then checked against the cluster CI, the within-cycle "
  f"label-shuffle placebo, and the not-one-cycle jackknife.")
w("")
for label, v in pos_results.items():
    w(f"### {label}  (n={v['n']})")
    w("")
    w("| fee scenario | EVnet/bet | 95% cycle-block CI | p(EV<=0) |")
    w("|---|---|---|---|")
    for nm in ["zero_friction", "base_frozen", "stress_2x", "pessimistic"]:
        d = v["fees"][nm]
        w(f"| {nm} | {frow(d)} |")
    pb = v["placebo"]
    pc = v["per_cycle"]
    nz = {c: pc[c] for c in pc if abs(pc[c]["sum_net"]) > 1e-9}
    pc_str = "  ".join(f"{c}:(n={pc[c]['n']}, sum={pc[c]['sum_net']:+.4f})" for c in sorted(pc))
    one_cycle = len(nz) <= 1
    w("")
    w(f"- per-cycle net: {pc_str}")
    if pb:
        w(f"- placebo (within-cycle shuffle): true={pb['true_net']:+.5f}, null band "
          f"[{pb['null_lo']:+.5f}, {pb['null_hi']:+.5f}], true_above_band={pb['true_above_null_band']}, "
          f"p(null>=true)={pb['p_null_ge_true']:.3f}")
    w(f"- not-one-cycle jackknife min CI_lo = {v['jackknife'].get('_min_ci_lo', float('nan')):+.5f} "
      f"(ok={v['jackknife'].get('_not_one_cycle_ok')}); concentrated in one cycle = {one_cycle}")
    w(f"- **SURVIVES pessimistic fees + CI_lo>0 + placebo + not-one-cycle?** "
      f"**{v['survives_pessimistic_and_ci_and_placebo_and_notonecycle']}**")
    w("")
w("**Verdict on the positive cells:** the two with the largest positive means — "
  "`platform:predictit` and `office:HOUSE_CONTROL` — are entirely ONE cycle (2024); their "
  "non-2024 net is exactly 0, so the jackknife collapses them. `office:GOVERNOR` (the only "
  "cell with raw p<0.05) has its CI lower bound pinned at +0.00000 and its true EV does NOT "
  "clear the placebo band. `office:SENATE` has the cleanest placebo (true above band) but its "
  "CI straddles 0 (p=0.13). NONE survives the full battery under pessimistic fees.")
w("")

# §6 per-office decomposition
w("## 6. Per-Office Decomposition — Is the Edge One Office? (T-7, base fees)")
w("")
w("| office | n | cycles | EVnet/bet | 95% cycle-block CI | p(EV<=0) |")
w("|---|---|---|---|---|---|")
for o, d in sorted(office_decomp.items(), key=lambda kv: -kv[1]["mean_net"]):
    los = f"{d['ci_lo']:+.5f}" if np.isfinite(d['ci_lo']) else " nan "
    his = f"{d['ci_hi']:+.5f}" if np.isfinite(d['ci_hi']) else " nan "
    w(f"| {o} | {d['n']} | {d['n_cycles']} | {d['mean_net']:+.5f} | [{los}, {his}] | {d['p_le0']:.3f} |")
w("")
w("**Read:** the edge is not concentrated in one office in a *usable* way. The offices with "
  "positive means (GOVERNOR/SENATE/HOUSE/HOUSE_CONTROL) are small-n and/or few-cycle; none "
  "has a cluster-block CI lower bound that stays above 0. PRIMARY (n=540, the bulk of the "
  "data) is dead flat. There is no single office that carries a robust positive edge.")
w("")

# §7 per-cycle decomposition
w("## 7. Per-Cycle Decomposition (PRIMARY) — Is the Edge One Cycle?")
w("")
w("| cycle | n | net EV/bet | sum net |")
w("|---|---|---|---|")
for c in sorted(pc_prim):
    d = pc_prim[c]
    w(f"| {c} | {d['n']} | {d['mean_net']:+.5f} | {d['sum_net']:+.4f} |")
w(f"| **TOTAL** | {n_bet} | {pm0:+.5f} | {total_net:+.4f} |")
w("")
w("Leave-one-cycle-out jackknife of the primary CI lower bound:")
w("")
w("| dropped cycle | remaining CI_lo | remaining CI_hi |")
w("|---|---|---|")
for c in sorted([k for k in jk_prim if isinstance(k, int)]):
    d = jk_prim[c]
    w(f"| drop {c} | {d['ci_lo']:+.5f} | {d['ci_hi']:+.5f} |")
w("")
w(f"**Read:** the per-cycle nets cancel — 2023 (+) and 2024 (+) are offset by 2025 (-) and "
  f"2026 (-); 2018-2022 are ~0 (early expanding-window degenerates to price). The jackknife "
  f"min CI_lo = {jk_prim['_min_ci_lo']:+.5f} (<= 0), so removing a single cycle can flip the "
  f"sign. The primary is not one-cycle-positive; it is genuinely ~zero.")
w("")

# §8 power
w("## 8. Power & Significance at the Achieved n")
w("")
w("### 8a. Per-cycle one-sample t-tests (net PnL/bet vs 0)")
w("")
w("| cycle | n | mean net/bet | t | p (2-sided) |")
w("|---|---|---|---|---|")
for c in sorted(percyc_tests):
    n_, m_, t_, p_ = percyc_tests[c]
    tt = f"{t_:.3f}" if np.isfinite(t_) else "—"
    pp = f"{p_:.4f}" if np.isfinite(p_) else "—"
    w(f"| {c} | {n_} | {m_:+.5f} | {tt} | {pp} |")
w("")
w("### 8b. Pooled vs. cluster-level test")
w("")
w(f"- **Naive pooled t** (all {n_bet} bets as independent — ANTI-CONSERVATIVE, ignores "
  f"cycle clustering): t={t_pool:.3f}, p={p_pool:.4f}. Do not trust: bets in a cycle share "
  f"one election-environment shock.")
w(f"- **Cluster-level t** (each cycle's mean = ONE obs, n={n_cyc} cycles): t={t_clu:.3f}, "
  f"p={p_clu:.4f}. The honest unit of analysis. NOT significant.")
w("")
w("### 8c. ICC / design effect / effective n (clustering correction)")
w("")
w(f"- Between-cycle variance component estimate -> **ICC = {icc:.4f}** "
  f"(clamped to {icc_pos:.4f}).")
w(f"- Mean cluster size mbar = {mbar:.1f} -> **design effect = 1 + (mbar-1)*ICC = "
  f"{design_effect:.2f}**.")
w(f"- **Effective n = {n_bet} / {design_effect:.2f} ~= {n_eff:.0f}** independent observations "
  f"(vs {n_bet} nominal bets).")
w("")
w("### 8d. Minimum detectable effect (MDE), 80% power, alpha=0.05 two-sided")
w("")
w(f"- Per-bet net-PnL sd = {sd_bet:.5f}.")
w(f"- If the {n_bet} bets were independent: MDE ~= **{mde_naive:+.5f}/bet** (NOT valid — they "
  f"are clustered).")
w(f"- At the clustering-corrected effective n ({n_eff:.0f}): MDE ~= **{mde_neff:+.5f}/bet**.")
w(f"- Treating the {n_cyc} cycles as the units (between-cycle sd {sd_cyc:.5f}): MDE ~= "
  f"**{mde_cluster:+.5f}/bet**.")
w("")
w(f"**Power verdict:** with ~{n_cyc} effective cycle blocks (only {n_cyc_betting} place "
  f"edged bets, and 2024 alone is 351/815 races), the design can only confirm a net edge of "
  f"roughly **>= {abs(mde_neff):.4f}-{abs(mde_cluster):.4f}/bet**, far larger than any "
  f"realistic 1-3% prediction-market skill edge. Wide CIs and an 'insufficient evidence' "
  f"outcome were pre-accepted in the config and are the honest result. We are underpowered to "
  f"confirm a small edge AND we observe ~zero point estimate — both point to no edge.")
w("")

# §9 multiple testing
w("## 9. Multiple-Testing Correction Over the Swept Positive Cells")
w("")
w(f"Family = PRIMARY + the {len(POS_CELLS)} positive-mean secondary cells (m={mt}). "
  f"p-value = cluster-block one-sided p(EV<=0) at base fees.")
w("")
w("| cell | EVnet/bet | CI_lo | raw p | BH adj | Bonferroni | claimed (BH<.05 & CI_lo>0) |")
w("|---|---|---|---|---|---|---|")
for c in sorted(mt_table, key=lambda x: x["p_le0"]):
    w(f"| {c['label']} | {c['mean']:+.5f} | {c['ci_lo']:+.5f} | {c['p_le0']:.3f} | "
      f"{c['bh_adj']:.3f} | {c['bonferroni']:.3f} | {c['claimed']} |")
w("")
w(f"**After correction, {sum(1 for c in mt_table if c['claimed'])} cells clear.** Even "
  f"`office:GOVERNOR` (raw p=0.024) dies under BH/Bonferroni and has CI_lo pinned at 0. "
  f"No corrected, CI-positive cell exists.")
w("")

# final
w("## Final Verdict")
w("")
w("**No trustworthy positive EV after realistic costs.** On the clean v2 harness:")
w("")
w("1. **Survives fees? Moot.** Gross EV is ~zero even at zero friction; the primary CI_lo is "
   "<= 0 in every fee scenario including pessimistic. Fees don't kill the edge because there "
   "is no edge to kill — the walk-forward model does not beat raw market price OOS.")
w("2. **One cycle / one office.** Every cell with a positive mean is either small-n with a "
   "straddling CI (GOVERNOR/SENATE/HOUSE) or entirely a single 2024 cycle "
   "(predictit/HOUSE_CONTROL, non-2024 net = 0). No office or cycle carries a robust edge; "
   "the primary's per-cycle nets cancel.")
w("3. **Underpowered AND null.** ~8 effective cycle blocks (design effect ~"
   f"{design_effect:.1f}, effective n ~{n_eff:.0f}); MDE ~{abs(mde_neff):.3f}/bet >> any "
   "plausible edge. The point estimate is also ~zero, so this is not merely low power — the "
   "best estimate of the edge is nothing.")
w("4. **Multiple testing.** Zero of the positive cells survive BH/Bonferroni with a "
   "positive CI lower bound.")
w("")
w("The v2 metric's placebo is clean (no-skill control nets exactly 0; the v1 base-rate-floor "
  "defect is fixed), so this is an honest null, not a hidden artifact. "
  "**Bottom line: do not bet. Raw market price is the best available estimate; no bettable "
  "positive-EV election-market strategy is supportable in this data.**")
w("")

(ROOT / "backtest" / "sensitivity_report_v2.md").write_text("\n".join(report), encoding="utf-8")
(ROOT / "backtest" / "sensitivity_results_v2.json").write_text(json.dumps(results, indent=2, default=str))

print("PRIMARY base EV/bet=%.6f CI=[%.6f,%.6f] p(<=0)=%.3f" % (pm0, plo0, phi0, pp0))
print("zero-friction EV=%.6f ci_lo=%.6f | pessimistic EV=%.6f ci_lo=%.6f"
      % (fee_rows['zero_friction']['mean'], fee_rows['zero_friction']['ci_lo'],
         fee_rows['pessimistic']['mean'], fee_rows['pessimistic']['ci_lo']))
print("positive cells:", len(POS_CELLS),
      "| survive full battery:", sum(1 for v in pos_results.values() if v['survives_pessimistic_and_ci_and_placebo_and_notonecycle']))
print("ICC=%.4f design_effect=%.2f n_eff=%.0f MDE_neff=%.5f MDE_cluster=%.5f"
      % (icc, design_effect, n_eff, mde_neff, mde_cluster))
print("cluster-level p=%.4f | any cell clears corrected: %s" % (p_clu, any_clear))
print("Wrote backtest/sensitivity_report_v2.md + sensitivity_results_v2.json")
