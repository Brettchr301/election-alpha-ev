# Dartboard leaderboard (discovery)

slippage=0.005 lag_min=1.0min placebo_perm=100 BH_FDR=0.1 min_clusters=20

Gate: credible == BH-significant(cluster-robust t, FDR) AND NOT placebo_leak AND n_clusters>=20 AND CI_excludes_0

Split clusters: {'discovery': 706, 'holdout': 234}

| rank | dart | n | clusters | net EV/trade | cluster-robust CI95 | CI!=0 | t | p_cr | BH q | BH sig | placebo mean | leak? | verdict | credible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | lastmile_carry | 3 | 3 | +0.0235 | [+0.0085, +0.0355] | yes | +3.57 | 0.070 | 0.084 | yes | -0.4161 | ok | insufficient-power | no |
| 2 | daily_meanrev_placebo | 2418 | 508 | +0.0223 | [+0.0062, +0.0384] | yes | +2.68 | 0.008 | 0.015 | yes | +0.0869 | LEAK | placebo-leak | no |
| 3 | naive_close_forecast | 91 | 91 | +0.0033 | [-0.0576, +0.0599] | no | +0.11 | 0.915 | 0.915 | no | -0.6000 | ok | not-credible | no |
| 4 | favorite_longshot | 130 | 130 | -0.0547 | [-0.1103, -0.0010] | yes | -1.98 | 0.050 | 0.075 | yes | -0.2813 | LEAK | placebo-leak | no |
| 5 | recalibration_powerlogit | 116 | 116 | -0.0885 | [-0.1426, -0.0311] | yes | -3.09 | 0.002 | 0.007 | yes | -0.1624 | LEAK | placebo-leak | no |
| 6 | onchain_ofi | 1858 | 299 | -0.1108 | [-0.1627, -0.0608] | yes | -4.37 | 0.000 | 0.000 | yes | -0.1132 | LEAK | placebo-leak | no |

_**Credible** requires ALL of: (1) BH-significant on the CLUSTER-ROBUST t-test (t = EV/cluster_se, df = n_clusters-1, two-sided p, Benjamini-Hochberg across all darts at the run's FDR); (2) the placebo is NOT flagged as a leak (the dart's EV COLLAPSES under outcome relabeling); (3) n_clusters >= min_clusters (power guard); (4) the cluster-robust 95% CI excludes 0. The placebo is a LEAK VETO only -- it is NEVER positive evidence (the old P(null>=true) one-sided p rewarded CALIBRATION, not EDGE, and is reported for transparency only). 'leak?'=LEAK means the dart kept >=half its EV (or stayed within ~1 cluster_se of it) under random labels -> harness/decision leak. Sanity: naive_close_forecast and daily_meanrev_placebo MUST read NOT credible._
