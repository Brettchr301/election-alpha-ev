# Dartboard leaderboard (HARDENED gate) -- full re-score

split=discovery slippage=0.005 lag_min=1.0min placebo_panel=100 placebo_tape=50 BH_FDR=0.1 min_clusters=20

Gate: credible == BH-sig(cluster-robust t, FDR) AND NOT placebo_leak AND n_clusters>=20 AND CI_excludes_0.

NOTE: "credible" is two-sided (CI excludes 0). EVERY credible dart below has NEGATIVE EV = a credibly-confirmed LOSER, not a positive edge. NO dart is a credible POSITIVE edge.

| dart | intraday | n | clusters | net EV/trade | CI95 | CI!=0 | t | p_cr | BH sig | leak | leak_kind | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recalibration_kalshi | yes | 3 | 3 | +0.1017 | [+0.0450,+0.1750] | yes | +3.25 | 0.083 | no | True | panel_relabel | insufficient-power |
| pca_factor_reversion | no | 42 | 42 | +0.0963 | [-0.0206,+0.2134] | no | +1.62 | 0.112 | no | True | panel_relabel | placebo-leak |
| favorite_longshot_short | yes | 4 | 4 | +0.0825 | [+0.0350,+0.1425] | yes | +2.95 | 0.060 | no | True | panel_relabel | insufficient-power |
| favorite_longshot_kalshi | yes | 5 | 5 | +0.0690 | [+0.0250,+0.1250] | yes | +2.67 | 0.056 | no | True | panel_relabel | insufficient-power |
| lastmile_carry | no | 3 | 3 | +0.0235 | [+0.0085,+0.0355] | yes | +3.57 | 0.070 | no | False | panel_relabel | insufficient-power |
| daily_meanrev_placebo | no | 2418 | 508 | +0.0223 | [+0.0062,+0.0384] | yes | +2.68 | 0.008 | yes | True | panel_relabel | placebo-leak |
| lastmile_carry_kalshi | yes | 3 | 3 | +0.0083 | [+0.0050,+0.0150] | yes | +2.99 | 0.096 | no | True | panel_relabel | insufficient-power |
| naive_close_forecast | no | 91 | 91 | +0.0033 | [-0.0576,+0.0599] | no | +0.11 | 0.915 | no | False | panel_relabel | not-credible |
| onchain_ofi_pm_real | yes | 37 | 3 | -0.0038 | [-0.0048,-0.0026] | yes | -7.24 | 0.019 | yes | False | tape_relabel | insufficient-power |
| onchain_ofi_kalshi_maker | yes | 25798 | 4378 | -0.0127 | [-0.0209,-0.0047] | yes | -3.16 | 0.002 | yes | False | tape_relabel | credible |
| onchain_ofi_kalshi | yes | 25798 | 4378 | -0.0257 | [-0.0339,-0.0177] | yes | -6.38 | 0.000 | yes | False | tape_relabel | credible |
| favorite_longshot | no | 130 | 130 | -0.0547 | [-0.1103,-0.0010] | yes | -1.98 | 0.050 | no | True | panel_relabel | placebo-leak |
| recalibration_powerlogit | no | 116 | 116 | -0.0885 | [-0.1426,-0.0311] | yes | -3.09 | 0.002 | yes | True | panel_relabel | placebo-leak |
| onchain_ofi_maker | no | 1858 | 299 | -0.0929 | [-0.1448,-0.0431] | yes | -3.68 | 0.000 | yes | False | tape_relabel | credible |
| onchain_ofi | no | 1858 | 299 | -0.1108 | [-0.1627,-0.0608] | yes | -4.37 | 0.000 | yes | False | tape_relabel | credible |
| favorite_longshot_pm | yes | 0 | 0 | nan | [nan,nan] | no | nan | nan | no | None | none | no-trades |
| recalibration_pm | yes | 0 | 0 | nan | [nan,nan] | no | nan | nan | no | None | none | no-trades |