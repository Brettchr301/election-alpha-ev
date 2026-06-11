# SCREEN LEADERBOARD -- broad-screen aggregation
- Variant rows in screen_results/*.json: **801** (13 family files)
- Darts SCREENED (numeric net_ev, runnable): **746** (unrunnable/no-trades/insufficient-data excluded: 55)
- BH-FDR = 0.10 applied GLOBALLY on cluster-robust two-sided p. Raw-p reject threshold: 0.06178100534316185
- **BH-significant: 475** | **Credible-positive on discovery: 133**

Gate: credible = BH-significant AND NOT placebo_leak AND n_clusters>=20 AND ci_excludes_zero AND net_ev>0

## Verdict counts
- credible: 133
- leak: 388
- no-edge: 181
- insufficient-power: 1
- not-significant: 43

## Per class
| class | darts | BH-sig | credible | leak | no-edge | insuff-power | not-sig |
|---|---|---|---|---|---|---|---|
| ML-calibration | 36 | 9 | 0 | 15 | 21 | 0 | 0 |
| behavioral | 26 | 11 | 0 | 22 | 3 | 0 | 1 |
| calendar | 60 | 49 | 0 | 53 | 6 | 0 | 1 |
| carry | 105 | 97 | 4 | 101 | 0 | 0 | 0 |
| cross-domain | 148 | 129 | 116 | 21 | 4 | 0 | 7 |
| event-driven | 28 | 19 | 0 | 21 | 7 | 0 | 0 |
| factor-model | 26 | 10 | 0 | 5 | 11 | 0 | 10 |
| favorite-longshot | 59 | 32 | 11 | 22 | 14 | 1 | 11 |
| market-making | 43 | 25 | 0 | 3 | 40 | 0 | 0 |
| mean-reversion-momentum | 100 | 29 | 0 | 61 | 36 | 0 | 3 |
| microstructure | 25 | 21 | 0 | 11 | 11 | 0 | 3 |
| portfolio | 48 | 40 | 2 | 32 | 8 | 0 | 6 |
| stat-arb | 42 | 4 | 0 | 21 | 20 | 0 | 1 |

## SURVIVORS (credible on discovery -> holdout confirmation)
| name | class | net_ev | ci_lo | ci_hi | n_clusters | bh_q |
|---|---|---|---|---|---|---|
| Liquidity-tier transfer volume tier0/3 tau=0.05 | cross-domain | 0.1086 | 0.0587 | 0.1578 | 96 | 0.0001 |
| FLB transfer econ->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.05] | cross-domain | 0.0922 | 0.0655 | 0.1182 | 375 | 0.0000 |
| Liquidity-tier transfer volume tier0/5 tau=0.05 | cross-domain | 0.0918 | 0.0371 | 0.1436 | 64 | 0.0027 |
| FLB transfer econ->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.05] | cross-domain | 0.0868 | 0.0623 | 0.1108 | 382 | 0.0000 |
| FLB transfer econ->politics [platt include_interceptTrue tau=0.05] | cross-domain | 0.0858 | 0.0606 | 0.1116 | 376 | 0.0000 |
| Liquidity-tier transfer volume tier1/5 tau=0.05 | cross-domain | 0.0851 | 0.0432 | 0.1303 | 100 | 0.0004 |
| FLB transfer allnonpol->politics [platt include_interceptFalse tau=0.05] | cross-domain | 0.0844 | 0.0543 | 0.1131 | 250 | 0.0000 |
| FLB transfer weather->politics [platt include_interceptTrue tau=0.05] | cross-domain | 0.0831 | 0.0604 | 0.1059 | 408 | 0.0000 |
| FLB transfer weather->politics [platt include_interceptFalse tau=0.05] | cross-domain | 0.0831 | 0.0123 | 0.1371 | 69 | 0.0280 |
| Liquidity-tier transfer open_interest tier1/3 tau=0.03 | cross-domain | 0.0805 | 0.0089 | 0.1448 | 23 | 0.0452 |
| FLB transfer econ->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.05] | cross-domain | 0.0797 | 0.0535 | 0.1036 | 405 | 0.0000 |
| FLB247_theta_1.1_kalshi_politics | favorite-longshot | 0.0796 | 0.0507 | 0.1066 | 256 | 0.0000 |
| FLB transfer sports->politics [platt include_interceptFalse tau=0.05] | cross-domain | 0.0788 | 0.0528 | 0.1033 | 311 | 0.0000 |
| FLB238_short_0.1_0.2_kalshi | favorite-longshot | 0.0787 | 0.0575 | 0.0979 | 239 | 0.0000 |
| Liquidity-tier transfer volume tier3/5 tau=0.05 | cross-domain | 0.0782 | 0.0548 | 0.1022 | 273 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.05] | cross-domain | 0.0775 | 0.0503 | 0.1039 | 398 | 0.0000 |
| Liquidity-tier transfer open_interest tier4/5 tau=0.05 | cross-domain | 0.0761 | 0.0339 | 0.1179 | 142 | 0.0016 |
| FLB transfer econ->politics [isotonic def tau=0.05] | cross-domain | 0.0758 | 0.0573 | 0.0953 | 517 | 0.0000 |
| FLB transfer weather->politics [isotonic def tau=0.05] | cross-domain | 0.0752 | 0.0566 | 0.0946 | 520 | 0.0000 |
| Liquidity-tier transfer volume tier0/3 tau=0.03 | cross-domain | 0.0743 | 0.0421 | 0.1072 | 158 | 0.0000 |
| Liquidity-tier transfer volume tier0/5 tau=0.03 | cross-domain | 0.0720 | 0.0286 | 0.1134 | 92 | 0.0025 |
| FLB transfer econ->politics [platt include_interceptTrue tau=0.03] | cross-domain | 0.0707 | 0.0541 | 0.0887 | 545 | 0.0000 |
| FLB transfer econ->politics [platt include_interceptFalse tau=0.03] | cross-domain | 0.0697 | 0.0477 | 0.0912 | 392 | 0.0000 |
| FLB transfer weather->politics [platt include_interceptFalse tau=0.03] | cross-domain | 0.0685 | 0.0538 | 0.0833 | 549 | 0.0000 |
| Liquidity-tier transfer open_interest tier0/5 tau=0.05 | cross-domain | 0.0662 | 0.0439 | 0.0879 | 338 | 0.0000 |
| Liquidity-tier transfer volume tier1/5 tau=0.03 | cross-domain | 0.0660 | 0.0372 | 0.0958 | 144 | 0.0000 |
| FLB transfer allnonpol->politics [platt include_interceptFalse tau=0.03] | cross-domain | 0.0633 | 0.0489 | 0.0761 | 605 | 0.0000 |
| FLB transfer sports->politics [platt include_interceptFalse tau=0.03] | cross-domain | 0.0631 | 0.0490 | 0.0763 | 606 | 0.0000 |
| FLB transfer weather->politics [platt include_interceptTrue tau=0.03] | cross-domain | 0.0627 | 0.0488 | 0.0774 | 624 | 0.0000 |
| Liquidity-tier transfer open_interest tier0/3 tau=0.05 | cross-domain | 0.0604 | 0.0397 | 0.0817 | 369 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.03] | cross-domain | 0.0604 | 0.0450 | 0.0769 | 625 | 0.0000 |
| Liquidity-tier transfer volume tier2/3 tau=0.05 | cross-domain | 0.0597 | 0.0348 | 0.0851 | 370 | 0.0000 |
| carryAC_midfav_b0.80-0.90 | carry | 0.0594 | 0.0401 | 0.0781 | 603 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.03] | cross-domain | 0.0591 | 0.0443 | 0.0743 | 640 | 0.0000 |
| Multi-cycle self-transfer LOO eval=2022 tau=0.05 | cross-domain | 0.0589 | 0.0193 | 0.0954 | 295 | 0.0051 |
| FLB transfer weather->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.05] | cross-domain | 0.0589 | 0.0363 | 0.0820 | 445 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.03] | cross-domain | 0.0565 | 0.0421 | 0.0708 | 662 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.05] | cross-domain | 0.0563 | 0.0297 | 0.0836 | 412 | 0.0001 |
| FLB transfer econ->politics [platt include_interceptFalse tau=0.02] | cross-domain | 0.0560 | 0.0452 | 0.0663 | 706 | 0.0000 |
| FLB247_theta_1.2_kalshi_politics | favorite-longshot | 0.0558 | 0.0447 | 0.0667 | 707 | 0.0000 |
| FLB transfer econ->politics [platt include_interceptTrue tau=0.02] | cross-domain | 0.0543 | 0.0429 | 0.0665 | 716 | 0.0000 |
| FLB transfer weather->politics [platt include_interceptTrue tau=0.02] | cross-domain | 0.0543 | 0.0429 | 0.0665 | 716 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.05] | cross-domain | 0.0541 | 0.0335 | 0.0761 | 473 | 0.0000 |
| Liquidity-tier transfer volume tier3/5 tau=0.03 | cross-domain | 0.0526 | 0.0371 | 0.0674 | 368 | 0.0000 |
| FLB transfer allnonpol->politics [platt include_interceptTrue tau=0.05] | cross-domain | 0.0521 | 0.0337 | 0.0709 | 583 | 0.0000 |
| FLB transfer weather->politics [isotonic def tau=0.03] | cross-domain | 0.0508 | 0.0395 | 0.0620 | 780 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.05] | cross-domain | 0.0504 | 0.0331 | 0.0679 | 604 | 0.0000 |
| FLB transfer weather->politics [platt include_interceptFalse tau=0.02] | cross-domain | 0.0500 | 0.0401 | 0.0589 | 810 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.02] | cross-domain | 0.0500 | 0.0377 | 0.0626 | 739 | 0.0000 |
| FLB transfer allnonpol->politics [platt include_interceptFalse tau=0.02] | cross-domain | 0.0495 | 0.0401 | 0.0588 | 811 | 0.0000 |
| FLB transfer sports->politics [platt include_interceptFalse tau=0.02] | cross-domain | 0.0494 | 0.0399 | 0.0589 | 811 | 0.0000 |
| FLB247_theta_1.3_kalshi_politics | favorite-longshot | 0.0493 | 0.0397 | 0.0579 | 811 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.05] | cross-domain | 0.0492 | 0.0323 | 0.0664 | 610 | 0.0000 |
| FLB transfer allnonpol->politics [isotonic def tau=0.05] | cross-domain | 0.0488 | 0.0318 | 0.0660 | 608 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.05] | cross-domain | 0.0488 | 0.0320 | 0.0658 | 613 | 0.0000 |
| FLB transfer econ->politics [isotonic def tau=0.03] | cross-domain | 0.0484 | 0.0378 | 0.0594 | 780 | 0.0000 |
| Liquidity-tier transfer open_interest tier0/5 tau=0.03 | cross-domain | 0.0483 | 0.0356 | 0.0610 | 461 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.03] | cross-domain | 0.0472 | 0.0347 | 0.0603 | 696 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.02] | cross-domain | 0.0465 | 0.0358 | 0.0575 | 813 | 0.0000 |
| Liquidity-tier transfer open_interest tier0/3 tau=0.03 | cross-domain | 0.0456 | 0.0325 | 0.0583 | 515 | 0.0000 |
| Liquidity-tier transfer open_interest tier2/3 tau=0.05 | cross-domain | 0.0446 | 0.0085 | 0.0827 | 183 | 0.0338 |
| Multi-cycle self-transfer LOO eval=2022 tau=0.03 | cross-domain | 0.0440 | 0.0284 | 0.0594 | 442 | 0.0000 |
| FLB transfer weather->politics [isotonic def tau=0.02] | cross-domain | 0.0429 | 0.0343 | 0.0518 | 894 | 0.0000 |
| FLB237_short_0.05_0.1_kalshi | favorite-longshot | 0.0429 | 0.0361 | 0.0480 | 402 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.02] | cross-domain | 0.0427 | 0.0330 | 0.0527 | 831 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.03] | cross-domain | 0.0426 | 0.0293 | 0.0565 | 731 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.03] | cross-domain | 0.0424 | 0.0305 | 0.0548 | 722 | 0.0000 |
| FLB230_global_debias_kalshi_politics | favorite-longshot | 0.0418 | 0.0339 | 0.0495 | 954 | 0.0000 |
| FLB251_kalshi_fee_debias | favorite-longshot | 0.0418 | 0.0339 | 0.0495 | 954 | 0.0000 |
| Liquidity-tier transfer volume tier2/5 tau=0.05 | cross-domain | 0.0413 | 0.0150 | 0.0687 | 208 | 0.0068 |
| FLB transfer econ->politics [isotonic def tau=0.02] | cross-domain | 0.0411 | 0.0326 | 0.0499 | 888 | 0.0000 |
| FLB247_theta_1.4_kalshi_politics | favorite-longshot | 0.0407 | 0.0331 | 0.0479 | 952 | 0.0000 |
| Liquidity-tier transfer volume tier2/3 tau=0.03 | cross-domain | 0.0401 | 0.0256 | 0.0541 | 547 | 0.0000 |
| FLB transfer sports->politics [isotonic def tau=0.05] | cross-domain | 0.0399 | 0.0252 | 0.0552 | 691 | 0.0000 |
| FLB transfer sports->politics [platt include_interceptTrue tau=0.05] | cross-domain | 0.0399 | 0.0252 | 0.0552 | 691 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.03] | cross-domain | 0.0397 | 0.0277 | 0.0530 | 691 | 0.0000 |
| Multi-cycle self-transfer LOO eval=2018 tau=0.03 | cross-domain | 0.0386 | 0.0143 | 0.0652 | 430 | 0.0072 |
| FLB transfer allnonpol->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.03] | cross-domain | 0.0379 | 0.0261 | 0.0507 | 781 | 0.0000 |
| FLB transfer crypto->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.03] | cross-domain | 0.0376 | 0.0244 | 0.0507 | 711 | 0.0000 |
| FLB transfer crypto->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.03] | cross-domain | 0.0374 | 0.0249 | 0.0503 | 703 | 0.0000 |
| FLB transfer crypto->politics [isotonic def tau=0.05] | cross-domain | 0.0372 | 0.0243 | 0.0504 | 684 | 0.0000 |
| FLB transfer crypto->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.03] | cross-domain | 0.0371 | 0.0242 | 0.0496 | 712 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.02] | cross-domain | 0.0365 | 0.0271 | 0.0469 | 869 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.02] | cross-domain | 0.0364 | 0.0269 | 0.0461 | 864 | 0.0000 |
| FLB transfer allnonpol->politics [isotonic def tau=0.03] | cross-domain | 0.0362 | 0.0254 | 0.0470 | 821 | 0.0000 |
| FLB transfer allnonpol->politics [platt include_interceptTrue tau=0.03] | cross-domain | 0.0362 | 0.0254 | 0.0470 | 821 | 0.0000 |
| Liquidity-tier transfer volume tier1/3 tau=0.05 | cross-domain | 0.0361 | 0.0151 | 0.0560 | 291 | 0.0016 |
| B529_cpt_skew_fade_kalshi | favorite-longshot | 0.0359 | 0.0300 | 0.0414 | 910 | 0.0000 |
| Liquidity-tier transfer volume tier2/5 tau=0.03 | cross-domain | 0.0358 | 0.0156 | 0.0566 | 273 | 0.0013 |
| FLB transfer allnonpol->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.02] | cross-domain | 0.0351 | 0.0248 | 0.0468 | 849 | 0.0000 |
| FLB transfer crypto->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.02] | cross-domain | 0.0349 | 0.0240 | 0.0460 | 778 | 0.0000 |
| FLB235_fav_0.9_0.95_kalshi | favorite-longshot | 0.0341 | 0.0023 | 0.0572 | 113 | 0.0304 |
| FLB transfer crypto->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.02] | cross-domain | 0.0341 | 0.0234 | 0.0444 | 784 | 0.0000 |
| FLB transfer sports->politics [isotonic def tau=0.03] | cross-domain | 0.0341 | 0.0240 | 0.0445 | 857 | 0.0000 |
| FLB transfer econ->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.02] | cross-domain | 0.0338 | 0.0247 | 0.0432 | 900 | 0.0000 |
| calibgap_th1.31_band0.05_k7 | portfolio | 0.0334 | 0.0130 | 0.0525 | 531 | 0.0029 |
| Liquidity-tier transfer open_interest tier4/5 tau=0.03 | cross-domain | 0.0333 | 0.0088 | 0.0609 | 228 | 0.0216 |
| Liquidity-tier transfer volume tier1/3 tau=0.03 | cross-domain | 0.0328 | 0.0175 | 0.0477 | 373 | 0.0001 |
| FLB transfer sports->politics [platt include_interceptTrue tau=0.03] | cross-domain | 0.0327 | 0.0222 | 0.0431 | 859 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.03] | cross-domain | 0.0326 | 0.0222 | 0.0430 | 859 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.03] | cross-domain | 0.0326 | 0.0222 | 0.0430 | 859 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.03] | cross-domain | 0.0326 | 0.0222 | 0.0430 | 859 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.03] | cross-domain | 0.0326 | 0.0222 | 0.0430 | 859 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.03] | cross-domain | 0.0326 | 0.0222 | 0.0430 | 859 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.03] | cross-domain | 0.0326 | 0.0222 | 0.0430 | 859 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.03] | cross-domain | 0.0326 | 0.0222 | 0.0430 | 859 | 0.0000 |
| calibgap_th1.31_band0.05_k3 | portfolio | 0.0324 | 0.0085 | 0.0539 | 479 | 0.0083 |
| FLB transfer weather->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.02] | cross-domain | 0.0324 | 0.0227 | 0.0419 | 827 | 0.0000 |
| FLB transfer crypto->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.02] | cross-domain | 0.0323 | 0.0214 | 0.0435 | 773 | 0.0000 |
| FLB574_xdomain_sports2politics_platt | favorite-longshot | 0.0322 | 0.0231 | 0.0414 | 928 | 0.0000 |
| FLB transfer allnonpol->politics [isotonic def tau=0.02] | cross-domain | 0.0322 | 0.0236 | 0.0417 | 928 | 0.0000 |
| FLB transfer crypto->politics [isotonic def tau=0.03] | cross-domain | 0.0310 | 0.0216 | 0.0408 | 852 | 0.0000 |
| FLB transfer sports->politics [isotonic def tau=0.02] | cross-domain | 0.0306 | 0.0217 | 0.0393 | 958 | 0.0000 |
| FLB transfer weather->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.02] | cross-domain | 0.0295 | 0.0182 | 0.0412 | 833 | 0.0000 |
| FLB transfer allnonpol->politics [platt include_interceptTrue tau=0.02] | cross-domain | 0.0295 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer sports->politics [platt include_interceptTrue tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets10_prior_strength5.0 tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer sports->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets20_prior_strength5.0 tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets20_prior_strength25.0 tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer allnonpol->politics [beta_binom n_buckets40_prior_strength1.0 tau=0.02] | cross-domain | 0.0294 | 0.0203 | 0.0383 | 958 | 0.0000 |
| FLB transfer crypto->politics [isotonic def tau=0.02] | cross-domain | 0.0287 | 0.0207 | 0.0359 | 955 | 0.0000 |
| Liquidity-tier transfer open_interest tier2/3 tau=0.03 | cross-domain | 0.0261 | 0.0035 | 0.0504 | 273 | 0.0489 |
| Multi-cycle self-transfer LOO eval=2020 tau=0.03 | cross-domain | 0.0244 | 0.0025 | 0.0444 | 622 | 0.0426 |
| Down-ballot N-expansion -> in_universe tau=0.05 | cross-domain | 0.0234 | 0.0042 | 0.0422 | 624 | 0.0330 |
| Liquidity-tier transfer volume tier4/5 tau=0.03 | cross-domain | 0.0200 | 0.0004 | 0.0406 | 338 | 0.0832 |
| carryAC_fav_politics | carry | 0.0180 | 0.0051 | 0.0263 | 149 | 0.0036 |
| Down-ballot N-expansion -> headline tau=0.03 | cross-domain | 0.0174 | 0.0020 | 0.0327 | 1075 | 0.0484 |
| Down-ballot N-expansion -> in_universe tau=0.03 | cross-domain | 0.0163 | 0.0019 | 0.0297 | 852 | 0.0436 |
| carryAC_fav_b0.9-0.985 | carry | 0.0142 | 0.0098 | 0.0181 | 1732 | 0.0000 |
| carryAC_fav_b0.93-0.99 | carry | 0.0064 | 0.0035 | 0.0090 | 1949 | 0.0000 |

## Top 40 by net EV (full leaderboard in .json)
| rank | name | class | net_ev | ci_lo | ci_hi | n_clu | p_2s | bh_q | leak | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | allcat_round_anchor_fade | behavioral | 0.1317 | 0.0965 | 0.1699 | 511 | 0.0000 | 0.0000 | True | leak |
| 2 | Liquidity-tier transfer open_interest  | cross-domain | 0.1167 | -0.0023 | 0.2278 | 15 | 0.0659 | 0.1031 | True | leak |
| 3 | Liquidity-tier transfer volume tier0/3 | cross-domain | 0.1086 | 0.0587 | 0.1578 | 96 | 0.0000 | 0.0001 | False | credible |
| 4 | drift_exhaustion_reversal_S6_M0.08 | mean-reversion-momentum | 0.0999 | -0.0701 | 0.2822 | 24 | 0.2806 | 0.3660 | True | leak |
| 5 | statarb_473 | stat-arb | 0.0947 | -0.2920 | 0.4420 | 7 | 0.6293 | 0.7016 | True | leak |
| 6 | FLB transfer econ->politics [beta_bino | cross-domain | 0.0922 | 0.0655 | 0.1182 | 375 | 0.0000 | 0.0000 | False | credible |
| 7 | Liquidity-tier transfer volume tier0/5 | cross-domain | 0.0918 | 0.0371 | 0.1436 | 64 | 0.0012 | 0.0027 | False | credible |
| 8 | FLB transfer econ->politics [beta_bino | cross-domain | 0.0868 | 0.0623 | 0.1108 | 382 | 0.0000 | 0.0000 | False | credible |
| 9 | FLB transfer econ->politics [platt inc | cross-domain | 0.0858 | 0.0606 | 0.1116 | 376 | 0.0000 | 0.0000 | False | credible |
| 10 | Liquidity-tier transfer volume tier1/5 | cross-domain | 0.0851 | 0.0432 | 0.1303 | 100 | 0.0001 | 0.0004 | False | credible |
| 11 | FLB transfer allnonpol->politics [plat | cross-domain | 0.0844 | 0.0543 | 0.1131 | 250 | 0.0000 | 0.0000 | False | credible |
| 12 | FLB transfer weather->politics [platt  | cross-domain | 0.0831 | 0.0604 | 0.1059 | 408 | 0.0000 | 0.0000 | False | credible |
| 13 | FLB transfer weather->politics [platt  | cross-domain | 0.0831 | 0.0123 | 0.1371 | 69 | 0.0153 | 0.0280 | False | credible |
| 14 | Liquidity-tier transfer open_interest  | cross-domain | 0.0805 | 0.0089 | 0.1448 | 23 | 0.0264 | 0.0452 | False | credible |
| 15 | FLB transfer econ->politics [beta_bino | cross-domain | 0.0797 | 0.0535 | 0.1036 | 405 | 0.0000 | 0.0000 | False | credible |
| 16 | FLB247_theta_1.1_kalshi_politics | favorite-longshot | 0.0796 | 0.0507 | 0.1066 | 256 | 0.0000 | 0.0000 | False | credible |
| 17 | FLB transfer sports->politics [platt i | cross-domain | 0.0788 | 0.0528 | 0.1033 | 311 | 0.0000 | 0.0000 | False | credible |
| 18 | FLB238_short_0.1_0.2_kalshi | favorite-longshot | 0.0787 | 0.0575 | 0.0979 | 239 | 0.0000 | 0.0000 | False | credible |
| 19 | Liquidity-tier transfer volume tier3/5 | cross-domain | 0.0782 | 0.0548 | 0.1022 | 273 | 0.0000 | 0.0000 | False | credible |
| 20 | statarb_472 | stat-arb | 0.0780 | -0.0660 | 0.2277 | 21 | 0.3170 | 0.4042 | True | leak |
| 21 | FLB transfer econ->politics [beta_bino | cross-domain | 0.0775 | 0.0503 | 0.1039 | 398 | 0.0000 | 0.0000 | False | credible |
| 22 | drift_exhaustion_reversal_S4_M0.08 | mean-reversion-momentum | 0.0771 | 0.0021 | 0.1525 | 116 | 0.0492 | 0.0796 | True | leak |
| 23 | Liquidity-tier transfer open_interest  | cross-domain | 0.0761 | 0.0339 | 0.1179 | 142 | 0.0007 | 0.0016 | False | credible |
| 24 | FLB transfer econ->politics [isotonic  | cross-domain | 0.0758 | 0.0573 | 0.0953 | 517 | 0.0000 | 0.0000 | False | credible |
| 25 | FLB272_placebo_band_kalshi | favorite-longshot | 0.0754 | -0.0916 | 0.2281 | 46 | 0.3621 | 0.4495 | True | leak |
| 26 | FLB transfer weather->politics [isoton | cross-domain | 0.0752 | 0.0566 | 0.0946 | 520 | 0.0000 | 0.0000 | False | credible |
| 27 | Liquidity-tier transfer volume tier0/3 | cross-domain | 0.0743 | 0.0421 | 0.1072 | 158 | 0.0000 | 0.0000 | False | credible |
| 28 | Liquidity-tier transfer volume tier0/5 | cross-domain | 0.0720 | 0.0286 | 0.1134 | 92 | 0.0011 | 0.0025 | False | credible |
| 29 | FLB transfer econ->politics [platt inc | cross-domain | 0.0707 | 0.0541 | 0.0887 | 545 | 0.0000 | 0.0000 | False | credible |
| 30 | FLB transfer econ->politics [platt inc | cross-domain | 0.0697 | 0.0477 | 0.0912 | 392 | 0.0000 | 0.0000 | False | credible |
| 31 | FLB transfer weather->politics [platt  | cross-domain | 0.0685 | 0.0538 | 0.0833 | 549 | 0.0000 | 0.0000 | False | credible |
| 32 | Liquidity-tier transfer open_interest  | cross-domain | 0.0662 | 0.0439 | 0.0879 | 338 | 0.0000 | 0.0000 | False | credible |
| 33 | Liquidity-tier transfer volume tier1/5 | cross-domain | 0.0660 | 0.0372 | 0.0958 | 144 | 0.0000 | 0.0000 | False | credible |
| 34 | FLB transfer allnonpol->politics [plat | cross-domain | 0.0633 | 0.0489 | 0.0761 | 605 | 0.0000 | 0.0000 | False | credible |
| 35 | FLB transfer sports->politics [platt i | cross-domain | 0.0631 | 0.0490 | 0.0763 | 606 | 0.0000 | 0.0000 | False | credible |
| 36 | statarb_471 | stat-arb | 0.0630 | -0.0881 | 0.2222 | 20 | 0.4418 | 0.5265 | True | leak |
| 37 | FLB transfer weather->politics [platt  | cross-domain | 0.0627 | 0.0488 | 0.0774 | 624 | 0.0000 | 0.0000 | False | credible |
| 38 | Liquidity-tier transfer open_interest  | cross-domain | 0.0604 | 0.0397 | 0.0817 | 369 | 0.0000 | 0.0000 | False | credible |
| 39 | FLB transfer econ->politics [beta_bino | cross-domain | 0.0604 | 0.0450 | 0.0769 | 625 | 0.0000 | 0.0000 | False | credible |
| 40 | Liquidity-tier transfer volume tier2/3 | cross-domain | 0.0597 | 0.0348 | 0.0851 | 370 | 0.0000 | 0.0000 | False | credible |
