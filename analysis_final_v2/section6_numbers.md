# Section 6 numbers (review items 2-6, 9)

*Evaluation only, regenerated from result files by `analysis/section6/section6_numbers.py`. Reference values come from the concept log (copy of Oct 30, `paper-drafts/concept-log.md`, since this laptop has no authoritative copy) and contributions v0.4. FLAG: absolute difference above .005, or any count difference. Log values are compared as printed, so a flag on a 1- or 2-decimal value may only be rounding. p-values are raw and descriptive.*

## Flagged differences

122 of 196 compared values are flagged.

```
section                                                item  regenerated     ref    diff
      A                         δ 0.5 per-class q.01 signal        0.553   0.560  -0.007
      A                          δ 0.5 per-class q.01 noise        2.050   1.900   0.150
      A                          δ 0.5 global q.05 smallest        0.139   0.160  -0.021
      A                            δ 0.5 global q.05 signal        0.553   0.570  -0.017
      A                             δ 0.5 global q.05 noise        1.933   1.900   0.033
      A                      δ 0.75 per-class q.01 smallest        0.426   0.400   0.026
      A                         δ 0.75 per-class q.01 noise        2.750   3.400  -0.650
      A                         δ 0.75 global q.05 smallest        0.456   0.430   0.026
      A                            δ 0.75 global q.05 noise        3.222   3.400  -0.178
      A                         δ 1 per-class q.01 smallest        0.720   0.690   0.030
      A                           δ 1 per-class q.01 signal        0.891   0.880   0.011
      A                            δ 1 per-class q.01 noise        3.972   4.100  -0.128
      A                              δ 1 global q.05 signal        0.898   0.890   0.008
      A                               δ 1 global q.05 noise        4.278   5.200  -0.922
      A                        K=10 per-class q.01 smallest        0.478   0.450   0.028
      A                           K=10 global q.05 smallest        0.448   0.420   0.028
      A                           K=10 per-class q.01 noise        5.361   5.300   0.061
      A                              K=10 global q.05 noise        5.333   5.300   0.033
      A          same q 0.01: per-class minus global, noise        1.231   1.200   0.031
      A          same q 0.05: per-class minus global, noise        2.620   2.700  -0.080
      A           same q 0.2: per-class minus global, noise        9.394  10.200  -0.806
      A                          IR 200 q.05 prior smallest        0.412   0.400   0.012
      B                           q 0.01 per-class smallest        0.036   0.045  -0.009
      B                             q 0.01 noise difference        1.098   1.000   0.098
      B                  q 0.01 per-class smallest, no flip        0.430   0.410   0.020
      B                     q 0.01 per-class smallest, flip        0.036   0.050  -0.014
      B                           q 0.05 per-class smallest        0.072   0.078  -0.006
      B                             q 0.05 noise difference        2.420   2.600  -0.180
      B                            q 0.2 per-class smallest        0.186   0.195  -0.009
      B                               q 0.2 global smallest        0.083   0.091  -0.008
      B                             q 0.2 signal difference        0.050   0.040   0.010
      B                              q 0.2 noise difference        8.933   8.900   0.033
      B                   q 0.2 per-class smallest, no flip        0.624   0.630  -0.006
      B                      q 0.2 per-class smallest, flip        0.186   0.200  -0.014
      B                        K=10 q.20 per-class smallest        0.204   0.190   0.014
      B                         signal drop, highest over q        0.073   0.080  -0.007
      C                            main, all methods: noise        0.586   0.320   0.266
      C                       sign-flip, all methods: noise        0.609   0.440   0.169
      C                              main, per-class: noise        1.756   1.450   0.306
      C                      sign-flip, per-class: smallest        0.010  -0.003   0.013
      C                         sign-flip, per-class: noise        1.860   1.420   0.440
      C                         main q 0.01 mean difference        0.010  -0.010   0.020
      C                                  main q 0.01 higher       41.000  26.000  15.000
      C                                   main q 0.01 lower       29.000  38.000  -9.000
      C                                    main q 0.01 tied      290.000 296.000  -6.000
      C                         main q 0.05 mean difference        0.004  -0.029   0.033
      C                                  main q 0.05 higher       46.000  28.000  18.000
      C                                   main q 0.05 lower       40.000  56.000 -16.000
      C                                    main q 0.05 tied      274.000 276.000  -2.000
      C                          main q 0.2 mean difference        0.014   0.001   0.013
      C                                   main q 0.2 higher       57.000  52.000   5.000
      C                                    main q 0.2 lower       46.000  50.000  -4.000
      C                                     main q 0.2 tied      257.000 258.000  -1.000
      C                            main K 3 mean difference        0.018  -0.024   0.042
      C                            main K 6 mean difference        0.005  -0.018   0.023
      C                     sign-flip q .20 mean difference        0.013   0.026  -0.013
      C                 sign-flip q .20 K 6 mean difference       -0.000   0.050  -0.050
      C                          sign-flip q .20 K 6 higher       21.000  30.000  -9.000
      C                           sign-flip q .20 K 6 lower       22.000  14.000   8.000
      C                sign-flip q .20 K 10 mean difference        0.036   0.047  -0.011
      C                         sign-flip q .20 K 10 higher       32.000  31.000   1.000
      C                          sign-flip q .20 K 10 lower       19.000  15.000   4.000
      D                           q .05, noise 20: mean FDP        0.037   0.046  -0.009
      D     q .05, noise 200: configurations above q + 2 SE       28.000  29.000  -1.000
      E                              global q 0.01 contrast        0.461   0.454   0.007
      E                                   global q 0.01 raw        0.244   0.233   0.011
      E                           per-class q 0.01 contrast        0.498   0.474   0.024
      E                                per-class q 0.01 raw        0.319   0.338  -0.019
      E global q 0.01 matched-noise gain, interpolated only        0.160   0.170  -0.010
      E                                   global q 0.05 raw        0.283   0.274   0.009
      E                           per-class q 0.05 contrast        0.581   0.548   0.033
      E                                per-class q 0.05 raw        0.378   0.389  -0.011
      E                    global q 0.05 matched-noise gain        0.190   0.200  -0.010
      E global q 0.05 matched-noise gain, interpolated only        0.186   0.200  -0.014
      E                               global q 0.2 contrast        0.608   0.602   0.006
      E                                    global q 0.2 raw        0.393   0.378   0.015
      E                                 per-class q 0.2 raw        0.492   0.486   0.006
      E                     global q 0.2 matched-noise gain        0.248   0.270  -0.022
      E  global q 0.2 matched-noise gain, interpolated only        0.222   0.240  -0.018
      E              global, contrast higher: lowest over q      179.000 175.000   4.000
      E             global, contrast higher: highest over q      188.000 182.000   6.000
      E               global, contrast lower: lowest over q        6.000   2.000   4.000
      E              global, contrast lower: highest over q       16.000   8.000   8.000
      E          global mean own recall difference: highest        0.095   0.090   0.005
      E                     global noise difference: lowest        0.850   1.000  -0.150
      E                    global noise difference: highest        1.592   1.900  -0.308
      E                              matched size q .05 raw        0.368   0.360   0.008
      E                                   raw fallback rate        0.247   0.240   0.007
      F                                      xgb Wilcoxon p        0.804   0.950  -0.146
      F                                       rf Wilcoxon p        0.542   0.450   0.092
      F                                       lr Wilcoxon p        0.489   0.430   0.059
      F                                      median Jaccard        0.872   0.880  -0.008
      F                                          Nogueira p        0.073   0.083  -0.010
      G                                      anova smallest        0.509   0.515  -0.006
      G                                         anova noise        1.583   1.650  -0.067
      G                     CS-SVF higher than anova, cells       52.000  53.000  -1.000
      G                      CS-SVF lower than anova, cells       60.000  58.000   2.000
      G                                  shap_topk smallest        0.409   0.395   0.014
      G                                     shap_topk noise        2.992   3.100  -0.108
      G                 CS-SVF higher than shap_topk, cells      119.000 132.000 -13.000
      G                  CS-SVF lower than shap_topk, cells       38.000  36.000   2.000
      G                                       gain smallest        0.444   0.438   0.006
      G                                          gain noise        6.906   7.260  -0.354
      G                      CS-SVF higher than gain, cells      124.000 127.000  -3.000
      G                       CS-SVF lower than gain, cells       76.000  74.000   2.000
      G                                          mrmr noise        4.131   4.330  -0.199
      G                      CS-SVF higher than mrmr, cells      181.000 185.000  -4.000
      G                       CS-SVF lower than mrmr, cells       24.000  29.000  -5.000
      G                                     mean size q .05       18.792  18.900  -0.108
      G                                 cs_svf_global noise        1.806   1.940  -0.134
      G                      cs_svf_global recall, noise 20        0.548   0.540   0.008
      G                     cs_svf_global recall, noise 200        0.461   0.470  -0.009
      G                          shap_topk recall, noise 20        0.478   0.460   0.018
      G                         shap_topk recall, noise 200        0.341   0.330   0.011
      G                               gain recall, noise 20        0.548   0.540   0.008
      G                               Boruta own-size noise        0.944   0.950  -0.006
      G                                Boruta own-size size       15.072  15.100  -0.028
      G                     inner-CV rankers' noise: lowest        6.928   7.000  -0.072
      G                    inner-CV rankers' noise: highest       22.019  23.000  -0.981
      H                         powershap retained fraction        0.280   0.260   0.020
      M                       synthetic cell median: lowest        0.675   0.600   0.075
      M                      synthetic cell median: highest        1.000   0.900   0.100
```

## A. C-013 main grid (`main.csv`)

540 cells. Means over cells.

```
       per_class_q01:min_class_own_recall  per_class_q01:signal_recall  per_class_q01:n_noise_selected  global_q05:min_class_own_recall  global_q05:signal_recall  global_q05:n_noise_selected
delta                                                                                                                                                                                         
0.50                                0.143                        0.553                           2.050                            0.139                     0.553                        1.933
0.75                                0.426                        0.758                           2.750                            0.456                     0.780                        3.222
1.00                                0.720                        0.891                           3.972                            0.722                     0.898                        4.278
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| δ 0.5 per-class q.01 smallest | 0.143 | 0.140 |  |
| δ 0.5 per-class q.01 signal | 0.553 | 0.560 | **FLAG** |
| δ 0.5 per-class q.01 noise | 2.050 | 1.900 | **FLAG** |
| δ 0.5 global q.05 smallest | 0.139 | 0.160 | **FLAG** |
| δ 0.5 global q.05 signal | 0.553 | 0.570 | **FLAG** |
| δ 0.5 global q.05 noise | 1.933 | 1.900 | **FLAG** |
| δ 0.75 per-class q.01 smallest | 0.426 | 0.400 | **FLAG** |
| δ 0.75 per-class q.01 signal | 0.758 | 0.760 |  |
| δ 0.75 per-class q.01 noise | 2.750 | 3.400 | **FLAG** |
| δ 0.75 global q.05 smallest | 0.456 | 0.430 | **FLAG** |
| δ 0.75 global q.05 signal | 0.780 | 0.780 |  |
| δ 0.75 global q.05 noise | 3.222 | 3.400 | **FLAG** |
| δ 1 per-class q.01 smallest | 0.720 | 0.690 | **FLAG** |
| δ 1 per-class q.01 signal | 0.891 | 0.880 | **FLAG** |
| δ 1 per-class q.01 noise | 3.972 | 4.100 | **FLAG** |
| δ 1 global q.05 smallest | 0.722 | 0.720 |  |
| δ 1 global q.05 signal | 0.898 | 0.890 | **FLAG** |
| δ 1 global q.05 noise | 4.278 | 5.200 | **FLAG** |
| K=10 per-class q.01 smallest | 0.478 | 0.450 | **FLAG** |
| K=10 global q.05 smallest | 0.448 | 0.420 | **FLAG** |
| K=10 per-class q.01 noise | 5.361 | 5.300 | **FLAG** |
| K=10 global q.05 noise | 5.333 | 5.300 | **FLAG** |
| same q 0.01: per-class minus global, noise | 1.231 | 1.200 | **FLAG** |
| same q 0.05: per-class minus global, noise | 2.620 | 2.700 | **FLAG** |
| same q 0.2: per-class minus global, noise | 9.394 | 10.200 | **FLAG** |

```
method    global_equal  global_prior  prior_minus_equal
ir  q                                                  
1   0.01         0.326         0.326              0.000
    0.05         0.385         0.385              0.000
    0.20         0.469         0.469              0.000
10  0.01         0.427         0.422             -0.005
    0.05         0.477         0.486              0.010
    0.20         0.570         0.600              0.030
50  0.01         0.410         0.398             -0.012
    0.05         0.457         0.459              0.002
    0.20         0.558         0.568              0.010
200 0.01         0.407         0.385             -0.022
    0.05         0.437         0.412             -0.025
    0.20         0.546         0.519             -0.027
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| IR 200 q.05 prior smallest | 0.412 | 0.400 | **FLAG** |
| IR 200 q.05 equal smallest | 0.437 | 0.440 |  |

## B. C-014 sign-flip (`signflip.csv`)

Matching cells: same δ, K, IR, noise and replicate in `main.csv`.

```
      per_class_smallest  global_smallest  signal_diff  per_class_noise  global_noise  noise_diff
q                                                                                                
0.01               0.036            0.027        0.017            2.850         1.752       1.098
0.05               0.072            0.035        0.032            5.650         3.230       2.420
0.20               0.186            0.083        0.050           16.204         7.270       8.933
```

```
      min_class_own_recall_noflip  min_class_own_recall_flip  signal_recall_noflip  signal_recall_flip  signal_drop
q                                                                                                                  
0.01                        0.430                      0.036                 0.734               0.671        0.063
0.05                        0.504                      0.072                 0.780               0.712        0.068
0.20                        0.624                      0.186                 0.839               0.766        0.073
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| q 0.01 per-class smallest | 0.036 | 0.045 | **FLAG** |
| q 0.01 global smallest | 0.027 | 0.023 |  |
| q 0.01 signal difference | 0.017 | 0.020 |  |
| q 0.01 noise difference | 1.098 | 1.000 | **FLAG** |
| q 0.01 per-class smallest, no flip | 0.430 | 0.410 | **FLAG** |
| q 0.01 per-class smallest, flip | 0.036 | 0.050 | **FLAG** |
| q 0.05 per-class smallest | 0.072 | 0.078 | **FLAG** |
| q 0.05 global smallest | 0.035 | 0.036 |  |
| q 0.05 signal difference | 0.032 | 0.030 |  |
| q 0.05 noise difference | 2.420 | 2.600 | **FLAG** |
| q 0.2 per-class smallest | 0.186 | 0.195 | **FLAG** |
| q 0.2 global smallest | 0.083 | 0.091 | **FLAG** |
| q 0.2 signal difference | 0.050 | 0.040 | **FLAG** |
| q 0.2 noise difference | 8.933 | 8.900 | **FLAG** |
| q 0.2 per-class smallest, no flip | 0.624 | 0.630 | **FLAG** |
| q 0.2 per-class smallest, flip | 0.186 | 0.200 | **FLAG** |
| K=10 q.20 per-class smallest | 0.204 | 0.190 | **FLAG** |
| K=10 q.20 global smallest | 0.069 | 0.070 |  |
| signal drop, lowest over q | 0.063 | 0.060 |  |
| signal drop, highest over q | 0.073 | 0.080 | **FLAG** |

## C. C-019 ablations (`ablation_main.csv`, `ablation_signflip.csv`)

Absolute minus signed is paired within cell, method and q. Matched size: signed relevance, per-class union minus global top-|U|.

```
          min_class_own_recall  n_noise_selected
design                                          
main                    -0.054             0.586
signflip                -0.004             0.609
```

```
          min_class_own_recall  n_noise_selected
design                                          
main                     -0.02             1.756
signflip                  0.01             1.860
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| main, all methods: smallest | -0.054 | -0.051 |  |
| main, all methods: noise | 0.586 | 0.320 | **FLAG** |
| sign-flip, all methods: smallest | -0.004 | -0.007 |  |
| sign-flip, all methods: noise | 0.609 | 0.440 | **FLAG** |
| main, per-class: smallest | -0.020 | -0.020 |  |
| main, per-class: noise | 1.756 | 1.450 | **FLAG** |
| sign-flip, per-class: smallest | 0.010 | -0.003 | **FLAG** |
| sign-flip, per-class: noise | 1.860 | 1.420 | **FLAG** |

```
               mean_diff  higher  lower   tied
design   q                                    
main     0.01      0.010    41.0   29.0  290.0
         0.05      0.004    46.0   40.0  274.0
         0.20      0.014    57.0   46.0  257.0
signflip 0.01      0.004    17.0   12.0  331.0
         0.05     -0.004    31.0   33.0  296.0
         0.20      0.013    72.0   60.0  228.0
```

```
             mean_diff  higher  lower   tied
design   K                                  
main     3       0.018    45.0   29.0  286.0
         6       0.005    46.0   38.0  276.0
         10      0.006    53.0   48.0  259.0
signflip 3       0.001    28.0   28.0  304.0
         6      -0.002    37.0   40.0  283.0
         10      0.014    55.0   37.0  268.0
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| main q 0.01 mean difference | 0.010 | -0.010 | **FLAG** |
| main q 0.01 higher | 41 | 26 | **FLAG** |
| main q 0.01 lower | 29 | 38 | **FLAG** |
| main q 0.01 tied | 290 | 296 | **FLAG** |
| main q 0.05 mean difference | 0.004 | -0.029 | **FLAG** |
| main q 0.05 higher | 46 | 28 | **FLAG** |
| main q 0.05 lower | 40 | 56 | **FLAG** |
| main q 0.05 tied | 274 | 276 | **FLAG** |
| main q 0.2 mean difference | 0.014 | 0.001 | **FLAG** |
| main q 0.2 higher | 57 | 52 | **FLAG** |
| main q 0.2 lower | 46 | 50 | **FLAG** |
| main q 0.2 tied | 257 | 258 | **FLAG** |
| main K 3 mean difference | 0.018 | -0.024 | **FLAG** |
| main K 6 mean difference | 0.005 | -0.018 | **FLAG** |
| main K 10 mean difference | 0.006 | 0.004 |  |
| sign-flip q .20 mean difference | 0.013 | 0.026 | **FLAG** |
| sign-flip q .20 K 6 mean difference | -0.000 | 0.050 | **FLAG** |
| sign-flip q .20 K 6 higher | 21 | 30 | **FLAG** |
| sign-flip q .20 K 6 lower | 22 | 14 | **FLAG** |
| sign-flip q .20 K 10 mean difference | 0.036 | 0.047 | **FLAG** |
| sign-flip q .20 K 10 higher | 32 | 31 | **FLAG** |
| sign-flip q .20 K 10 lower | 19 | 15 | **FLAG** |

## D. C-021 realised FDP, global subset

**Configuration:** one (q, δ, K, IR, noise) combination, with FDP averaged over its 5 replicates. FDP = V / max(|S|, 1). SE = replicate SD / sqrt(5). A configuration counts when mean FDP > q + 2 SE. Primary source: `ablation_main.csv`, signed relevance, `global_equal`, noise 20 and 200 (36 configurations per q and noise level). `main.csv` is shown as well because it adds noise 2,000; its noise 20 and 200 rows give the same values on this metric.

```
              configs  mean_fdp  above_q_2se
q    n_noise                                
0.01 20            36     0.027            3
     200           36     0.122           24
0.05 20            36     0.037            0
     200           36     0.176           28
0.20 20            36     0.086            0
     200           36     0.316           22
```

`main.csv`, same definition:

```
              configs  mean_fdp  above_q_2se
q    n_noise                                
0.01 20            36     0.027            3
     200           36     0.122           24
     2000          36     0.135           21
0.05 20            36     0.037            0
     200           36     0.176           28
     2000          36     0.213           20
0.20 20            36     0.086            0
     200           36     0.316           22
     2000          36     0.350           26
```

```
      configs  above
q                   
0.01       72     27
0.05       72     28
0.20       72     22
```

The log's "29 of 36" does not name its q or noise level. It equals the count at q .05, noise 200, which is the comparison below.

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| q .05, noise 20: mean FDP | 0.037 | 0.046 | **FLAG** |
| q .05, noise 200: mean FDP | 0.176 | 0.178 |  |
| q .05, noise 200: configurations above q + 2 SE | 28 | 29 | **FLAG** |

## E. C-024 contrast vs raw (`contrast_raw_main.csv`)

Contrast arm: `ablation_main.csv`, signed relevance. Raw arm: `contrast_raw_main.csv`. 360 cells, noise 20 and 200.

**Matched-noise procedure (copied from `analysis/contrast/contrast_summary.py`).** It works per cell, separately for each method. In a cell, the raw arm has one point per q (.01, .05, .20): noise count on x, recall on y. Points sharing a noise count are averaged and x is sorted. For each contrast row (one per q), raw recall is read at the contrast row's noise count by piecewise-linear interpolation (`numpy.interp`). Outside raw's noise range in that cell, `numpy.interp` holds the nearest endpoint's recall constant; it does not extrapolate. Such points are flagged. The gain is contrast recall minus that raw recall, averaged over cells within q. It is not computed on means. Both all points and interpolated-only points are reported.

```
                      contrast_smallest  raw_smallest  mean_own_diff  noise_diff  higher  lower  tied
method          q                                                                                    
global_equal    0.01              0.461         0.244          0.095       0.850     179      6   175
                0.05              0.505         0.283          0.089       1.022     182      9   169
                0.20              0.608         0.393          0.080       1.592     188     16   156
per_class_union 0.01              0.498         0.319          0.048       0.242     155     18   187
                0.05              0.581         0.378          0.064      -0.122     168     18   174
                0.20              0.704         0.492          0.075       3.261     186     22   152
```

```
                      gain_all  share_outside_range  gain_interpolated_only    n
method          q                                                               
global_equal    0.01     0.168                0.169                   0.160  299
                0.05     0.190                0.211                   0.186  284
                0.20     0.248                0.608                   0.222  141
per_class_union 0.01     0.142                0.353                   0.167  233
                0.05     0.195                0.269                   0.211  263
                0.20     0.247                0.647                   0.230  127
```

Raw fallback: 0.247 of rows (cell × method × q, as in `contrast_summary.py`) have at least one class falling back; 0.247 of cells do at some q.

**|Σφ|/Σ|φ|:** not stored in any result CSV. Section M computes it on a small pre-stated subset.

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| global q 0.01 contrast | 0.461 | 0.454 | **FLAG** |
| global q 0.01 raw | 0.244 | 0.233 | **FLAG** |
| per-class q 0.01 contrast | 0.498 | 0.474 | **FLAG** |
| per-class q 0.01 raw | 0.319 | 0.338 | **FLAG** |
| global q 0.01 matched-noise gain | 0.168 | 0.170 |  |
| global q 0.01 matched-noise gain, interpolated only | 0.160 | 0.170 | **FLAG** |
| global q 0.05 contrast | 0.505 | 0.505 |  |
| global q 0.05 raw | 0.283 | 0.274 | **FLAG** |
| per-class q 0.05 contrast | 0.581 | 0.548 | **FLAG** |
| per-class q 0.05 raw | 0.378 | 0.389 | **FLAG** |
| global q 0.05 matched-noise gain | 0.190 | 0.200 | **FLAG** |
| global q 0.05 matched-noise gain, interpolated only | 0.186 | 0.200 | **FLAG** |
| global q 0.2 contrast | 0.608 | 0.602 | **FLAG** |
| global q 0.2 raw | 0.393 | 0.378 | **FLAG** |
| per-class q 0.2 contrast | 0.704 | 0.703 |  |
| per-class q 0.2 raw | 0.492 | 0.486 | **FLAG** |
| global q 0.2 matched-noise gain | 0.248 | 0.270 | **FLAG** |
| global q 0.2 matched-noise gain, interpolated only | 0.222 | 0.240 | **FLAG** |
| global, contrast higher: lowest over q | 179 | 175 | **FLAG** |
| global, contrast higher: highest over q | 188 | 182 | **FLAG** |
| global, contrast lower: lowest over q | 6 | 2 | **FLAG** |
| global, contrast lower: highest over q | 16 | 8 | **FLAG** |
| global mean own recall difference: lowest | 0.080 | 0.080 |  |
| global mean own recall difference: highest | 0.095 | 0.090 | **FLAG** |
| global noise difference: lowest | 0.850 | 1.000 | **FLAG** |
| global noise difference: highest | 1.592 | 1.900 | **FLAG** |
| matched size q .05 contrast | 0.578 | 0.580 |  |
| matched size q .05 raw | 0.368 | 0.360 | **FLAG** |
| raw fallback rate | 0.247 | 0.240 | **FLAG** |

## F. C-025 real contrast vs raw (`results_full`, 17 datasets)

`cs_svf_global_raw` vs `cs_svf_global`, q .05. Means over 10 folds, status ok. Names use the capped-fold mapping (C-040). Size is the mean over folds, then the median over datasets, as in `real_contrast_summary.py`.

```
                    dF1_xgb  dF1_rf  dF1_lr  k_contrast  k_raw  median_jaccard  nogueira_contrast  nogueira_raw
dataset                                                                                                        
ecoli                 0.000   0.000   0.000         5.0    5.0           1.000              1.000         1.000
yeast                 0.000   0.000   0.000         7.0    7.0           1.000              1.000         1.000
wine-quality-red     -0.005   0.001   0.009         5.7    5.7           0.690              0.632         0.583
anneal               -0.001  -0.004  -0.001        14.2   15.0           0.902              0.932         0.948
dermatology          -0.002   0.002   0.006        45.8   42.6           0.872              0.801         0.784
wine-quality-white    0.006  -0.009   0.002         9.7   10.4           0.859              0.525         0.099
cardiotocography      0.001   0.001  -0.001        21.6   21.3           0.870              0.909         0.686
arrhythmia            0.000   0.003   0.013        60.3   42.7           0.657              0.641         0.680
allbp                 0.007  -0.001   0.003         7.6    7.8           0.866              0.792         0.770
shuttle               0.000   0.000   0.001         7.4    6.9           0.938              0.645         0.938
micro-mass            0.003  -0.001  -0.005       389.9  364.4           0.773              0.755         0.686
dna                  -0.003   0.001   0.006        95.1   68.7           0.691              0.758         0.741
gas-drift             0.000  -0.000   0.000       122.5  119.8           0.944              0.816         0.447
GCM                  -0.044  -0.037  -0.018        31.9   28.5           0.884              0.475         0.493
fars                  0.000  -0.000  -0.001        37.1   44.2           0.725              0.804         0.728
KDDCup99              0.006  -0.007  -0.003        55.1   55.3           0.946              0.936         0.917
covertype            -0.000   0.004  -0.001        46.3   46.3           0.937              0.935         0.919
```

- xgb: raw minus contrast median +0.0000, mean -0.0019, raw p 0.804
- rf: raw minus contrast median +0.0000, mean -0.0028, raw p 0.542
- lr: raw minus contrast median +0.0000, mean +0.0008, raw p 0.489
- Nogueira, raw minus contrast: n 17, median -0.017, raw p 0.073
- Raw fallback: 79 of 1380 class-folds

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| xgb median | 0.000 | 0.000 |  |
| xgb mean | -0.002 | -0.002 |  |
| xgb Wilcoxon p | 0.804 | 0.950 | **FLAG** |
| rf median | 0.000 | 0.000 |  |
| rf mean | -0.003 | -0.003 |  |
| rf Wilcoxon p | 0.542 | 0.450 | **FLAG** |
| lr median | 0.000 | 0.000 |  |
| lr mean | 0.001 | 0.001 |  |
| lr Wilcoxon p | 0.489 | 0.430 | **FLAG** |
| GCM contrast minus raw, xgb | 0.044 | 0.044 |  |
| GCM contrast minus raw, rf | 0.037 | 0.038 |  |
| GCM contrast minus raw, lr | 0.018 | 0.019 |  |
| median Jaccard | 0.872 | 0.880 | **FLAG** |
| Jaccard minimum | 0.657 | 0.660 |  |
| Jaccard maximum | 1.000 | 1.000 |  |
| median size, contrast | 31.900 | 31.900 |  |
| median size, raw | 28.500 | 28.500 |  |
| Nogueira raw minus contrast, median | -0.017 | -0.017 |  |
| contrast more stable, datasets | 11 | 11 |  |
| raw more stable, datasets | 4 | 4 |  |
| Nogueira p | 0.073 | 0.083 | **FLAG** |
| wine-white contrast Nogueira | 0.525 | 0.530 |  |
| wine-white raw Nogueira | 0.099 | 0.100 |  |
| gas-drift contrast Nogueira | 0.816 | 0.820 |  |
| gas-drift raw Nogueira | 0.447 | 0.450 |  |
| shuttle contrast Nogueira | 0.645 | 0.650 |  |
| shuttle raw Nogueira | 0.938 | 0.940 |  |
| raw fallback, class-folds | 79 | 79 |  |
| raw fallback, denominator | 1380 | 1380 |  |

## G. C-026 synthetic baselines (`baselines_main.csv`)

Baselines cut at |cs_svf_global| for the same cell and q (matched size), compared with `ablation_main.csv` signed `global_equal`. Means over 360 cells.

```
     selector   size  smallest  noise  cs_higher  cs_lower
cs_svf_global 18.792     0.505  1.806        NaN       NaN
        anova 18.792     0.509  1.583       52.0      60.0
    shap_topk 18.792     0.409  2.992      119.0      38.0
         gain 18.792     0.444  6.906      124.0      76.0
         mrmr 18.792     0.301  4.131      181.0      24.0
```

```
n_noise          20     200
selector                   
anova          0.528  0.491
gain           0.548  0.339
mrmr           0.391  0.211
shap_topk      0.478  0.341
cs_svf_global  0.548  0.461
```

```
           n_selected  n_noise_selected  mean_own_recall
selector                                                
anova          24.644             6.928            0.780
boruta         15.072             0.944            0.617
gain           38.694            22.019            0.695
mrmr           28.644            12.478            0.703
shap_topk      24.100             7.803            0.704
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| anova smallest | 0.509 | 0.515 | **FLAG** |
| anova noise | 1.583 | 1.650 | **FLAG** |
| CS-SVF higher than anova, cells | 52 | 53 | **FLAG** |
| CS-SVF lower than anova, cells | 60 | 58 | **FLAG** |
| shap_topk smallest | 0.409 | 0.395 | **FLAG** |
| shap_topk noise | 2.992 | 3.100 | **FLAG** |
| CS-SVF higher than shap_topk, cells | 119 | 132 | **FLAG** |
| CS-SVF lower than shap_topk, cells | 38 | 36 | **FLAG** |
| gain smallest | 0.444 | 0.438 | **FLAG** |
| gain noise | 6.906 | 7.260 | **FLAG** |
| CS-SVF higher than gain, cells | 124 | 127 | **FLAG** |
| CS-SVF lower than gain, cells | 76 | 74 | **FLAG** |
| mrmr smallest | 0.301 | 0.300 |  |
| mrmr noise | 4.131 | 4.330 | **FLAG** |
| CS-SVF higher than mrmr, cells | 181 | 185 | **FLAG** |
| CS-SVF lower than mrmr, cells | 24 | 29 | **FLAG** |
| mean size q .05 | 18.792 | 18.900 | **FLAG** |
| cs_svf_global smallest | 0.505 | 0.505 |  |
| cs_svf_global noise | 1.806 | 1.940 | **FLAG** |
| cs_svf_global recall, noise 20 | 0.548 | 0.540 | **FLAG** |
| cs_svf_global recall, noise 200 | 0.461 | 0.470 | **FLAG** |
| shap_topk recall, noise 20 | 0.478 | 0.460 | **FLAG** |
| shap_topk recall, noise 200 | 0.341 | 0.330 | **FLAG** |
| gain recall, noise 20 | 0.548 | 0.540 | **FLAG** |
| gain recall, noise 200 | 0.339 | 0.340 |  |
| Boruta own-size noise | 0.944 | 0.950 | **FLAG** |
| Boruta own-size size | 15.072 | 15.100 | **FLAG** |
| Boruta mean own recall | 0.617 | 0.620 |  |
| cs_svf_global mean own recall q .05 | 0.738 | 0.740 |  |
| inner-CV rankers' noise: lowest | 6.928 | 7.000 | **FLAG** |
| inner-CV rankers' noise: highest | 22.019 | 23.000 | **FLAG** |

## H. Powershap (C-033): retained fraction and large losses

Canonical retained fraction: median over datasets of the per-dataset median over folds of k/p (xgb rows, status ok, all 10 folds).

```
                          powershap  cs_svf_global  shap_topk
median_retained_fraction       0.28           0.63      0.555
datasets                      22.00          22.00     22.000
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| powershap retained fraction | 0.280 | 0.260 | **FLAG** |
| cs_svf_global retained fraction | 0.630 | 0.630 |  |
| shap_topk retained fraction | 0.555 | 0.560 |  |

Datasets where Powershap loses more than .03 xgb macro-F1 to cs_svf_global (9):

```
                             xgb_diff  k_powershap  k_cs_svf_global        p
ds                                                                          
GCM                            -0.110         11.0             33.0  16063.0
micro-mass                     -0.102         38.0            392.0   1300.0
dermatology                    -0.088          9.0             47.0    130.0
arrhythmia                     -0.082          8.5             54.0    337.0
KDDCup99                       -0.081         17.0             55.0    119.0
first-order-theorem-proving    -0.077          3.5             50.0     51.0
yeast                          -0.065          5.0              7.0      8.0
anneal                         -0.064          5.0             14.0     53.0
fars                           -0.045          6.5             36.0    106.0
```

"4 versus 50" is NOT reproduced as a median-k pair among all datasets; "9 versus 47" is reproduced. The nearest pair to the first is first-order-theorem-proving at 3.5 versus 50; `powershap_summary.py` prints k with `:.0f`, which would show 3.5 as 4.

## I. GCM: selector minus all features

Mean macro-F1 over 10 folds minus all features' mean. Negative means a loss against all features. k is the median over folds (xgb rows).

```
                 xgb     rf     lr  median_k
cs_svf_global -0.043 -0.042 -0.141      33.0
shap_topk      0.001  0.008 -0.048     804.0
shap_topk@eq  -0.075 -0.086 -0.159      33.0
cs_svf_rank   -0.003  0.031  0.021     804.0
```

**Claim check, own-size SHAP top-k lost less than CS-SVF on GCM:** xgb true, rf true, lr true. The SHAP top-k row uses k = 804, against 33 for CS-SVF, so this is not a comparison at equal size. At equal size (`shap_topk@eq`): xgb -0.075 vs -0.043, rf -0.086 vs -0.042, lr -0.159 vs -0.141.

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| cs_svf_global minus all, xgb | -0.043 | -0.040 |  |
| cs_svf_global minus all, rf | -0.042 | -0.040 |  |
| cs_svf_global minus all, lr | -0.141 | -0.140 |  |

## J. Own-size median k and retained fraction

Median over datasets of the per-dataset median `n_selected_union` (xgb rows, status ok). Wide: p ≥ 300, as in Section 5.

```
  group  k_shap_topk  frac_shap_topk  n_shap_topk  k_cs_svf_global  frac_cs_svf_global  n_cs_svf_global
overall        23.00           0.555           22            27.50               0.630               22
   wide       166.00           0.150            4            72.75               0.207                4
  other        17.25           0.666           18            15.00               0.826               18
```

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| overall median k, shap_topk | 23.000 | 23.000 |  |
| overall retained fraction, shap_topk | 0.555 | 0.555 |  |
| overall median k, cs_svf_global | 27.500 | 27.500 |  |
| overall retained fraction, cs_svf_global | 0.630 | 0.630 |  |
| wide retained fraction, shap_topk | 0.150 | 0.150 |  |
| wide retained fraction, cs_svf_global | 0.207 | 0.207 |  |
| other retained fraction, shap_topk | 0.666 | 0.666 |  |
| other retained fraction, cs_svf_global | 0.826 | 0.826 |  |

## K. Datasets where cs_svf_global loses (difference < -.005)

Same rule as `results_summary` §3: means over 10 folds, status ok, complete datasets only. The strongest non-Shapley baseline is chosen per classifier by mean macro-F1, excluding the random control.

- macro_f1, xgb, vs shap_topk (3 of 22): GCM -0.044, allbp -0.018, micro-mass -0.007
- macro_f1, xgb, vs shap_topk@eq (1 of 22): allbp -0.007
- macro_f1, xgb, vs powershap (0 of 22): none
- macro_f1, xgb, vs l1_lr (4 of 22): GCM -0.057, wine-quality-red -0.016, arrhythmia -0.009, page-blocks -0.009
- macro_f1, rf, vs shap_topk (2 of 22): GCM -0.050, ecoli -0.009
- macro_f1, rf, vs shap_topk@eq (1 of 22): wine-quality-red -0.011
- macro_f1, rf, vs powershap (0 of 22): none
- macro_f1, rf, vs l1_lr (3 of 22): GCM -0.068, arrhythmia -0.012, ecoli -0.009
- macro_f1, lr, vs shap_topk (6 of 22): GCM -0.093, allbp -0.013, shuttle -0.011, wine-quality-red -0.009, anneal -0.009, dermatology -0.006
- macro_f1, lr, vs shap_topk@eq (1 of 22): allbp -0.008
- macro_f1, lr, vs powershap (1 of 22): shuttle -0.006
- macro_f1, lr, vs anova (6 of 22): GCM -0.138, allbp -0.041, wine-quality-red -0.013, anneal -0.012, dermatology -0.008, shuttle -0.006
- balanced_acc, xgb, vs shap_topk (2 of 22): GCM -0.034, thyroid-new -0.012
- balanced_acc, xgb, vs shap_topk@eq (0 of 22): none
- balanced_acc, xgb, vs powershap (1 of 22): thyroid-new -0.007
- balanced_acc, xgb, vs l1_lr (7 of 22): GCM -0.056, wine-quality-red -0.015, thyroid-new -0.011, page-blocks -0.007, fars -0.006, anneal -0.006, arrhythmia -0.005
- balanced_acc, rf, vs shap_topk (1 of 22): GCM -0.048
- balanced_acc, rf, vs shap_topk@eq (1 of 22): wine-quality-red -0.007
- balanced_acc, rf, vs powershap (0 of 22): none
- balanced_acc, rf, vs l1_lr (2 of 22): GCM -0.060, arrhythmia -0.007
- balanced_acc, lr, vs shap_topk (6 of 22): GCM -0.093, shuttle -0.016, allbp -0.014, wine-quality-red -0.013, dermatology -0.006, wine-quality-white -0.006
- balanced_acc, lr, vs shap_topk@eq (2 of 22): arrhythmia -0.013, allbp -0.012
- balanced_acc, lr, vs powershap (3 of 22): wine-quality-red -0.028, arrhythmia -0.015, shuttle -0.007
- balanced_acc, lr, vs anova (8 of 22): GCM -0.131, wine-quality-red -0.024, allbp -0.017, dermatology -0.011, wine-quality-white -0.008, page-blocks -0.008, arrhythmia -0.007, shuttle -0.007

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| loss counts differing from `wins_ties_losses.csv` | 0 | 0 |  |

## L. Shap-select validation share (`shap_select_val50`)

**The 8 datasets:** anneal, cardiotocography, ecoli, page-blocks, thyroid-new, wine-quality-red, wine-quality-white, yeast.

**How they were chosen:** the concept log says "the 8 fastest datasets". Neither the launcher nor the log records a rule beyond that (`shap_select_val50_d016.log` only shows the run order). Check against the stored default arm's median xgb selection time over status-ok folds: the 8 fastest are thyroid-new, ecoli, wine-quality-white, page-blocks, wine-quality-red, yeast, shuttle, satimage; 6 of the 8 coincide. So "8 fastest" is not reproduced exactly from the stored times; those are not necessarily the times available when the arm was chosen.

```
           dataset classifier  shap_select  shap_select_val50  cs_svf_global  k_shap_select  k_shap_select_val50  k_cs_svf_global  folds_shap_select  folds_shap_select_val50
            anneal        xgb        0.598              0.691          0.935            3.0                  3.5             14.0                 10                       10
       page-blocks        xgb        0.856              0.858          0.849            6.0                  7.5             10.0                 10                       10
             ecoli        xgb        0.546              0.768          0.824            2.0                  4.0              5.0                 10                       10
             yeast        xgb        0.401              0.516          0.526            4.0                  6.0              7.0                 10                       10
  cardiotocography        xgb        0.830              0.871          0.882            8.0                 12.0             22.0                 10                       10
wine-quality-white        xgb        0.486              0.492          0.488            7.0                  8.5             10.0                 10                       10
       thyroid-new        xgb        0.809              0.882          0.925            1.0                  2.0              5.0                 10                       10
  wine-quality-red        xgb        0.341              0.373          0.379            3.0                  5.0              6.0                 10                       10
            anneal         rf        0.584              0.686          0.910            3.0                  3.5             14.0                 10                       10
       page-blocks         rf        0.846              0.842          0.842            6.0                  7.5             10.0                 10                       10
             ecoli         rf        0.558              0.760          0.829            2.0                  4.0              5.0                 10                       10
             yeast         rf        0.398              0.519          0.534            4.0                  6.0              7.0                 10                       10
  cardiotocography         rf        0.827              0.859          0.875            8.0                 12.0             22.0                 10                       10
wine-quality-white         rf        0.494              0.491          0.504            7.0                  8.5             10.0                 10                       10
       thyroid-new         rf        0.814              0.886          0.961            1.0                  2.0              5.0                 10                       10
  wine-quality-red         rf        0.352              0.389          0.402            3.0                  5.0              6.0                 10                       10
            anneal         lr        0.281              0.365          0.729            3.0                  3.5             14.0                 10                       10
       page-blocks         lr        0.658              0.685          0.692            6.0                  7.5             10.0                 10                       10
             ecoli         lr        0.541              0.786          0.843            2.0                  4.0              5.0                 10                       10
             yeast         lr        0.395              0.465          0.465            4.0                  6.0              7.0                 10                       10
  cardiotocography         lr        0.697              0.747          0.757            8.0                 12.0             22.0                 10                       10
wine-quality-white         lr        0.247              0.243          0.248            7.0                  8.5             10.0                 10                       10
       thyroid-new         lr        0.822              0.902          0.960            1.0                  2.0              5.0                 10                       10
  wine-quality-red         lr        0.249              0.263          0.260            3.0                  5.0              6.0                 10                       10
```

- xgb: median val50 minus default +0.057 (raw p 0.008); median val50 minus cs_svf_global -0.010 (raw p 0.055); val50 beats cs_svf_global on 2 of 8
- rf: median val50 minus default +0.054 (raw p 0.039); median val50 minus cs_svf_global -0.015 (raw p 0.016); val50 beats cs_svf_global on 1 of 8
- lr: median val50 minus default +0.060 (raw p 0.016); median val50 minus cs_svf_global -0.009 (raw p 0.039); val50 beats cs_svf_global on 2 of 8

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| ecoli default xgb | 0.546 | 0.546 |  |
| ecoli val50 xgb | 0.768 | 0.768 |  |
| yeast default xgb | 0.401 | 0.401 |  |
| yeast val50 xgb | 0.516 | 0.516 |  |
| anneal default xgb | 0.598 | 0.598 |  |
| anneal val50 xgb | 0.691 | 0.691 |  |
| thyroid-new default xgb | 0.809 | 0.809 |  |
| thyroid-new val50 xgb | 0.882 | 0.882 |  |
| cardiotocography default xgb | 0.830 | 0.830 |  |
| cardiotocography val50 xgb | 0.871 | 0.871 |  |

## M. Common-mode ratio |Σ_k φ| / Σ_k |φ|

**Definition.** The frozen `CSSVF.fit` runs unchanged (default B = 10, 4 threads). Inside this process only, `contrast_attributions` is wrapped to read its input φ and then returns the original result, so selection is not altered. φ[i, k, j] is the TreeSHAP contribution of feature j to the margin of class k on held-out sample i, from every cross-fitted half of every resample (20 surrogate fits). Shadow features and the bias column are excluded. For each real feature j, r[i, j] = |Σ_k φ[i, k, j]| / Σ_k |φ[i, k, j]| over samples where the denominator is nonzero, and R_j is the median of r[i, j] over those samples. Features with no nonzero attribution have no R_j. Per cell or dataset, the table gives the median and IQR of R_j over features. The summary gives the median of each column over cells.

**Pre-stated subset.** Synthetic main design: δ .75, K {3, 6, 10}, IR {10, 200}, noise 20, replicate 0, grid seeds (6 cells). Real: dermatology, yeast and allbp, repeat 0 fold 0, preprocessed as in `run.py`. `subset matches` compares the wrapped fit's union with the stored `cs_svf` subset.

```
   source         case   p  features_nonzero  median   q25   q75  seconds subset_matches
synthetic   K 3, IR 10  32                32   1.000 0.928 1.000    2.860               
synthetic  K 3, IR 200  32                32   1.000 0.734 1.000    6.626               
synthetic   K 6, IR 10  41                41   0.803 0.751 0.840   12.927               
synthetic  K 6, IR 200  41                41   0.707 0.661 0.777   32.023               
synthetic  K 10, IR 10  53                53   0.687 0.618 0.765   32.288               
synthetic K 10, IR 200  53                53   0.675 0.581 0.801   83.334               
     real  dermatology 130                81   1.000 1.000 1.000    3.427           True
     real        yeast   8                 7   0.490 0.403 0.508    5.803           True
     real        allbp  54                22   1.000 0.628 1.000    3.376           True
```

```
           median    q25    q75
source                         
real        1.000  0.628  1.000
synthetic   0.755  0.697  0.821
```

The log's range (≈ 0.6–0.9, C-024) is compared with the synthetic cells' medians, lowest 0.675 and highest 1.000. Total time 3.0 minutes. A ratio of 1 only means a feature's contributions on that sample share one sign across classes, which includes the case where only one class's trees use the feature. It therefore does not by itself show a common-mode part shared by several classes, and the ratio falls with K here.

| Item | Regenerated | Reference | Flag |
|---|---|---|---|
| synthetic cell median: lowest | 0.675 | 0.600 | **FLAG** |
| synthetic cell median: highest | 1.000 | 0.900 | **FLAG** |

