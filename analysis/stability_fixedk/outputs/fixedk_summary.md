# Fixed-k stability check for SHAP top-k (D-024)

*Evaluation only. Rankings recomputed with the benchmark surrogate and stored fold seeds. Raw Wilcoxon p-values, descriptive. The decision rule was written in the script before any score was computed.*

Reproducibility: 440 of 440 stored shap_topk / shap_topk@eq fold subsets are reproduced exactly by the recomputed ranking.

| Selector | Nogueira median | Jaccard median | Datasets defined |
|---|---|---|---|
| cs_svf_global | 0.801 | 0.920 | 19 |
| shap_topk | 0.321 | 0.656 | 21 |
| shap_topk@eq | 0.792 | 0.904 | 19 |
| shap_topk_fixk_own | 0.754 | 0.863 | 19 |
| shap_topk_fixk_cs | 0.732 | 0.925 | 18 |

- Nogueira, shap_topk_fixk_own minus shap_topk: n 19; paired median +0.362; higher/lower 19/0; raw p 3.81e-06
- Nogueira, cs_svf_global minus shap_topk: n 18; paired median +0.472; higher/lower 17/1; raw p 7.63e-05
- Nogueira, cs_svf_global minus shap_topk_fixk_own: n 17; paired median +0.081; higher/lower 12/4; raw p 0.13
- Nogueira, cs_svf_global minus shap_topk_fixk_cs: n 18; paired median +0.015; higher/lower 10/5; raw p 0.0479
- Nogueira, shap_topk_fixk_cs minus shap_topk@eq: n 18; paired median +0.001; higher/lower 9/6; raw p 0.208
- Jaccard, shap_topk_fixk_own minus shap_topk: n 22; paired median +0.150; higher/lower 21/0; raw p 9.54e-07
- Jaccard, cs_svf_global minus shap_topk: n 22; paired median +0.244; higher/lower 21/0; raw p 9.54e-07
- Jaccard, cs_svf_global minus shap_topk_fixk_own: n 22; paired median +0.008; higher/lower 13/5; raw p 0.0268
- Jaccard, cs_svf_global minus shap_topk_fixk_cs: n 22; paired median +0.000; higher/lower 10/6; raw p 0.0934
- Jaccard, shap_topk_fixk_cs minus shap_topk@eq: n 22; paired median +0.002; higher/lower 12/4; raw p 0.0654

**Decision rule (n 17 datasets):** fixing k raises SHAP top-k's Nogueira by a paired median of +0.351; the cs_svf_global minus own-size SHAP top-k gap on the same datasets is +0.464. Ratio 0.76 (threshold 0.50): the k-variation mechanism is **SUPPORTED**.

## Per-dataset Nogueira

```
sel                          cs_svf_global  shap_topk  shap_topk@eq  shap_topk_fixk_own  shap_topk_fixk_cs
dataset                                                                                                   
GCM                                  0.475      0.398         0.217               0.437              0.223
KDDCup99                             0.936      0.114         0.880               0.855              0.889
allbp                                0.792      0.084         0.830               0.754              0.850
anneal                               0.932      0.310         0.914               0.840              0.937
arrhythmia                           0.641      0.385         0.461               0.427              0.469
cardiotocography                     0.909      0.249         0.871               0.956              0.865
covertype                            0.935      0.834         0.924               1.000              0.939
dermatology                          0.801      0.387         0.670               0.677              0.675
dna                                  0.758      0.516         0.615               0.602              0.608
ecoli                                1.000      0.514         1.000               1.000              1.000
fars                                 0.804      0.321         0.792               0.800              0.789
first-order-theorem-proving          1.000      0.211         1.000               0.528              1.000
gas-drift                            0.816      0.257         0.390               0.735              0.385
letter                                 NaN     -0.026           NaN                 NaN                NaN
micro-mass                           0.755      0.453         0.599               0.618              0.598
page-blocks                          0.198      0.450         0.198               0.905                NaN
satimage                               NaN      0.313           NaN               0.674                NaN
shuttle                              0.645      0.559         0.797               0.910              0.671
thyroid-new                            NaN      0.444           NaN               1.000                NaN
wine-quality-red                     0.632      0.168         0.616               0.307              0.617
wine-quality-white                   0.525      0.046         0.351                 NaN              0.609
yeast                                1.000        NaN         1.000                 NaN              1.000
```

## Fixed sizes

```
                    dataset     d  k_own_min  k_own_max  k_fix_own  k_fix_cs
                     anneal    53         11         53         19        14
                 arrhythmia   341         17         68         34        54
                     letter    16         12         16         16        16
                page-blocks    10          4         10          7        10
                dermatology   130         26         98         36        47
                      ecoli     7          6          7          6         5
                      yeast     8          8          8          8         7
                   satimage    36         27         36         27        36
                        GCM 16063        804       1607        804        33
                   KDDCup99   121         24        120         66        55
           cardiotocography    25         13         25         19        22
first-order-theorem-proving    51         18         51         39        50
                  gas-drift   128         64        128         96       123
                 micro-mass  1300        130        650        260       392
                  covertype    98         34         49         49        47
         wine-quality-white    11          6         11         11        10
                        dna   360         36        126         72        92
                       fars   107         22        107         46        36
                thyroid-new     5          2          5          2         5
                    shuttle     9          4          9          5         7
           wine-quality-red    11          4         11          8         6
                      allbp    54          3         54         15         7
```