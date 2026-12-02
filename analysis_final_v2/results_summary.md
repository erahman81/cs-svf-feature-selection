# analysis_final_v2: 22-dataset benchmark, redone to protocol

*RETROSPECTIVE analysis, Oct 28, 2026. The plan was fixed after interim results had been seen (see analysis_plan.md, v2_plan_additions.md and D-013a), so nothing here is confirmatory. Primary method cs_svf_global. Co-primary endpoints: macro-F1 and balanced accuracy, per classifier. Unit: dataset, mean over 10 outer folds; a dataset counts for a method only if all 10 folds are status ok.*

- Matched-size family (14): anova@eq, gain@eq, l1_lr@eq, mi@eq, mrmr@eq, perclass_shap_topk@eq E, perclass_shap_topk@eq U, perm@eq, pineda_mi@eq E, pineda_mi@eq U, random@eq, relieff@eq, rus_shap_topk@eq, shap_topk@eq. cs_svf_rank@eq is left out because it is identical to cs_svf_global by construction.
- Own-size family (22): all, anova, boruta, cs_svf E, cs_svf U, cs_svf_rank, gain, l1_lr, mi, mrmr, perclass_shap_topk E, perclass_shap_topk U, perm, pineda_mi E, pineda_mi U, powershap, random, relieff, rfecv, rus_shap_topk, shap_select, shap_topk.
- Sensitivity arm, outside the families: shap_select_val50.

## 1. Holm-corrected Wilcoxon: cs_svf_global minus each method

These are two-sided tests on dataset means, Holm-corrected within each family, classifier and metric. Significant comparisons are listed with Holm p < .05.

- **matched size, Macro-F1, xgb:** better than perclass_shap_topk@eq E (0.000), pineda_mi@eq E (0.000), random@eq (0.000); worse than none
- **matched size, Macro-F1, rf:** better than anova@eq (0.001), l1_lr@eq (0.010), mi@eq (0.034), mrmr@eq (0.010), perclass_shap_topk@eq E (0.001), perm@eq (0.034), pineda_mi@eq E (0.000), pineda_mi@eq U (0.034), random@eq (0.000), relieff@eq (0.008), rus_shap_topk@eq (0.012); worse than none
- **matched size, Macro-F1, lr:** better than perclass_shap_topk@eq E (0.000), pineda_mi@eq E (0.000), random@eq (0.000); worse than none
- **matched size, Balanced accuracy, xgb:** better than perclass_shap_topk@eq E (0.000), pineda_mi@eq E (0.000), random@eq (0.001); worse than none
- **matched size, Balanced accuracy, rf:** better than anova@eq (0.003), l1_lr@eq (0.000), mi@eq (0.020), mrmr@eq (0.012), perclass_shap_topk@eq E (0.000), perm@eq (0.014), pineda_mi@eq E (0.000), pineda_mi@eq U (0.031), random@eq (0.000), relieff@eq (0.007), rus_shap_topk@eq (0.004); worse than none
- **matched size, Balanced accuracy, lr:** better than perclass_shap_topk@eq E (0.000), pineda_mi@eq E (0.000), random@eq (0.000); worse than none

- **own size, Macro-F1, xgb:** better than cs_svf E (0.035), perclass_shap_topk E (0.004), pineda_mi E (0.004), powershap (0.002), shap_select (0.023); worse than none
- **own size, Macro-F1, rf:** better than perclass_shap_topk E (0.002), pineda_mi E (0.000), powershap (0.000), shap_select (0.023); worse than none
- **own size, Macro-F1, lr:** better than cs_svf E (0.006), perclass_shap_topk E (0.002), pineda_mi E (0.012), powershap (0.001), shap_select (0.005); worse than none
- **own size, Balanced accuracy, xgb:** better than cs_svf E (0.001), perclass_shap_topk E (0.000), pineda_mi E (0.001), powershap (0.005), shap_select (0.044); worse than none
- **own size, Balanced accuracy, rf:** better than cs_svf E (0.000), perclass_shap_topk E (0.000), pineda_mi E (0.000), powershap (0.001), relieff (0.009), shap_select (0.021); worse than none
- **own size, Balanced accuracy, lr:** better than cs_svf E (0.000), perclass_shap_topk E (0.000), pineda_mi E (0.000), shap_select (0.009); worse than none

### 1b. Friedman omnibus test (pre-specified in Section 5 v0.1; added Oct 30, D-022)

Friedman test across methods on dataset means, complete cases only (datasets on which every method in the set completed all 10 folds), per family, classifier and metric. The own-size family is also shown without shap_select, which completed only 13 datasets. Mean rank: 1 is best. Mean ranks are descriptive; no post-hoc rank test is used.

| Family | Metric | Classifier | Methods | Datasets | χ² | p | cs_svf_global mean rank (position) |
|---|---|---|---|---|---|---|---|
| matched size | Macro-F1 | xgb | 15 | 22 | 95.7 | 3.2e-14 | 6.0 (2) |
| matched size | Macro-F1 | rf | 15 | 22 | 114.8 | 6.4e-18 | 4.2 (1) |
| matched size | Macro-F1 | lr | 15 | 22 | 117.0 | 2.5e-18 | 5.7 (1) |
| matched size | Balanced accuracy | xgb | 15 | 22 | 103.5 | 1e-15 | 6.0 (1) |
| matched size | Balanced accuracy | rf | 15 | 22 | 140.3 | 6.2e-23 | 3.9 (1) |
| matched size | Balanced accuracy | lr | 15 | 22 | 126.8 | 3e-20 | 6.1 (4) |
| own size | Macro-F1 | xgb | 23 | 13 | 80.0 | 1.6e-08 | 8.5 (3) |
| own size | Macro-F1 | rf | 23 | 13 | 89.0 | 5e-10 | 6.3 (1) |
| own size | Macro-F1 | lr | 23 | 13 | 94.6 | 5.6e-11 | 8.2 (3) |
| own size | Balanced accuracy | xgb | 23 | 13 | 89.8 | 3.7e-10 | 8.8 (3) |
| own size | Balanced accuracy | rf | 23 | 13 | 115.1 | 1.3e-14 | 5.4 (1) |
| own size | Balanced accuracy | lr | 23 | 13 | 112.3 | 4.2e-14 | 8.5 (5) |
| own size without shap_select | Macro-F1 | xgb | 22 | 22 | 98.2 | 5.9e-12 | 9.0 (5) |
| own size without shap_select | Macro-F1 | rf | 22 | 22 | 116.8 | 2.7e-15 | 6.1 (1) |
| own size without shap_select | Macro-F1 | lr | 22 | 22 | 108.7 | 7.9e-14 | 7.8 (2) |
| own size without shap_select | Balanced accuracy | xgb | 22 | 22 | 122.3 | 2.7e-16 | 9.9 (7) |
| own size without shap_select | Balanced accuracy | rf | 22 | 22 | 162.3 | 7.7e-24 | 5.7 (1) |
| own size without shap_select | Balanced accuracy | lr | 22 | 22 | 131.5 | 5.4e-18 | 7.8 (2) |

## 2. Bayesian signed-rank test (Benavoli et al.; s = 0.5, 50,000 draws)

ROPE .01 is primary; .005 and .02 are sensitivity analyses. Each cell gives P(other better) / P(rope) / P(cs_svf_global better).

| Metric | vs | ROPE | xgb | rf | lr |
|---|---|---|---|---|---|
| Macro-F1 | all | 0.01 (primary) | 0.022 / 0.978 / 0.000 | 0.001 / 0.999 / 0.001 | 0.097 / 0.894 / 0.010 |
| Macro-F1 | all | 0.005 | 0.047 / 0.952 / 0.001 | 0.002 / 0.993 / 0.005 | 0.190 / 0.778 / 0.033 |
| Macro-F1 | all | 0.02 | 0.000 / 1.000 / 0.000 | 0.000 / 0.999 / 0.001 | 0.011 / 0.989 / 0.000 |
| Macro-F1 | shap_topk | 0.01 (primary) | 0.001 / 0.999 / 0.000 | 0.001 / 0.999 / 0.001 | 0.004 / 0.970 / 0.026 |
| Macro-F1 | shap_topk | 0.005 | 0.008 / 0.991 / 0.000 | 0.004 / 0.919 / 0.078 | 0.027 / 0.599 / 0.374 |
| Macro-F1 | shap_topk | 0.02 | 0.000 / 1.000 / 0.000 | 0.000 / 0.999 / 0.001 | 0.001 / 0.999 / 0.000 |
| Macro-F1 | shap_topk@eq | 0.01 (primary) | 0.000 / 1.000 / 0.000 | 0.000 / 0.995 / 0.005 | 0.000 / 1.000 / 0.000 |
| Macro-F1 | shap_topk@eq | 0.005 | 0.000 / 1.000 / 0.000 | 0.000 / 0.989 / 0.011 | 0.000 / 1.000 / 0.000 |
| Macro-F1 | shap_topk@eq | 0.02 | 0.000 / 1.000 / 0.000 | 0.000 / 1.000 / 0.000 | 0.000 / 1.000 / 0.000 |
| Macro-F1 | powershap | 0.01 (primary) | 0.000 / 0.020 / 0.980 | 0.000 / 0.025 / 0.975 | 0.000 / 0.018 / 0.982 |
| Macro-F1 | powershap | 0.005 | 0.000 / 0.002 / 0.998 | 0.000 / 0.000 / 1.000 | 0.000 / 0.003 / 0.997 |
| Macro-F1 | powershap | 0.02 | 0.000 / 0.127 / 0.873 | 0.000 / 0.151 / 0.849 | 0.000 / 0.176 / 0.824 |
| Balanced accuracy | all | 0.01 (primary) | 0.003 / 0.997 / 0.000 | 0.001 / 0.998 / 0.001 | 0.049 / 0.916 / 0.035 |
| Balanced accuracy | all | 0.005 | 0.009 / 0.990 / 0.001 | 0.002 / 0.982 / 0.016 | 0.110 / 0.756 / 0.134 |
| Balanced accuracy | all | 0.02 | 0.000 / 1.000 / 0.000 | 0.000 / 0.999 / 0.001 | 0.006 / 0.994 / 0.001 |
| Balanced accuracy | shap_topk | 0.01 (primary) | 0.001 / 1.000 / 0.000 | 0.001 / 0.999 / 0.001 | 0.001 / 0.999 / 0.000 |
| Balanced accuracy | shap_topk | 0.005 | 0.002 / 0.998 / 0.000 | 0.002 / 0.974 / 0.024 | 0.089 / 0.809 / 0.103 |
| Balanced accuracy | shap_topk | 0.02 | 0.000 / 1.000 / 0.000 | 0.000 / 0.999 / 0.001 | 0.000 / 1.000 / 0.000 |
| Balanced accuracy | shap_topk@eq | 0.01 (primary) | 0.000 / 1.000 / 0.000 | 0.000 / 0.994 / 0.006 | 0.000 / 1.000 / 0.000 |
| Balanced accuracy | shap_topk@eq | 0.005 | 0.000 / 0.994 / 0.006 | 0.000 / 0.978 / 0.022 | 0.002 / 0.998 / 0.001 |
| Balanced accuracy | shap_topk@eq | 0.02 | 0.000 / 1.000 / 0.000 | 0.000 / 1.000 / 0.000 | 0.000 / 1.000 / 0.000 |
| Balanced accuracy | powershap | 0.01 (primary) | 0.000 / 0.184 / 0.816 | 0.000 / 0.256 / 0.744 | 0.000 / 0.154 / 0.845 |
| Balanced accuracy | powershap | 0.005 | 0.000 / 0.007 / 0.993 | 0.000 / 0.012 / 0.988 | 0.002 / 0.027 / 0.971 |
| Balanced accuracy | powershap | 0.02 | 0.000 / 0.439 / 0.561 | 0.000 / 0.450 / 0.550 | 0.000 / 0.307 / 0.693 |

## 3. Wins / ties / losses for cs_svf_global (datasets; a tie is |difference| <= 0.005)

The strongest non-Shapley baseline is the non-Shapley method (own size or @eq; the random control is excluded) with the highest mean macro-F1 for that classifier: xgb l1_lr, rf l1_lr, lr anova.

| Metric | Classifier | vs shap_topk (own) | vs shap_topk@eq | vs powershap | vs strongest non-Shapley |
|---|---|---|---|---|---|
| Macro-F1 | xgb | 2/17/3 | 2/19/1 | 14/8/0 | 3/15/4 |
| Macro-F1 | rf | 7/13/2 | 4/17/1 | 16/6/0 | 8/11/3 |
| Macro-F1 | lr | 7/9/6 | 1/20/1 | 14/7/1 | 6/10/6 |
| Balanced accuracy | xgb | 2/18/2 | 2/20/0 | 15/6/1 | 3/12/7 |
| Balanced accuracy | rf | 5/16/1 | 4/17/1 | 13/9/0 | 6/14/2 |
| Balanced accuracy | lr | 6/10/6 | 3/17/2 | 11/8/3 | 6/8/8 |

Datasets where cs_svf_global loses (difference < -0.005):

- Macro-F1, xgb, vs shap_topk: GCM -0.044, allbp -0.018, micro-mass -0.007
- Macro-F1, xgb, vs shap_topk@eq: allbp -0.007
- Macro-F1, xgb, vs powershap: none
- Macro-F1, xgb, vs l1_lr: GCM -0.057, wine-quality-red -0.016, arrhythmia -0.009, page-blocks -0.009
- Macro-F1, rf, vs shap_topk: GCM -0.050, ecoli -0.009
- Macro-F1, rf, vs shap_topk@eq: wine-quality-red -0.011
- Macro-F1, rf, vs powershap: none
- Macro-F1, rf, vs l1_lr: GCM -0.068, arrhythmia -0.012, ecoli -0.009
- Macro-F1, lr, vs shap_topk: GCM -0.093, allbp -0.013, shuttle -0.011, wine-quality-red -0.009, anneal -0.009, dermatology -0.006
- Macro-F1, lr, vs shap_topk@eq: allbp -0.008
- Macro-F1, lr, vs powershap: shuttle -0.006
- Macro-F1, lr, vs anova: GCM -0.138, allbp -0.041, wine-quality-red -0.013, anneal -0.012, dermatology -0.008, shuttle -0.006
- Balanced accuracy, xgb, vs shap_topk: GCM -0.034, thyroid-new -0.012
- Balanced accuracy, xgb, vs shap_topk@eq: none
- Balanced accuracy, xgb, vs powershap: thyroid-new -0.007
- Balanced accuracy, xgb, vs l1_lr: GCM -0.056, wine-quality-red -0.015, thyroid-new -0.011, page-blocks -0.007, fars -0.006, anneal -0.006, arrhythmia -0.005
- Balanced accuracy, rf, vs shap_topk: GCM -0.048
- Balanced accuracy, rf, vs shap_topk@eq: wine-quality-red -0.007
- Balanced accuracy, rf, vs powershap: none
- Balanced accuracy, rf, vs l1_lr: GCM -0.060, arrhythmia -0.007
- Balanced accuracy, lr, vs shap_topk: GCM -0.093, shuttle -0.016, allbp -0.014, wine-quality-red -0.013, dermatology -0.006, wine-quality-white -0.006
- Balanced accuracy, lr, vs shap_topk@eq: arrhythmia -0.013, allbp -0.012
- Balanced accuracy, lr, vs powershap: wine-quality-red -0.028, arrhythmia -0.015, shuttle -0.007
- Balanced accuracy, lr, vs anova: GCM -0.131, wine-quality-red -0.024, allbp -0.017, dermatology -0.011, wine-quality-white -0.008, page-blocks -0.008, arrhythmia -0.007, shuttle -0.007

## 4. Accuracy loss against all features, and retained fraction

| Classifier | Median | Datasets losing more than .01 | ...more than .02 | ...more than .05 | Worst |
|---|---|---|---|---|---|
| xgb | +0.0000 | 3 | 3 | 0 | GCM -0.0432 |
| rf | +0.0006 | 1 | 1 | 0 | GCM -0.0424 |
| lr | -0.0004 | 4 | 4 | 2 | GCM -0.1411 |

- **Retained fraction (k/p), median over folds:** median 0.630, IQR 0.311–0.948.
  The Oct 24 analysis reported median 0.514; the change to 0.630 comes entirely from the cardiotocography D-014 rerun (0.414, k 14.5 of 35 -> 0.88, k 22 of 25). The other 21 datasets are unchanged.
- **Canonical 'all features kept' count (median fold):** 4 datasets (letter, page-blocks, satimage, thyroid-new).
- **Wide datasets (p ≥ 300, 4):** median 0.207, IQR 0.121–0.266. **Other datasets (18):** median 0.826.

## 5. Pilot (5) vs non-pilot (17): mean macro-F1 difference, cs_svf_global minus other

| vs | Classifier | Pilot | Non-pilot |
|---|---|---|---|
| all | xgb | -0.0148 | -0.0010 |
| all | rf | +0.0034 | +0.0016 |
| all | lr | -0.0486 | +0.0019 |
| shap_topk | xgb | -0.0126 | +0.0019 |
| shap_topk | rf | +0.0001 | +0.0034 |
| shap_topk | lr | -0.0183 | +0.0057 |
| shap_topk@eq | xgb | +0.0052 | +0.0001 |
| shap_topk@eq | rf | +0.0146 | +0.0005 |
| shap_topk@eq | lr | +0.0020 | +0.0008 |
| powershap | xgb | +0.0523 | +0.0314 |
| powershap | rf | +0.0628 | +0.0293 |
| powershap | lr | +0.0513 | +0.0416 |

## 6. Minority-class recall: cs_svf_global vs all features

run.py records minority recall only for imbalanced datasets; the 5 with IR ≤ 3 have none.

- xgb: 0.7032 vs 0.7066 (n = 17); median difference +0.0000; raw Wilcoxon p 0.370
- rf: 0.7132 vs 0.6952 (n = 17); median difference +0.0029; raw Wilcoxon p 0.013
- lr: 0.7412 vs 0.7368 (n = 17); median difference +0.0000; raw Wilcoxon p 0.733

## 7. Stability across the 10 outer folds (feature indices mapped to names per fold)

| Selector | Nogueira median | Jaccard median | Datasets defined |
|---|---|---|---|
| cs_svf_global | 0.801 | 0.920 | 19 |
| shap_topk | 0.321 | 0.656 | 21 |
| shap_topk@eq | 0.792 | 0.904 | 19 |
| powershap | 0.772 | 0.826 | 21 |
| boruta | 0.909 | 0.951 | 17 |
| mrmr@eq | 0.867 | 0.939 | 19 |
| anova@eq | 0.840 | 0.909 | 19 |
| cs_svf U | 0.790 | 0.936 | 19 |

Paired differences, cs_svf_global minus other, on the datasets where both are defined:

- vs shap_topk@eq, nogueira: n 19; difference of medians +0.009; paired median +0.017, mean +0.075, IQR +0.000 to +0.150; better/worse 13/2; raw Wilcoxon p 0.008
- vs shap_topk@eq, jaccard: n 22; difference of medians +0.016; paired median +0.012, mean +0.040, IQR +0.000 to +0.050; better/worse 13/2; raw Wilcoxon p 0.012
- vs shap_topk, nogueira: n 18; difference of medians +0.444; paired median +0.472, mean +0.406, IQR +0.245 to +0.606; better/worse 17/1; raw Wilcoxon p 0.000
- vs shap_topk, jaccard: n 22; difference of medians +0.264; paired median +0.244, mean +0.211, IQR +0.099 to +0.284; better/worse 21/0; raw Wilcoxon p 0.000
- vs powershap, nogueira: n 19; difference of medians +0.004; paired median +0.000, mean +0.004, IQR -0.095 to +0.129; better/worse 8/9; raw Wilcoxon p 0.854
- vs powershap, jaccard: n 22; difference of medians +0.094; paired median +0.055, mean +0.092, IQR -0.046 to +0.181; better/worse 12/7; raw Wilcoxon p 0.040
- vs boruta, nogueira: n 17; difference of medians -0.108; paired median -0.064, mean -0.040, IQR -0.117 to +0.000; better/worse 3/12; raw Wilcoxon p 0.107
- vs boruta, jaccard: n 22; difference of medians -0.030; paired median -0.038, mean -0.047, IQR -0.105 to +0.000; better/worse 3/14; raw Wilcoxon p 0.009

- **Per-class stability (CS-SVF Mode U subsets):** median over datasets of the per-class median 0.763; smallest class 0.714; GCM per-class median 0.473.

Own-size subset size (xgb rows, status ok): median over datasets of the per-dataset median over folds. Wide means p >= 300.

| Group | Datasets | k shap_topk | k cs_svf_global | Retained fraction shap_topk | Retained fraction cs_svf_global |
|---|---|---|---|---|---|
| All | 22 | 23 | 27.5 | 0.555 | 0.630 |
| Wide | 4 | 166 | 72.75 | 0.150 | 0.207 |
| Other | 18 | 17.25 | 15 | 0.666 | 0.826 |

## 8. Fallback frequency

- **Canonical count. CS-SVF per-class fallback (cs_svf, one flag per class per fold): 0 of 1840 class-folds** over 22 datasets. The denominator is 10 folds × the sum of K over the 22 datasets (184 classes); cardiotocography has K = 10 before and after the D-014 rerun, so the rerun does not change it.
- cs_svf_global folds with a single feature (the only case where its fallback could apply): 0 of 220.
- The no-fallback sensitivity analysis is therefore identical to the reported results.
- **Reconciliation with the interim count (Oct 25: 0 of 2,280 class-folds; 0 of 390 global folds).** The interim 390 equals 22 cs_svf_global datasets plus 17 cs_svf_global_raw datasets, × 10 folds. So that count pooled the raw-attribution ablation label (D-011) with the primary label. The interim class-fold total cannot be reproduced exactly from the current files and is superseded by the canonical count above. The pooling matters: cs_svf_global_raw (ablation only, outside every family) falls back in 79 of 1380 class-folds over 17 datasets, against 0 for the contrast method.

## 9. shap-select completion (package defaults, 1 h per-fold budget, D-016)

| Dataset | Status counts (10 folds) |
|---|---|
| GCM | {'error': 10} |
| KDDCup99 | {'error': 10} |
| allbp | {'ok': 10} |
| anneal | {'ok': 10} |
| arrhythmia | {'did_not_finish': 10} |
| cardiotocography | {'ok': 10} |
| covertype | {'error': 10} |
| dermatology | {'ok': 10} |
| dna | {'did_not_finish': 10} |
| ecoli | {'ok': 10} |
| fars | {'error': 10} |
| first-order-theorem-proving | {'ok': 10} |
| gas-drift | {'did_not_finish': 10} |
| letter | {'ok': 10} |
| micro-mass | {'did_not_finish': 10} |
| page-blocks | {'ok': 10} |
| satimage | {'ok': 10} |
| shuttle | {'ok': 9, 'error': 1} |
| thyroid-new | {'ok': 10} |
| wine-quality-red | {'ok': 10} |
| wine-quality-white | {'ok': 10} |
| yeast | {'ok': 10} |

- **Rule: a dataset is usable only if all 10 outer folds are status ok** (the same rule as for every method). Under it, shap-select is usable on 13 datasets: allbp, anneal, cardiotocography, dermatology, ecoli, first-order-theorem-proving, letter, page-blocks, satimage, thyroid-new, wine-quality-red, wine-quality-white, yeast. Its tests use those datasets only.
- **Shuttle** has 9 ok folds and 1 error: repeat 0, fold 3 failed at the selection step for all three classifiers, and no subset was written. The cause is not recorded in the result row. The all-folds rule excludes it. The earlier count of 14 counted any dataset with at least one ok fold, which included shuttle.

- **Sensitivity, shap_select_val50 (50% validation share), median macro-F1 differences:** xgb: val50 minus default +0.0570, cs_svf_global minus val50 +0.0104 (n 8); rf: val50 minus default +0.0541, cs_svf_global minus val50 +0.0151 (n 8); lr: val50 minus default +0.0597, cs_svf_global minus val50 +0.0086 (n 8)

## 10. C-029 non-linear synthetic design (240 cells; pre-registered decision rule)

The rule: claim an advantage over univariate filters only if cs_svf_global's smallest-class recall on I and on V exceeds ANOVA's at matched size by at least 0.05 in at least 2 of 3 q values, with a paired Wilcoxon over cells at p < .05. Below, Δ is the mean over cells of cs_svf_global minus anova@global.

| Block | q | cs_svf_global | anova@global | Δ | Wilcoxon p | Meets |
|---|---|---|---|---|---|---|
| I | 0.01 | 0.019 | 0.079 | -0.060 | 2.5e-05 | no |
| I | 0.05 | 0.027 | 0.104 | -0.077 | 2.3e-06 | no |
| I | 0.2 | 0.073 | 0.150 | -0.077 | 1.9e-05 | no |
| V | 0.01 | 0.233 | 0.163 | +0.071 | 0.024 | yes |
| V | 0.05 | 0.292 | 0.167 | +0.125 | 0.00022 | yes |
| V | 0.2 | 0.358 | 0.204 | +0.154 | 6.2e-06 | yes |
| L | 0.01 | 0.592 | 0.792 | -0.200 | 6.5e-11 | no |
| L | 0.05 | 0.646 | 0.812 | -0.167 | 1.5e-08 | no |
| L | 0.2 | 0.700 | 0.842 | -0.142 | 3e-07 | no |

- **Decision rule: NOT MET.** The q values meeting it are I 0/3 and V 3/3 (L 0/3, which the rule doesn't require).

Mean smallest-class recall by block at q = .05 (matched methods at |cs_svf_global|; own-size rows have no q):

| Method | Size | L | I | V | Shared | Noise selected | n cells ok |
|---|---|---|---|---|---|---|---|
| anova | @global | 0.812 | 0.104 | 0.167 | 0.997 | 5.8 | 240 |
| boruta | own | 0.650 | 0.021 | 0.450 | 0.990 | 1.1 | 240 |
| cs_svf_global | own | 0.646 | 0.027 | 0.292 | 0.965 | 3.7 | 240 |
| cs_svf_global_matched_U | @U | 0.700 | 0.058 | 0.350 | 0.976 | 5.6 | 240 |
| cs_svf_per_class_union | own | 0.675 | 0.052 | 0.317 | 0.969 | 5.6 | 240 |
| gain | @global | 0.571 | 0.071 | 0.354 | 0.683 | 6.8 | 240 |
| mrmr | @global | 0.346 | 0.060 | 0.217 | 0.864 | 4.6 | 240 |
| powershap | @global | 0.608 | 0.019 | 0.183 | 0.932 | 4.6 | 240 |
| powershap | own | 0.512 | 0.029 | 0.108 | 0.833 | 4.5 | 240 |
| raw_global | own | 0.388 | 0.010 | 0.154 | 0.951 | 2.9 | 240 |
| raw_per_class_union | own | 0.500 | 0.054 | 0.229 | 0.949 | 5.7 | 240 |
| shap_select | @global | 0.200 | 0.116 | 0.160 | 0.667 | 4.7 | 125 |
| shap_select | own | 0.048 | 0.024 | 0.016 | 0.400 | 1.8 | 125 |
| shap_topk | @global | 0.521 | 0.033 | 0.188 | 0.883 | 5.0 | 240 |
| shap_topk | own | 0.683 | 0.154 | 0.321 | 0.932 | 11.3 | 240 |

- **Not finished (D-016 budget):** shap_select @global noise 200: 345 rows; shap_select own noise 200: 115 rows.

## 11. Ablations (D-013)

### 11a. Synthetic main design (noise 20 and 200; 5 replicates)

Each row is the variant's global subset at q = .05 (A3 has no q), compared cell by cell with its reference arm on the same cells: default_cpu for A3/A4/A5 and reference_gpu for A7/A8. Δ is the mean over cells of variant minus reference; p is a raw paired Wilcoxon over cells (uncorrected, descriptive).

| Variant | Reference | Cells | Min-class own recall | Δ | p | Signal recall | Δ | Noise selected | Δ | Size |
|---|---|---|---|---|---|---|---|---|---|---|
| A3_pct75 | default_cpu | 360 | 0.430 | -0.075 | 0.005 | 0.683 | -0.088 | 18.239 | +16.433 | 32.8 |
| A3_pct90 | default_cpu | 360 | 0.248 | -0.256 | 1.9e-23 | 0.487 | -0.283 | 3.453 | +1.647 | 13.7 |
| A4_insample | default_cpu | 360 | 0.461 | -0.044 | 0.0014 | 0.709 | -0.062 | 1.186 | -0.619 | 16.8 |
| A5_unbalanced | default_cpu | 360 | 0.587 | +0.082 | 2e-12 | 0.794 | +0.024 | 2.739 | +0.933 | 20.2 |
| A7_B5 | reference_gpu | 360 | 0.417 | -0.075 | 9.1e-14 | 0.706 | -0.052 | 0.969 | -0.614 | 16.7 |
| A7_B20 | reference_gpu | 360 | 0.588 | +0.096 | 4.2e-17 | 0.809 | +0.050 | 3.533 | +1.950 | 21.4 |
| A7_NE200 | reference_gpu | 360 | 0.495 | +0.004 | 0.27 | 0.760 | +0.001 | 1.581 | -0.003 | 18.4 |
| A7_NE1000 | reference_gpu | 360 | 0.492 | +0.000 | 1 | 0.759 | +0.000 | 1.603 | +0.019 | 18.4 |
| A7_alpha01 | reference_gpu | 360 | 0.468 | -0.024 | 0.01 | 0.718 | -0.040 | 1.017 | -0.567 | 17.0 |
| A7_alpha10 | reference_gpu | 360 | 0.521 | +0.030 | 0.00024 | 0.778 | +0.020 | 1.942 | +0.358 | 19.2 |
| A8_rf | reference_gpu | 115 | 0.354 | +0.162 | 1.4e-09 | 0.635 | +0.074 | 4.617 | +3.261 | 17.9 |

A8 (RF surrogate) covers only the 115 δ .5 cells finished before D-017 (the 5 missing δ .5 cells are the replicates of K = 10, IR = 200, noise = 200).

### 11b. Pilot datasets (5; 10 outer folds; run.py fold loop)

Mean over the 5 pilot datasets of the variant minus cs_svf_global; k is the median fold size, averaged over datasets.

| Variant | Classifier | Macro-F1 Δ | Balanced accuracy Δ | k variant | k cs_svf_global |
|---|---|---|---|---|---|
| pct75 | xgb | -0.0415 | -0.0346 | 232.0 | 20.8 |
| pct75 | rf | -0.0280 | -0.0272 | 232.0 | 20.8 |
| pct75 | lr | -0.0162 | -0.0168 | 232.0 | 20.8 |
| pct90 | xgb | -0.1739 | -0.1224 | 226.0 | 20.8 |
| pct90 | rf | -0.1398 | -0.1172 | 226.0 | 20.8 |
| pct90 | lr | -0.1238 | -0.1178 | 226.0 | 20.8 |
| insample | xgb | -0.0048 | -0.0063 | 19.0 | 20.8 |
| insample | rf | -0.0004 | -0.0014 | 19.0 | 20.8 |
| insample | lr | +0.0060 | +0.0096 | 19.0 | 20.8 |
| unbalanced | xgb | +0.0057 | +0.0034 | 23.9 | 20.8 |
| unbalanced | rf | -0.0028 | -0.0058 | 23.9 | 20.8 |
| unbalanced | lr | +0.0037 | +0.0050 | 23.9 | 20.8 |

- Folds: every pilot ablation row is status ok in 75 of 75 dataset × label × classifier files.
- Median fold size per dataset (cs_svf_global / pct75 / pct90 / insample / unbalanced): page-blocks 10 / 3 / 1 / 8 / 10; dermatology 47 / 33 / 13 / 36 / 46; yeast 7 / 2 / 1 / 7 / 7; GCM 33 / 1109 / 1109 / 37 / 46; allbp 7 / 13 / 6 / 6 / 10.
- On GCM, pct75 and pct90 coincide: more than 90% of its features have relevance exactly 0 (never used by a surrogate tree), so both percentiles are 0 and the cutoff keeps every nonzero feature. On the small datasets the percentile cutoffs keep 1–3 features. A fixed percentile therefore ties the subset size to p and to the zero mass, not to the evidence, which is what the shadow test replaces.

## 12. Still to add (placeholders)

- Isolated re-timing, with selection and training time separated.

