# Review arm B4: shadow-stopped sample-pooled mean |SHAP| (Nov 18, 2026)

Evaluation only; descriptive, raw p-values unless marked Holm.

## Synthetic main design (CPU, paired with the CPU default CS-SVF run)

Diff = CS-SVF minus pooled arm; p over cells / over configurations; cells CS-SVF higher / lower.

| q | Arm | Cells | Own recall CS-SVF / pooled (diff; p; hi/lo) | Signal recall | Noise selected | Size |
|---|---|---|---|---|---|---|
| 0.01 | pooled_prior | 360 | 0.461 / 0.369 (+0.092; 1.1e-11 / 5.5e-08; 105/19) | 0.740 / 0.668 (+0.072; 6.5e-33 / 1.3e-12; 229/28) | 1.183 / 0.600 (+0.583; 1.6e-14 / 7.7e-09; 134/39) | 17.561 / 15.361 (+2.200; 5.6e-38 / 6.6e-13; 261/36) |
| 0.01 | pooled_prior_matched | 360 | 0.461 / 0.452 (+0.009; 0.21 / 0.33; 37/28) | 0.740 / 0.730 (+0.011; 2.6e-08 / 8.4e-06; 90/32) | 1.183 / 1.392 (-0.208; 5.9e-08 / 4.4e-06; 32/90) | 17.561 / 17.561 (+0.000; 1 / 1; 0/0) |
| 0.01 | pooled_equal | 360 | 0.461 / 0.365 (+0.096; 4.3e-12 / 1.3e-08; 110/19) | 0.740 / 0.668 (+0.073; 1.2e-32 / 2.5e-12; 234/30) | 1.183 / 0.592 (+0.592; 8.5e-15 / 1.2e-08; 135/40) | 17.561 / 15.333 (+2.228; 1.2e-38 / 6.4e-13; 263/38) |
| 0.05 | pooled_prior | 360 | 0.505 / 0.423 (+0.081; 2.2e-10 / 3.7e-07; 96/20) | 0.771 / 0.711 (+0.060; 6.1e-29 / 3.3e-12; 210/29) | 1.806 / 1.061 (+0.744; 3.6e-17 / 6.3e-10; 160/50) | 18.792 / 16.689 (+2.103; 2.4e-35 / 8.4e-13; 249/43) |
| 0.05 | pooled_prior_matched | 360 | 0.505 / 0.487 (+0.018; 0.05 / 0.092; 46/30) | 0.771 / 0.757 (+0.014; 7.2e-09 / 7.1e-06; 107/37) | 1.806 / 2.075 (-0.269; 2e-09 / 3.8e-06; 37/107) | 18.792 / 18.792 (+0.000; 1 / 1; 0/0) |
| 0.05 | pooled_equal | 360 | 0.505 / 0.419 (+0.085; 1.3e-09 / 1.3e-07; 102/22) | 0.771 / 0.710 (+0.061; 8.2e-29 / 1.3e-11; 217/34) | 1.806 / 1.053 (+0.753; 5.4e-17 / 5.9e-10; 162/52) | 18.792 / 16.656 (+2.136; 7.1e-37 / 3.5e-13; 255/43) |
| 0.2 | pooled_prior | 360 | 0.608 / 0.531 (+0.078; 7.3e-09 / 3.1e-07; 101/31) | 0.817 / 0.771 (+0.046; 7.6e-19 / 4.3e-09; 177/40) | 4.522 / 3.531 (+0.992; 6.9e-11 / 9.3e-08; 192/89) | 22.483 / 20.444 (+2.039; 8.2e-23 / 4.4e-11; 229/75) |
| 0.2 | pooled_prior_matched | 360 | 0.608 / 0.590 (+0.019; 0.051 / 0.12; 68/49) | 0.817 / 0.802 (+0.014; 1.1e-06 / 6.4e-05; 123/55) | 4.522 / 4.836 (-0.314; 8.1e-08 / 1.2e-05; 55/123) | 22.483 / 22.483 (+0.000; 1 / 1; 0/0) |
| 0.2 | pooled_equal | 360 | 0.608 / 0.529 (+0.080; 1.5e-08 / 2.1e-07; 104/32) | 0.817 / 0.769 (+0.048; 1.4e-19 / 7.1e-10; 182/41) | 4.522 / 3.503 (+1.019; 3.9e-12 / 1.8e-08; 194/92) | 22.483 / 20.383 (+2.100; 2.7e-25 / 5.4e-12; 235/77) |

## Real benchmark: 22 of 22 datasets complete

Datasets: anneal, arrhythmia, letter, page-blocks, dermatology, ecoli, yeast, satimage, GCM, KDDCup99, cardiotocography, first-order-theorem-proving, gas-drift, micro-mass, covertype, wine-quality-white, dna, fars, thyroid-new, shuttle, wine-quality-red, allbp

### Accuracy, CS-SVF minus pooled arm (dataset means over 10 folds)

| Metric | Classifier | n | Mean | Median | W/T/L (tie .005) | Worst / best | p | Holm p (6) | P(pooled better / ROPE .01 / CS-SVF better) |
|---|---|---|---|---|---|---|---|---|---|
| macro_f1 | xgb | 22 | +0.0040 | +0.0015 | 7/14/1 | -0.005 / +0.020 | 0.0182 | 0.0729 | 0.000 / 1.000 / 0.000 |
| macro_f1 | rf | 22 | +0.0043 | +0.0024 | 7/15/0 | -0.004 / +0.020 | 0.00464 | 0.0278 | 0.000 / 1.000 / 0.000 |
| macro_f1 | lr | 22 | +0.0066 | +0.0017 | 9/11/2 | -0.011 / +0.063 | 0.0182 | 0.0729 | 0.000 / 0.992 / 0.008 |
| balanced_acc | xgb | 22 | +0.0039 | +0.0002 | 7/14/1 | -0.006 / +0.026 | 0.0385 | 0.077 | 0.000 / 0.999 / 0.001 |
| balanced_acc | rf | 22 | +0.0028 | +0.0008 | 6/16/0 | -0.004 / +0.017 | 0.011 | 0.0549 | 0.000 / 1.000 / 0.000 |
| balanced_acc | lr | 22 | +0.0001 | +0.0000 | 6/10/6 | -0.024 / +0.022 | 0.865 | 0.865 | 0.000 / 1.000 / 0.000 |

- **Subset size (median fold k):** median retained fraction CS-SVF 0.630, pooled 0.561; pooled larger on 1, smaller on 15 datasets. Per dataset: anneal 14 vs 9; arrhythmia 54 vs 32; letter 16 vs 16; page-blocks 10 vs 9; dermatology 47 vs 33.5; ecoli 5 vs 5; yeast 7 vs 7; satimage 36 vs 36; GCM 33 vs 37; KDDCup99 55 vs 43; cardiotocography 22 vs 18.5; first-order-theorem-proving 50 vs 34; gas-drift 123 vs 110.5; micro-mass 392 vs 240; covertype 47 vs 22; wine-quality-white 10 vs 8; dna 91.5 vs 51.5; fars 36 vs 16; thyroid-new 5 vs 5; shuttle 7 vs 7; wine-quality-red 6 vs 5; allbp 7 vs 6

### Stability across the 10 outer folds (names per fold)

| Selector | Nogueira median | Jaccard median | Datasets defined |
|---|---|---|---|
| cs_svf_global | 0.801 | 0.920 | 19 |
| pooled_shadow | 0.779 | 0.908 | 19 |
| shap_topk | 0.321 | 0.656 | 21 |
- CS-SVF minus pooled_shadow, nogueira: n 19, paired median +0.000, higher/lower 9/9, raw p 0.799
- CS-SVF minus pooled_shadow, jaccard: n 22, paired median +0.018, higher/lower 13/5, raw p 0.196
- CS-SVF minus shap_topk, nogueira: n 18, paired median +0.472, higher/lower 17/1, raw p 7.63e-05
- CS-SVF minus shap_topk, jaccard: n 22, paired median +0.244, higher/lower 21/0, raw p 9.54e-07
- pooled minus SHAP top-k (own size), nogueira: n 18, paired median +0.457, higher/lower 18/0, raw p 7.63e-06

