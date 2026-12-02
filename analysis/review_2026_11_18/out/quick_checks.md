# Review checks B1-B3 (Nov 18, 2026)

Evaluation only, from stored outputs. Retrospective and descriptive.

## B1. Primary tests on the 17 non-pilot datasets

Significant Holm cells (p_holm < .05) per family: all 22 datasets against the 17 non-pilot datasets.

| Family | Metric | Classifier | CS-SVF better (22) | CS-SVF worse (22) | CS-SVF better (17) | CS-SVF worse (17) |
|---|---|---|---|---|---|---|
| matched size | macro_f1 | xgb | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none |
| matched size | macro_f1 | rf | anova@eq, l1_lr@eq, mi@eq, mrmr@eq, perclass_shap_topk@eq E, perm@eq, pineda_mi@eq E, pineda_mi@eq U, random@eq, relieff@eq, rus_shap_topk@eq | none | anova@eq, perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none |
| matched size | macro_f1 | lr | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq, rus_shap_topk@eq | none |
| matched size | balanced_acc | xgb | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none |
| matched size | balanced_acc | rf | anova@eq, l1_lr@eq, mi@eq, mrmr@eq, perclass_shap_topk@eq E, perm@eq, pineda_mi@eq E, pineda_mi@eq U, random@eq, relieff@eq, rus_shap_topk@eq | none | anova@eq, l1_lr@eq, mi@eq, perclass_shap_topk@eq E, pineda_mi@eq E, random@eq, rus_shap_topk@eq | none |
| matched size | balanced_acc | lr | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none | perclass_shap_topk@eq E, pineda_mi@eq E, random@eq | none |
| own size | macro_f1 | xgb | cs_svf E, perclass_shap_topk E, pineda_mi E, powershap, shap_select | none | perclass_shap_topk E, pineda_mi E, powershap | none |
| own size | macro_f1 | rf | perclass_shap_topk E, pineda_mi E, powershap, shap_select | none | boruta, perclass_shap_topk E, pineda_mi E, powershap, rus_shap_topk | none |
| own size | macro_f1 | lr | cs_svf E, perclass_shap_topk E, pineda_mi E, powershap, shap_select | none | cs_svf E, perclass_shap_topk E, pineda_mi E, powershap | none |
| own size | balanced_acc | xgb | cs_svf E, perclass_shap_topk E, pineda_mi E, powershap, shap_select | none | cs_svf E, perclass_shap_topk E, pineda_mi E | none |
| own size | balanced_acc | rf | cs_svf E, perclass_shap_topk E, pineda_mi E, powershap, relieff, shap_select | none | cs_svf E, perclass_shap_topk E, pineda_mi E, powershap, random | none |
| own size | balanced_acc | lr | cs_svf E, perclass_shap_topk E, pineda_mi E, shap_select | none | cs_svf E, perclass_shap_topk E, pineda_mi E, random | none |

## B2. Synthetic tests with the configuration as the unit

| Comparison | Metric | q | Cells | Configurations | Mean Δ | p (cells) | p (configurations) | Configs higher / lower |
|---|---|---|---|---|---|---|---|---|
| Table 10: A3_pct75 vs default_cpu | min_class_own_recall | 0.05 | 360 | 72 | -0.075 | 0.005 | 0.3 | 38 / 31 |
| Table 10: A3_pct75 vs default_cpu | signal_recall | 0.05 | 360 | 72 | -0.088 | 1.8e-07 | 0.063 | 38 / 32 |
| Table 10: A3_pct75 vs default_cpu | n_noise_selected | 0.05 | 360 | 72 | +16.433 | 9.5e-34 | 2.2e-06 | 41 / 26 |
| Table 10: A3_pct90 vs default_cpu | min_class_own_recall | 0.05 | 360 | 72 | -0.256 | 1.9e-23 | 2.5e-06 | 23 / 45 |
| Table 10: A3_pct90 vs default_cpu | signal_recall | 0.05 | 360 | 72 | -0.283 | 9.3e-35 | 1.6e-07 | 20 / 46 |
| Table 10: A3_pct90 vs default_cpu | n_noise_selected | 0.05 | 360 | 72 | +1.647 | 6.8e-05 | 0.87 | 22 / 45 |
| Table 10: A4_insample vs default_cpu | min_class_own_recall | 0.05 | 360 | 72 | -0.044 | 0.0014 | 0.00028 | 14 / 35 |
| Table 10: A4_insample vs default_cpu | signal_recall | 0.05 | 360 | 72 | -0.062 | 1.6e-28 | 8.4e-11 | 6 / 54 |
| Table 10: A4_insample vs default_cpu | n_noise_selected | 0.05 | 360 | 72 | -0.619 | 3e-13 | 8.2e-08 | 11 / 50 |
| Table 10: A5_unbalanced vs default_cpu | min_class_own_recall | 0.05 | 360 | 72 | +0.082 | 2e-12 | 8.4e-09 | 46 / 2 |
| Table 10: A5_unbalanced vs default_cpu | signal_recall | 0.05 | 360 | 72 | +0.024 | 4.9e-15 | 1.2e-09 | 50 / 1 |
| Table 10: A5_unbalanced vs default_cpu | n_noise_selected | 0.05 | 360 | 72 | +0.933 | 8.2e-19 | 4.4e-09 | 45 / 7 |
| Table 10: A7_B5 vs reference_gpu | min_class_own_recall | 0.05 | 360 | 72 | -0.075 | 9.1e-14 | 1.1e-08 | 4 / 49 |
| Table 10: A7_B5 vs reference_gpu | signal_recall | 0.05 | 360 | 72 | -0.052 | 4.1e-28 | 2.4e-11 | 3 / 59 |
| Table 10: A7_B5 vs reference_gpu | n_noise_selected | 0.05 | 360 | 72 | -0.614 | 1.6e-17 | 6.2e-08 | 16 / 45 |
| Table 10: A7_B20 vs reference_gpu | min_class_own_recall | 0.05 | 360 | 72 | +0.096 | 4.2e-17 | 5.1e-10 | 52 / 2 |
| Table 10: A7_B20 vs reference_gpu | signal_recall | 0.05 | 360 | 72 | +0.050 | 4.9e-34 | 3.5e-12 | 64 / 0 |
| Table 10: A7_B20 vs reference_gpu | n_noise_selected | 0.05 | 360 | 72 | +1.950 | 7.6e-39 | 7.6e-13 | 68 / 0 |
| Table 10: A7_NE200 vs reference_gpu | min_class_own_recall | 0.05 | 360 | 72 | +0.004 | 0.27 | 0.23 | 5 / 2 |
| Table 10: A7_NE200 vs reference_gpu | signal_recall | 0.05 | 360 | 72 | +0.001 | 0.27 | 0.14 | 7 / 3 |
| Table 10: A7_NE200 vs reference_gpu | n_noise_selected | 0.05 | 360 | 72 | -0.003 | 0.95 | 0.83 | 13 / 11 |
| Table 10: A7_NE1000 vs reference_gpu | min_class_own_recall | 0.05 | 360 | 72 | +0.000 | 1 | 1 | 1 / 1 |
| Table 10: A7_NE1000 vs reference_gpu | signal_recall | 0.05 | 360 | 72 | +0.000 | 0.47 | 0.5 | 2 / 1 |
| Table 10: A7_NE1000 vs reference_gpu | n_noise_selected | 0.05 | 360 | 72 | +0.019 | 0.24 | 0.29 | 6 / 5 |
| Table 10: A7_alpha01 vs reference_gpu | min_class_own_recall | 0.05 | 360 | 72 | -0.024 | 0.01 | 0.027 | 13 / 25 |
| Table 10: A7_alpha01 vs reference_gpu | signal_recall | 0.05 | 360 | 72 | -0.040 | 5.3e-21 | 4e-07 | 7 / 39 |
| Table 10: A7_alpha01 vs reference_gpu | n_noise_selected | 0.05 | 360 | 72 | -0.567 | 7.9e-14 | 5.6e-07 | 13 / 42 |
| Table 10: A7_alpha10 vs reference_gpu | min_class_own_recall | 0.05 | 360 | 72 | +0.030 | 0.00024 | 0.0053 | 25 / 11 |
| Table 10: A7_alpha10 vs reference_gpu | signal_recall | 0.05 | 360 | 72 | +0.020 | 3.4e-11 | 3.3e-05 | 38 / 15 |
| Table 10: A7_alpha10 vs reference_gpu | n_noise_selected | 0.05 | 360 | 72 | +0.358 | 1.3e-08 | 6.7e-07 | 50 / 10 |
| Table 10: A8_rf vs reference_gpu | min_class_own_recall | 0.05 | 115 | 23 | +0.162 | 1.4e-09 | 8.2e-05 | 20 / 1 |
| Table 10: A8_rf vs reference_gpu | signal_recall | 0.05 | 115 | 23 | +0.074 | 3.1e-11 | 0.00018 | 20 / 2 |
| Table 10: A8_rf vs reference_gpu | n_noise_selected | 0.05 | 115 | 23 | +3.261 | 1.5e-14 | 0.0001 | 20 / 2 |
| A2: contrast vs raw, global subset | min_class_own_recall | 0.01 | 360 | 72 | +0.218 | 2.3e-31 | 1.2e-11 | 60 / 2 |
| A2: contrast vs raw, global subset | min_class_own_recall | 0.05 | 360 | 72 | +0.221 | 3.3e-31 | 9.9e-12 | 62 / 2 |
| A2: contrast vs raw, global subset | min_class_own_recall | 0.2 | 360 | 72 | +0.216 | 9.3e-30 | 7.9e-12 | 63 / 4 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_I | 0.01 | 240 | 48 | -0.060 | 2.5e-05 | 0.0012 | 4 / 18 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_I | 0.05 | 240 | 48 | -0.077 | 2.3e-06 | 0.00053 | 6 / 21 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_I | 0.2 | 240 | 48 | -0.077 | 1.9e-05 | 0.003 | 8 / 22 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_V | 0.01 | 240 | 48 | +0.071 | 0.024 | 0.024 | 21 / 7 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_V | 0.05 | 240 | 48 | +0.125 | 0.00022 | 0.0005 | 25 / 5 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_V | 0.2 | 240 | 48 | +0.154 | 6.2e-06 | 3.4e-05 | 26 / 4 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_L | 0.01 | 240 | 48 | -0.200 | 6.5e-11 | 4.9e-06 | 1 / 29 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_L | 0.05 | 240 | 48 | -0.167 | 1.5e-08 | 1.8e-06 | 1 / 30 |
| Nonlinear: CS-SVF vs ANOVA at matched size | min_L | 0.2 | 240 | 48 | -0.142 | 3e-07 | 5.9e-06 | 1 / 27 |

## B3. Table 10 reference rows (q = .05)

| Row | Cells | Smallest-class own recall | Signal recall | Noise selected | Mean size | Size Δ | Size p |
|---|---|---|---|---|---|---|---|
| default_cpu (all cells) | 360 | 0.505 | 0.771 | 1.81 | 18.8 |  |  |
| A3_pct75 | 360 | 0.430 | 0.683 | 18.24 | 32.8 | +14.0 | 2.8e-19 |
| A3_pct90 | 360 | 0.248 | 0.487 | 3.45 | 13.7 | -5.1 | 1.1e-12 |
| A4_insample | 360 | 0.461 | 0.709 | 1.19 | 16.8 | -2.0 | 1.3e-32 |
| A5_unbalanced | 360 | 0.587 | 0.794 | 2.74 | 20.2 | +1.4 | 1.7e-25 |
| reference_gpu (all cells) | 360 | 0.492 | 0.759 | 1.58 | 18.4 |  |  |
| A7_B5 | 360 | 0.417 | 0.706 | 0.97 | 16.7 | -1.7 | 2.4e-33 |
| A7_B20 | 360 | 0.588 | 0.809 | 3.53 | 21.4 | +3.0 | 1.9e-49 |
| A7_NE200 | 360 | 0.495 | 0.760 | 1.58 | 18.4 | +0.0 | 0.75 |
| A7_NE1000 | 360 | 0.492 | 0.759 | 1.60 | 18.4 | +0.0 | 0.15 |
| A7_alpha01 | 360 | 0.468 | 0.718 | 1.02 | 17.0 | -1.4 | 7.6e-22 |
| A7_alpha10 | 360 | 0.521 | 0.778 | 1.94 | 19.2 | +0.8 | 1.1e-15 |
| reference_gpu on the A8 cells | 115 | 0.191 | 0.561 | 1.36 | 13.4 |  |  |
| A8_rf | 115 | 0.354 | 0.635 | 4.62 | 17.9 | +4.6 | 1.3e-16 |
