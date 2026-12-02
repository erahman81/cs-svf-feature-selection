# Powershap under shap 0.45.1 vs the benchmark run under shap 0.51.0 (audit item 5)

Evaluation only. Own-size family, two-sided Wilcoxon on dataset means, Holm per classifier and metric, exactly as analysis_final_v2 section 1; only the Powershap rows are swapped (E8 -> E18).

- Reproduces analysis_final_v2 for the shap 0.51 rows: True.
- cs_svf_global significantly better than Powershap (Holm p < .05): shap 0.51 in 5 of 6 cells; shap 0.45.1 in 5 of 6 cells.
- Fold subsets (xgb rows, 220 folds): identical in 80; median Jaccard 0.896, min 0.000.

| metric | classifier | n | median diff 0.51 | Holm p 0.51 | median diff 0.45.1 | wins/losses 0.45.1 | Holm p 0.45.1 |
|---|---|---|---|---|---|---|---|
| macro_f1 | xgb | 22 | +0.0218 | 0.0010 | +0.0184 | 18/2 | 0.0023 |
| macro_f1 | rf | 22 | +0.0186 | 0.0001 | +0.0158 | 19/1 | 0.0002 |
| macro_f1 | lr | 22 | +0.0324 | 0.0010 | +0.0215 | 19/1 | 0.0006 |
| balanced_acc | xgb | 22 | +0.0140 | 0.0006 | +0.0105 | 15/4 | 0.0051 |
| balanced_acc | rf | 22 | +0.0105 | 0.0009 | +0.0101 | 18/2 | 0.0009 |
| balanced_acc | lr | 22 | +0.0073 | 0.2174 | +0.0042 | 14/6 | 0.3867 |
