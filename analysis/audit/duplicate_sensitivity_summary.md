# Duplicate-row sensitivity analysis (forensic audit finding M2)

*Evaluation only, retrospective. `analysis/audit/duplicate_sensitivity.py`. Every fold re-scored on the test instances without an exact feature copy in its training data; nothing re-split, re-selected or refitted. Reading rules R1 to R3 are in the script's docstring and were written before the run.*

- Archive check: largest |score recomputed from the archive on all test rows − stored benchmark score| = 0.0000.
- Largest |Holm p recomputed from the archive on all rows − benchmark Holm p| = 0.0000.
- Datasets with removed test rows: wine-quality-white (29.1%), wine-quality-red (23.9%), first-order-theorem-proving (15.0%), fars (11.5%), letter (9.5%), dna (8.8%), yeast (3.0%), allbp (2.3%), anneal (2.2%), page-blocks (2.0%), cardiotocography (0.9%), KDDCup99 (0.0%).
- Folds where the unique test rows miss at least one class: 0.

**R1.** Cells with CS-SVF significantly worse on unique rows: 0 of 216.

**R2, powershap.** Significant cells in favour of CS-SVF: 5 of 6 on unique rows, 5 of 6 on all rows.
**R2, shap_select.** Significant cells in favour of CS-SVF: 4 of 6 on unique rows, 6 of 6 on all rows.

**R3.** Cells whose significance at Holm p < .05 differs between unique rows and all rows: 3 of 216.

| Family | Metric | Classifier | Comparator | Holm p, all rows | Holm p, unique rows | Mean diff, unique rows |
|---|---|---|---|---|---|---|
| own size | macro_f1 | xgb | shap_select | 0.023 | 0.062 | +0.1286 |
| own size | balanced_acc | xgb | shap_select | 0.044 | 0.083 | +0.1009 |
| own size | balanced_acc | rf | mi | 0.052 | 0.040 | +0.0056 |
