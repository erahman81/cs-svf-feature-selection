# E15 isolated re-timing (D-021)

*Descriptive timings on one machine (i7-11800H, 8 threads, one process at a time, otherwise idle), repeat 0, folds 0-4. Selection time is the selector fit only; training time is XGBoost on the selected subset. No complexity or scalability claim. Benchmark medians are the same 5 folds from results_full, measured under contention.*

| Dataset | Method | Folds ok | Selection median s (min-max) | Benchmark median s | XGB train median s | k median | Same subset as benchmark |
|---|---|---|---|---|---|---|---|
| ecoli | cs_svf_global | 5/5 | 2.0 (1.6-2.5) | 2.4 | 0.13 | 5 | 5/5 |
| ecoli | shap_topk | 5/5 | 6.2 (6.2-7.0) | 5.9 | 0.14 | 7 | 5/5 |
| ecoli | boruta | 5/5 | 2.9 (2.8-3.0) | 2.6 | 0.15 | 5 | 5/5 |
| ecoli | mrmr | 5/5 | 6.1 (5.7-6.2) | 5.6 | 0.14 | 7 | 5/5 |
| ecoli | powershap | 5/5 | 2.4 (2.2-4.2) | 3.5 | 0.12 | 5 | 5/5 |
| ecoli | shap_select | 5/5 | 5.0 (4.8-6.1) | 6.4 | 0.16 | 2 | 5/5 |
| ecoli | all | 5/5 | 0.0 (0.0-0.0) | 0.0 | 0.15 | 7 | 5/5 |
| cardiotocography | cs_svf_global | 5/5 | 15.3 (14.9-17.2) | 25.5 | 0.70 | 22 | 5/5 |
| cardiotocography | shap_topk | 5/5 | 7.8 (7.6-9.0) | 11.1 | 0.65 | 19 | 5/5 |
| cardiotocography | boruta | 5/5 | 8.3 (3.7-31.7) | 13.6 | 0.70 | 22 | 5/5 |
| cardiotocography | mrmr | 5/5 | 6.7 (6.7-6.9) | 11.1 | 0.71 | 25 | 5/5 |
| cardiotocography | powershap | 5/5 | 11.6 (9.8-19.8) | 18.6 | 0.61 | 15 | 5/5 |
| cardiotocography | shap_select | 5/5 | 90.0 (84.0-92.8) | 125.8 | 0.59 | 7 | 3/5 |
| cardiotocography | all | 5/5 | 0.0 (0.0-0.0) | 0.0 | 0.73 | 25 | 5/5 |
| letter | cs_svf_global | 5/5 | 618.5 (611.7-635.7) | 1106.2 | 3.67 | 16 | 5/5 |
| letter | shap_topk | 5/5 | 79.6 (75.6-80.0) | 142.3 | 3.59 | 16 | 5/5 |
| letter | boruta | 5/5 | 8.4 (8.2-8.6) | 15.1 | 3.69 | 16 | 5/5 |
| letter | mrmr | 5/5 | 10.0 (9.8-10.6) | 12.3 | 3.66 | 16 | 5/5 |
| letter | powershap | 5/5 | 176.7 (175.6-179.2) | 400.4 | 3.64 | 16 | 5/5 |
| letter | shap_select | 5/5 | 41.2 (40.5-41.5) | 66.3 | 3.61 | 14 | 5/5 |
| letter | all | 5/5 | 0.0 (0.0-0.0) | 0.0 | 3.66 | 16 | 5/5 |
| micro-mass | cs_svf_global | 5/5 | 62.6 (59.8-65.6) | 68.9 | 2.40 | 387 | 5/5 |
| micro-mass | shap_topk | 5/5 | 13.8 (13.2-14.9) | 16.4 | 1.82 | 260 | 5/5 |
| micro-mass | boruta | 5/5 | 28.7 (28.5-30.0) | 30.4 | 1.25 | 140 | 5/5 |
| micro-mass | mrmr | 5/5 | 11.5 (11.5-11.8) | 11.3 | 6.30 | 1300 | 5/5 |
| micro-mass | powershap | 5/5 | 96.2 (66.5-196.6) | 124.4 | 0.59 | 41 | 5/5 |
| micro-mass | all | 5/5 | 0.0 (0.0-0.0) | 0.0 | 6.25 | 1300 | 5/5 |
| GCM | cs_svf_global | 5/5 | 281.2 (272.1-316.7) | 435.3 | 0.27 | 34 | 4/5 |
| GCM | shap_topk | 5/5 | 70.7 (38.4-74.1) | 79.2 | 2.40 | 804 | 5/5 |
| GCM | boruta | 5/5 | 32.7 (32.4-32.9) | 35.3 | 0.29 | 48 | 5/5 |
| GCM | mrmr | 5/5 | 11.0 (11.0-11.1) | 12.8 | 43.14 | 12048 | 5/5 |
| GCM | powershap | 5/5 | 1316.2 (786.9-2072.4) | 1773.6 | 0.23 | 10 | 5/5 |
| GCM | all | 5/5 | 0.0 (0.0-0.0) | 0.0 | 67.19 | 16063 | 5/5 |

Shap-select was not run on micro-mass and GCM (it never completed there in the benchmark; D-021).

**Subset mismatches with the benchmark (same seeds):**
- GCM cs_svf_global, fold 1: 34 features vs 33 in the benchmark, all 33 shared. Macro-F1 .536 vs .583 (38 test samples). The timing runs used 8 threads, while the benchmark used 4 (`scripts/queues/queue_full.ps1:63`, `--n-jobs 4`). The difference is consistent with possible thread-count-dependent non-determinism in histogram boosting. This is not verified: exact reproduction would need that fold rerun with 4 threads.
- cardiotocography shap_select, folds 1 and 2: 9 vs 8 and 7 vs 8 features (7 and 5 shared). Shap-select's internal fitting differs between runs.
- All other 31 dataset x method cells match the benchmark on all 5 folds.
- The benchmark results stay as reported. These runs are for timing only.
