# analysis_final_v2: additions from the Oct 25, 2026 code review

These items are added to the v2 analysis and the isolated re-timing. They change no method or result file.

## Fallback reporting
- Report the CS-SVF empty-class fallback frequency per dataset and class. The source is the per-fold subset files, `results_full/<id>/subsets/cs_svf_r*_f*.json`, key `fallback`, one flag per class.
  - Interim count on Oct 25: 0 of 2,280 class-folds across the 22 datasets.
- For `cs_svf_global` the fallback is "nothing passes BH, keep the argmax". It can be detected as |S| = 1 with no feature passing.
  - Interim: no fold has |S| = 1 (0 of 390 folds).
- **No-fallback sensitivity.** Re-threshold the stored resamples without the fallback: an empty class contributes nothing. Then report how many subsets change.
  - The per-fold relevance resamples are not stored in results_full, only the subsets.
  - So this needs either a refit, or simply a statement: with 0 fallbacks the no-fallback subsets are identical to the reported ones.

## Isolated re-timing (D-013a)
- Fixed `--n-jobs 4`, with the laptop otherwise idle.
- Record with every timing:
  - the thread count (`n_jobs`, plus OMP/MKL thread environment variables);
  - the CPU model and logical core count;
  - the Python, numpy, scikit-learn, xgboost, shap, powershap and shap-select versions;
  - the device (CPU; GPU timing is an optional extra column only).
- For CS-SVF and the SHAP baselines, also record the number of trees used per surrogate fit (`n_trees` after early stopping).
- Report selection time separately from downstream training time, per classifier.

## Statistics (already planned, restated)
- Use the full Holm family over every method run, including Powershap, shap-select and self-sized shap_topk. No Nemenyi.
- Macro-F1 and balanced accuracy are co-primary.
- Report wins/ties/losses against shap_topk and the strongest non-Shapley baseline.
- Bayesian ROPE .01 is primary, with .005 and .02 as sensitivity analyses.
- Use one canonical "all features kept" count, taken on the median fold.
- Report pilot and non-pilot datasets separately.
- Report Nogueira and Jaccard stability together, with the full paired-difference distribution. Report per-class stability for the smallest class and for GCM.
- Keep Boruta and RFECV (own size) in a family separate from the matched-size rankers, in every table.
