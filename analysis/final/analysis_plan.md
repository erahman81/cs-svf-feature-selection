# Final 22-dataset analysis: retrospective analysis plan

*Written Oct 24, 2026, before the tests below were run. It is retrospective, not confirmatory: the five pilot datasets informed method decisions, and interim results on 20 datasets had already been inspected when this plan was fixed (see the concept log, D-010 step 4).*

## Primary method and endpoint
- **Primary method:** `cs_svf_global`, the equal-weight global CS-SVF subset at q = 0.05 (rule (b), C-018).
- **Primary endpoint:** macro-F1, the mean over the 10 outer folds (5-fold × 2 repeats), per classifier (XGBoost, random forest, logistic regression). Results are never averaged across classifiers.
- **Inferential unit:** the dataset (N = 22).

## Comparison set (manifest)
| Label | What it is |
|---|---|
| all | all features |
| cs_svf U | per-class CS-SVF union (Mode U) |
| shap_topk@eq | mean-\|SHAP\| top-k at the size of cs_svf_global |
| perclass_shap_topk@eq U | per-class SHAP top-k union at the same size |
| gain@eq | XGBoost gain top-k, same size |
| mrmr@eq | mRMR, same size |
| anova@eq | ANOVA F, same size |
| relieff@eq | ReliefF, same size |
| l1_lr@eq | L1 logistic regression, same size |
| boruta | Boruta at its own size |
| rfecv | RFECV at its own size |
| random@eq | random subset, same size |

## Tests
1. **Friedman test** over cs_svf_global plus the 12 selectors, per classifier, with the Nemenyi critical difference at α = 0.05.
2. **Wilcoxon signed-rank tests** of cs_svf_global against each of the 12, two-sided, Holm-corrected within each classifier.
3. **Bayesian signed-rank test** (Benavoli et al., 2017) of cs_svf_global against `all` and against `shap_topk@eq`. It uses a Dirichlet process with prior strength 0.5 on a pseudo-observation at 0, with 50,000 posterior samples. The ROPE (region of practical equivalence) is ±0.005, ±0.01 and ±0.02 macro-F1. The test reports P(left) (the other selector is better), P(rope) (practically equivalent) and P(right) (cs_svf_global is better).

## Descriptive tables
- **Per dataset:** macro-F1 loss of cs_svf_global against all features, per classifier.
- **Retained fraction:** k/p as the median over folds per dataset. The table reports the median and IQR across datasets, and the same for wide datasets (p ≥ 300) separately.
- **Minority-class recall:** cs_svf_global against all features, on the datasets that have a minority class.
- **Sensitivity:** the pilot datasets (5) against the non-pilot datasets (17).
- **Stability:** the Nogueira index across the 10 folds, from the existing outputs in `analysis_interim_2026-10-24/stability/`.

## Not changed
No method code, result file or subset file is modified. All inputs are read from `code/cs-svf/results_full/`.
