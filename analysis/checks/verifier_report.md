# Verification of the consultant's CS-SVF review

I recomputed the numbers from the raw per-fold CSVs: 23,760 rows, all with status ok. There are 31 run labels and 36 variants, with 10 folds in every cell. Scripts and output are in `scratchpad\verifier\` (verify.py, v2.py, v3.py, out.txt).

## Claims and verdicts

| # | Review claim | Verdict | Correct value / note |
|---|---|---|---|
| S1 | Mode E clearly weaker, esp. minority recall | CORRECT | Global minus E: macro-F1 +0.019 to +0.062 and minority recall +0.088 to +0.320 (p ≤ 0.012 for all three classifiers) |
| S1 | Mode U doesn't improve smallest-class recall (synthetic) | CORRECT only at matched size | q=0.05: U 0.548 vs global 0.505 (U wins at its own larger size, 21.5 vs 18.9 features); global cut to U's size 0.577 beats U |
| S1/K1 | Global never significantly worse than any comparator | CORRECT | Also true against all 35 variants, even uncorrected |
| S2 | vs SHAP top-k@eq: P(ROPE) ≥ 0.96 | CORRECT | Min 0.989 (rf, ±0.005); lr 1.000 at every margin |
| S2 | vs all: xgb and rf equivalent at 0.01; lr only at 0.02 | CORRECT, fragile | P(ROPE) xgb 0.978, rf 0.999, lr 0.894 (0.989 at 0.02). Excluding the 4 full-subset datasets: xgb 0.936 at 0.01, lr 0.961 at 0.02 |
| S2/K4 | Better than filters and Boruta with RF; mixed elsewhere | CORRECT | RF (Holm): mRMR .008, ANOVA .001, ReliefF .001, L1-LR .005, Boruta .032, random. LR: ReliefF .042 (not robust, see below). XGB: random only |
| S2 | No advantage over SHAP top-k, gain, RFECV | CORRECT | Smallest p_holm 0.068 (RFECV with rf) |
| S2 | LR losses on GCM, allbp | CORRECT | −0.141 and −0.099 |
| S3 | Retained fraction 0.51 (0.31–0.95); wide 0.21 (0.12–0.27); narrow 0.75 (0.43–0.98); GCM 33/16,063; 4 keep everything | CORRECT | Only 4 datasets are wide |
| S4 | Median Nogueira 0.758 / 0.637 / 0.559 / 0.510 / 0.401 | CORRECT | |
| S4 | Not significantly more stable than SHAP top-k, Boruta, mRMR, ANOVA, ReliefF | CORRECT but incomplete | Also not significant vs mi@eq, l1_lr@eq or Mode U (p_holm 1.0, 1.0, 0.38). Boruta, mRMR and ANOVA are numerically *more* stable (paired medians −0.095, −0.050, −0.048); Boruta wins 13 of 17 |
| S4/K5 | Significantly more stable than gain, permutation, per-class SHAP, RUS-SHAP, RFECV, random | CORRECT | p_holm .0011, .0013, .0105, .0150, .0002, <.0001. "Per-class SHAP" here means perclass_shap_topk@eq U. Boruta and RFECV are compared at their own sizes, not matched |
| S4/R2 | "Median difference 0.121 vs mean difference 0.016" | INCORRECT | 0.121 is the *difference of medians* (0.758 − 0.637). 0.016 is the *paired median*. Paired mean is +0.065, IQR [0.000, 0.150]. Per dataset (n = 19): 11 higher, 4 tied, 4 lower (shuttle −0.152, cardiotocography −0.136, allbp −0.037, fars −0.003) |
| S5 | 0.51 vs 0.27 = "per-class selection" | MISATTRIBUTED | These are the **global** subsets: contrast global_equal 0.505 vs raw 0.274. Per-class union: 0.548 vs 0.389 |
| S5 | Holds at matched noise and size | PARTLY | Unmatched, raw global selects fewer features and fewer noise features (k 16.1, noise 0.82 vs 18.9, 1.94). Raw global at q=0.2 (k 19.3, noise 2.81) gets only 0.378, so the direction holds |
| S5 | Real data: accuracy neutral, small GCM gain, stability slightly better, not significant | CORRECT | Contrast minus raw on GCM: +0.044 / +0.038 / +0.019. Wilcoxon p 0.40–0.93. Nogueira +0.043 mean, p 0.078. **Note:** the `dF1_*` columns in real_contrast_vs_raw.csv are raw **minus** contrast, so GCM shows as −0.044 |
| S6 | CS-SVF 0.505 / 1.9 vs ANOVA 0.515 / 1.7 | CORRECT | Same cells, matched size. Not mentioned by the review: **Boruta 0.543 with 0.95 noise** beats CS-SVF on the synthetic data, and SHAP top-k at matched size gets only 0.395 |
| K1 | 36 variants, 12 comparators | CORRECT | |
| K1 | Excluded: rank, Mode E, RUS-SHAP, perm, Powershap/shap-select | INCOMPLETE | 23 variants are absent: anova, gain, l1_lr, mi, mrmr, random, relieff, shap_topk, perm, rus_shap_topk, cs_svf_rank and perclass_shap_topk U/E (own size); mi@eq, perm@eq, rus_shap_topk@eq, cs_svf_rank@eq and perclass_shap_topk@eq E; cs_svf E; pineda_mi U/E and pineda_mi@eq U/E. **cs_svf_rank@eq is identical to cs_svf_global** (22 ties). **Powershap and shap-select were never run**: no result files; C-016 says Powershap was installed at an unsupported version and shap-select was not installed |
| K1 | Proposed wording "consistently weaker" | INCORRECT for RUS-SHAP and perm | rus_shap_topk@eq and perm@eq are not significantly worse in accuracy (p_holm35 ≥ 0.056). MI and Pineda-MI are not mentioned at all |
| K2 | Equivalence vs SHAP top-k fails for LR at 0.01 | INCORRECT | Bayesian test vs shap_topk@eq with lr: P(ROPE) 1.000 at all margins. Only the comparison vs **all** fails (0.894) |
| K5 | Thyroid as case-study candidate | INCORRECT | p = 5, all 5 kept in every fold, per-class subsets 4–5 of 5, per-class Nogueira 0.015, global Nogueira undefined |
| K5 | Cardiotocography as candidate | Problematic (missed) | Macro-F1 = 1.000 for both global and all features. Columns 25–34 are selected in every fold; in OpenML 1466 these appear to be the A…SUSP class-code indicators, which would be **target leakage** (please check the feature names) |
| R3 | FDR-controlled must go | CORRECT | Global FDP at q=0.05: 0.046 with 20 noise features, 0.178 with 200 (per-class 0.082 / 0.264) |
| R6 | Minority recall: small RF effect only | CORRECT | RF 0.723 vs 0.705, p 0.009 (uncorrected). XGB and LR are not significant |

Better case-study candidates: **dermatology** (p 130, K 6, global 47 features, per-class 24–42, per-class Nogueira 0.768, smallest class 0.751), **anneal** (p 53, K 4, per-class 10–16, 0.920) and **allbp** (p 54, K 3, per-class 2–9, smallest class n = 14 with Nogueira 0.667, and a real LR loss). GCM has 22–37 features per class but low stability (0.473).

## Review errors (summary)
1. The stability "discrepancy" is a mislabel: 0.121 is a difference of medians and 0.016 is a paired median. The paired mean is 0.065.
2. 0.51 vs 0.27 describes the global subset, not per-class selection.
3. LR equivalence fails only vs all features, not vs SHAP top-k.
4. Thyroid is unusable, and cardiotocography looks leaked.
5. The exclusion list is incomplete: it omits MI, Pineda-MI, the own-size rankers and the perclass E variants. "Consistently weaker" is not true of RUS-SHAP and perm, and cs_svf_rank@eq duplicates the primary.
6. The stability "not significant" list omits mi@eq, l1_lr@eq and Mode U, and does not say that Boruta, mRMR and ANOVA are numerically more stable.

## Independent recomputation
- **Wilcoxon + Holm (12 comparators × 3 classifiers):** with zeros dropped and the exact null, I reproduce wilcoxon_holm.csv exactly. For example, lr vs ReliefF: exact p 0.00385, which matches the file. With the normal approximation, or Pratt handling of zeros, p-values rise by up to 0.03 and **lr vs relieff@eq loses significance** (p_holm 0.062 and 0.054). All other Holm-significant results survive, including rf vs Boruta (0.045 and 0.023).
- **Bayesian signed rank** (my own Dirichlet implementation, prior 0.5 at 0, 50k draws, different seed): it matches all 18 rows within ±0.004.
- **Stability Holm:** the file uses two families (11 @eq and 3 own-size). With a single family of 14 the conclusions are the same (SHAP top-k p_holm 0.33, Boruta 0.39).

## Required improvements
1. Stability claim: **necessary**. Extend it to mi@eq, l1_lr@eq and Mode U, and report that Boruta, mRMR and ANOVA are more stable.
2. Mean vs median: **necessary but reframed**. There is no real discrepancy. Report the paired mean, paired median, IQR and per-dataset plot, and do not call 0.121 a median difference.
3. Comparator justification: **necessary**. List all 23 omitted variants, put them in the supplement, drop cs_svf_rank@eq as a duplicate, and state that Powershap and shap-select were not run.
4. Isolated timing: **necessary only if runtime is reported**. Otherwise drop runtime claims.
5. Nonlinear generator: **optional, strongly recommended**. The contrast-vs-raw claim does not need it. Any claim against filters or Boruta does, and Boruta already beats CS-SVF on the current generator.
6. Real-data case study: **optional, recommended**. Use dermatology, anneal or allbp, not thyroid or cardiotocography.
7. LR weakness: **necessary**.
8. FDR as a limitation: **necessary**.
9. Pilot vs non-pilot: **necessary as a sensitivity analysis**. It already exists (sensitivity_pilot.csv). The LR loss vs all is concentrated in the pilot datasets (−0.049 vs +0.002).
10. Retrospective statement: **necessary**. analysis_plan.md already says this.

**Missed by the review:**
- The exact-test fragility of lr vs ReliefF.
- The ROPE sensitivity to tied (identical-subset) datasets, which drives xgb vs all at 0.01 below 0.95.
- The possible cardiotocography leakage, which also adds artificial ties across the benchmark.
- That Boruta beats CS-SVF on synthetic recovery.
- A positive the review missed: CS-SVF beats SHAP top-k at matched size on synthetic small-class recovery (0.505 vs 0.395).
- The inverted sign in real_contrast_vs_raw.csv.

## Titles
- **Title 1** is not supported as written. Stability does not separate CS-SVF from SHAP top-k after Holm, and "improved small-class feature recovery" holds only in synthetic data, only against raw or SHAP baselines, and ties ANOVA while trailing Boruta. If it is kept, it needs "in controlled synthetic settings".
- **Title 2** is safer, but it puts "class-specific selection" at the centre when the recommended output is the *global* class-balanced subset and per-class selection did not help. It also promises a "when" analysis that the paper must then deliver, for example a breakdown by width and smallest-class size.
- A neutral option: "Class-Balanced Contrast Shapley Shadow Selection for Imbalanced Multi-Class Data: An Empirical Study".
