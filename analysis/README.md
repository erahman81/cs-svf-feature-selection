# Analysis scripts and outputs

These are read-only analyses of the benchmark results. Nothing here changes method code or result files. Each script takes the repo root as its first argument, plus an output folder where one is needed. Most read `results_full/`, `results/synthetic/` and `data_meta/`.

| Folder | What it holds |
|---|---|
| `final/` | Final 22-dataset analysis: `final_analysis.py`, the retrospective `analysis_plan.md` (Oct 24, 2026), and `bayes_sens.py` (Bayesian signed-rank excluding datasets where every feature is kept) |
| `stability/` | `stability.py`: Nogueira and Jaccard stability across the 10 outer folds, with feature indices mapped to names per fold |
| `contrast/` | Contrast vs raw per-class SHAP: a one-fold pilot check, the synthetic summary (D-010) and the real-data summary (D-011) |
| `synthetic/` | Summaries of the C-018 ablations, the D-010 synthetic baselines, and FDP |
| `checks/` | Checks prompted by expert feedback, the cardiotocography leakage check, and the independent verifier's scripts and report |
| `interim/` | Interim 20-dataset summaries and tests (superseded by `final/`) |
| `outputs/` | Tables and briefings these scripts produced (interim and final, Oct 24, 2026) |

Python environment: the `cs-svf` conda env. Scripts read the cached OpenML data from `openml_cache/`, which is git-ignored.
