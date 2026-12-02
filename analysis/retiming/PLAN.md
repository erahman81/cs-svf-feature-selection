# Isolated re-timing plan (E15, D-013a item 3)

*Draft, Oct 28, 2026. Nothing has run. It starts only on [author]'s go.*

## Purpose

To report selection time separately from training time, measured on an otherwise idle laptop with fixed threads. The benchmark times (E5, E8, E9) were measured while two queues ran in parallel at low priority, so they are only roughly comparable. The paper makes no scalability claim either way (C-036, D-018).

## Design

| Item | Choice |
|---|---|
| Datasets (D-013a) | ecoli 39 (small), cardiotocography 1466 (medium), letter 6 (many-class), micro-mass 1515 and GCM 1106 (wide) |
| Methods (D-013a) | cs_svf_global, shap_topk (own size, including its inner-CV size search), Boruta, mRMR, Powershap, Shap-select, all features |
| Folds | Repeat 0, folds 0–4 (5 of the 10 benchmark folds, same splits and seeds) |
| Hardware | [author]'s laptop: i7-11800H, 8 cores / 16 threads, CPU only (D-015) |
| Threads | 8 for every method (`--n-jobs 8`; OMP/MKL/OpenBLAS/NumExpr = 8) |
| Isolation | One process at a time, Normal priority. The launcher refuses to start if any python process is running. Laptop on AC power, no other work running |
| Code | Unchanged `run.py` and `scripts/run_real_extra_baselines.py`. New output dir `results_retiming/` (git-ignored), so no cached subset or cached time is reused |
| Shap-select | Same 1 h per-fold budget (D-016). Skipped on micro-mass and GCM, where it never completed in the benchmark |
| Recorded | `selection_time_s` (selector fit only) and `train_time_s` / `predict_time_s` per classifier, as `run.py` already writes them |

## Launcher

`scripts/queues/queue_retiming.ps1` (`-Threads 8` by default). Log: `results_retiming/retiming.log`.

## Expected duration

Benchmark median selection times × 5 folds give roughly 6.5–7 h, plus about 0.5 h of training. Isolated runs may be faster. The largest parts are Powershap on GCM (benchmark median 1,833 s per fold), CS-SVF on letter (1,175 s) and CS-SVF on GCM (453 s). Best run overnight.

## Analysis (after the run)

- Per dataset × method: the median and range over the 5 folds of selection time, and of XGBoost training time.
- Check that the subsets match the benchmark subsets for the same folds (same seeds). A mismatch is reported, not fixed.
- Report as descriptive timings on one machine. Make no complexity or scalability claim.

## Decisions for [author]

1. Is 5 folds enough, or should all 10 run (about twice as long)?
2. 8 threads (one per physical core), or 1 thread (slower, but no parallelism differences between packages)?
