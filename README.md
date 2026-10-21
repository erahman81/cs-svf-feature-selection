# CS-SVF experiment code

Code for the CS-SVF paper (class-specific Shapley value feature selection).
The method is specified in `paper/04-method.md` and the protocol in
`paper/05-protocol.md`; this code follows them, and any deviation is logged in
`paper/concept-log.md`.

## Setup (laptop)

```
conda activate cs-svf
pip install -r requirements.txt      # only if the environment is rebuilt
python -m pytest -q                  # 15 tests, about 1-3 minutes
```

## Layout

| Path | What it is |
|---|---|
| `cssvf/selectors/cs_svf.py` | The CS-SVF selector (Algorithm 1). |
| `cssvf/selectors/base.py`, `registry.py` | The interface every selector implements, and the name-to-selector map. Baselines are added here. |
| `cssvf/classifiers.py` | XGBoost, random forest and logistic regression with fixed hyperparameters; Mode U and Mode E. |
| `cssvf/datasets.py` | The 22 benchmark datasets and all cleaning rules. |
| `cssvf/splits.py` | The fixed outer folds (5-fold x 2 repeats). |
| `cssvf/metrics.py` | Macro-F1 and every secondary metric. |
| `cssvf/schema.py` | The result-file columns. |
| `cssvf/synthetic.py` | The synthetic generator, the agreed grid and recovery metrics. |
| `cssvf/thresholds.py` | Re-reads a fitted CS-SVF run at other q, per class or globally. |
| `run.py` | Runs one selector on one dataset over the folds. |
| `scripts/` | `dataset_cards.py`, `make_splits.py`, `run_synthetic.py`, `validate.py`. |

## Order of work

1. `python scripts/dataset_cards.py --pilot` and check every card by hand.
2. `python scripts/make_splits.py --pilot` (once; split files are never regenerated).
3. `python run.py --dataset 181 --selector cs_svf` for each pilot dataset, then `--selector all`.
4. `python scripts/validate.py results/` before any analysis.
5. Synthetic study: `python scripts/run_synthetic.py`, then `--sign-flip`. It resumes where it stopped.

## Rules for anyone adding a baseline

- Implement `Selector` in `cssvf/selectors/`, register it in `registry.py`, and add a test.
- Never re-split, re-clean or tune per selector. Use `run.py` unchanged.
- A run that fails or exceeds the time budget is kept as a row with status
  `error` or `did_not_finish`, never deleted.
