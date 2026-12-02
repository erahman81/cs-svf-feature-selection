"""Audit check (Nov 6, 2026; evaluation only, no method or result change).

Question from the external audit: cleaning rule 5 (target-leakage columns, cssvf/datasets.py
leakage_columns) is applied in clean() to the whole dataset, before the outer split, so it uses
labels from the test rows. Would the same rule applied inside each outer training fold (with the
same 50k cap as run.py) have dropped exactly the same columns?

For every dataset and every one of the 10 outer folds it applies rules 1 and 2 as clean() does,
then runs leakage_columns() on the training rows only and compares the result with the
whole-data list. Rows are not affected by rule 5, so the stored splits are valid either way.

Usage (laptop, cs-svf env, repo root as argument; reads openml_cache only, writes one CSV):
    python rule5_foldwise_check.py <repo>  rule5_foldwise_check.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(root))
from cssvf.datasets import BENCHMARK, MIN_CLASS_SIZE, cap_training_rows, leakage_columns, load_raw  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402

rows = []
for spec in BENCHMARK:
    X, y, _ = load_raw(spec.openml_id, str(root / "openml_cache"))
    # rules 1 and 2 exactly as clean(), without rule 5
    if spec.dedupe:
        both = pd.concat([X, y.rename("__target__")], axis=1).drop_duplicates()
        X, y = both.drop(columns="__target__"), both["__target__"]
    counts = y.value_counts()
    mask = y.isin(counts[counts >= MIN_CLASS_SIZE].index).to_numpy()
    X, y = X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)
    labels = sorted(y.astype(str).unique())
    y_enc = y.astype(str).map({c: i for i, c in enumerate(labels)}).to_numpy()
    whole = set(leakage_columns(X, y_enc))
    for r in range(N_REPEATS):
        for f in range(N_FOLDS):
            s = load_split(spec.openml_id, r, f, str(root / "splits"))
            tr = np.asarray(s["train"])
            if spec.capped:
                tr = cap_training_rows(tr, y_enc, s["seed"])
            fold = set(leakage_columns(X.iloc[tr], y_enc[tr]))
            rows.append(dict(dataset_id=spec.openml_id, name=spec.name, repeat=r, fold=f,
                             whole_data=";".join(sorted(whole)), train_fold=";".join(sorted(fold)),
                             only_whole=";".join(sorted(whole - fold)), only_fold=";".join(sorted(fold - whole)),
                             identical=whole == fold))
    print(spec.name, "identical in all folds:", all(x["identical"] for x in rows if x["dataset_id"] == spec.openml_id),
          flush=True)

R = pd.DataFrame(rows)
R.to_csv(out, index=False)
print(f"{int(R.identical.sum())} of {len(R)} dataset-folds identical -> {out}")
