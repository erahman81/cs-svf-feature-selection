import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from cssvf.datasets import BY_ID, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import load_split  # noqa: E402

X_raw, y_raw, info = load_raw(1466, str(root / "openml_cache"))
X, y, rep = clean(X_raw, y_raw, BY_ID[1466])
print("columns:", list(X.columns))
tr = np.asarray(load_split(1466, 0, 0, str(root / "splits"))["train"])
names = list(make_preprocessor(X).fit(X.iloc[tr]).get_feature_names_out())
s = json.loads((root / "results_full/1466/subsets/cs_svf_global_r0_f0.json").read_text())["union"]
print("selected (fold r0 f0):", [names[j] for j in s])
# how well does a single column determine the class?
df = X.copy(); df["y"] = y
for c in X.columns:
    if df[c].nunique() <= 3:
        pur = df.groupby(c).y.agg(lambda v: v.value_counts(normalize=True).iloc[0]).round(3).to_dict()
        print(f"{c}: values {sorted(df[c].unique())[:5]}, class purity per value {pur}")
