import sys
from pathlib import Path
import pandas as pd, numpy as np
# repo root: first argument, or derived from this file's location (analysis/checks/)
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
ab=pd.read_csv(R / "results" / "synthetic" / "ablation_main.csv")
ab=ab[(ab.relevance=="signed")&(ab.design=="main")]
ab["fdp"]=ab.n_noise_selected/ab.n_selected.clip(lower=1)
print(ab[ab.method.isin(["global_equal","per_class_union"])].groupby(["method","q","n_noise"]).fdp.mean().round(3).unstack())
