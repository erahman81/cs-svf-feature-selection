"""Hodges-Lehmann CI, rank-biserial r and P(ROPE .01) for CS-SVF minus BorutaShap; functions copied unchanged from
analysis/final_v2/effect_sizes.py and final_analysis_v2.py. Usage: python effect_rope.py <effect_sizes.py> <final_analysis_v2.py> <out dir> [arm]"""
import re, sys
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
es, fa, out = Path(sys.argv[1]).read_text(encoding="utf-8"), Path(sys.argv[2]).read_text(encoding="utf-8"), Path(sys.argv[3])
arm = sys.argv[4] if len(sys.argv) > 4 else "borutashap"
def grab(src, name):
    return re.search(rf"^def {name}\(.*?(?=^\S)", src + "\nX", re.S | re.M).group(0)
for n in ("signed_rank_null", "hl_ci", "rank_biserial"): exec(grab(es, n))
exec(grab(fa, "bsr"))
A = pd.read_csv(out / f"{arm}_accuracy_per_dataset.csv"); rows = []
for m in ("macro_f1", "balanced_acc"):
    for c in ("xgb", "rf", "lr"):
        q = A[A.classifier == c]; x = (q[f"{m}_cs_svf_global"] - q[f"{m}_{arm}"]).to_numpy()
        e, lo, hi, cov = hl_ci(x); pl, pr, pg = bsr(x, 0.01)
        rows.append(dict(metric=m, classifier=c, n=len(x), hl=e, lo=lo, hi=hi, cover=cov, r_rb=rank_biserial(x), P_other=pl, P_rope=pr, P_cs=pg))
R = pd.DataFrame(rows); R.to_csv(out / f"{arm}_effects.csv", index=False); print(R.round(4).to_string())
