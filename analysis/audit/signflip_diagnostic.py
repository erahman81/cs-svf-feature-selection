"""Sign-flip diagnostic on single surrogate fits (Supplement S8; rebuilt Nov 7, 2026 for the number gate).

EVALUATION ONLY: the method and the generator are unchanged. The original Oct 20 check (C-014) was a
one-off cloud run with no stored output; this script archives an equivalent check so the S8 numbers
trace to a file.

Design: the synthetic generator at delta 1 and 20 noise features, grid smallest-class size (20),
K in {3, 6, 10}, IR in {1, 10, 50, 200}, 3 replicates (collision-free seeds, scripts/synthetic_seeds.py),
with and without the sign flip on the smallest class (class K-1). For each data set, 5-fold stratified
cross-fitting of the CS-SVF surrogate (same settings and class weights as the method): out-of-fold
one-vs-rest AUC for the smallest class, and, on the held-out class-(K-1) samples, the mean signed and mean
absolute TreeSHAP contribution to that class's output of its own block and of the noise features.

Usage:  python analysis/audit/signflip_diagnostic.py <repo root>
Writes  analysis/audit/signflip_diagnostic.csv (one row per data set) and prints the ranges.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "scripts"))
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig  # noqa: E402
from cssvf.synthetic import GRID_IR, GRID_K, GRID_MIN_CLASS, make_class_specific  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402

DELTA, NOISE, REPS, FOLDS = 1.0, 20, 3, 5
sel = CSSVF(CSSVFConfig(n_jobs=4))
sel.log_ = []
rows = []
for K in GRID_K:
    for ir in GRID_IR:
        for rep in range(REPS):
            seed = cell_seed(DELTA, K, ir, NOISE, rep)
            for flip in (False, True):
                X, y, truth = make_class_specific(K, ir, NOISE, delta=DELTA, min_class=GRID_MIN_CLASS,
                                                  sign_flip_class=K - 1 if flip else None, seed=seed)
                k = K - 1
                prob = np.zeros(len(y))
                contrib = np.zeros((0, X.shape[1]))
                for f, (tr, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y)):
                    model, _ = sel._fit_surrogate(X[tr], y[tr], K, seed + f)
                    prob[te] = model.predict_proba(X[te])[:, k]
                    te_k = te[y[te] == k]
                    phi = model.get_booster().predict(xgb.DMatrix(X[te_k]), pred_contribs=True)
                    contrib = np.vstack([contrib, phi[:, k, :-1]])
                own, noise = truth.own_block[k], truth.noise
                nabs = np.sort(np.abs(contrib[:, noise]).mean(0))[::-1]
                rows.append(dict(K=K, ir=ir, rep=rep, seed=seed, sign_flip=flip, n=len(y),
                                 auc_ovr=roc_auc_score(y == k, prob),
                                 own_abs=np.abs(contrib[:, own]).mean(), own_signed=contrib[:, own].mean(),
                                 noise_abs_max=nabs[0], noise_abs_2nd=nabs[1]))
                print(rows[-1], flush=True)
out = pd.DataFrame(rows)
out.to_csv(root / "analysis/audit/signflip_diagnostic.csv", index=False)
for flip, d in out.groupby("sign_flip"):
    print(f"sign_flip={flip}: AUC {d.auc_ovr.min():.2f}-{d.auc_ovr.max():.2f}; own |c| {d.own_abs.min():.2f}-{d.own_abs.max():.2f}; "
          f"own signed {d.own_signed.min():.2f}-{d.own_signed.max():.2f}; 2nd noise |c| {d.noise_abs_2nd.min():.2f}-{d.noise_abs_2nd.max():.2f}")
