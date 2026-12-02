"""Does the class contrast change anything vs raw per-class TreeSHAP? Read-only check on 3 pilot
datasets, outer split r0 f0, frozen defaults. Raw = contrast_attributions replaced by identity."""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
import cssvf.selectors.cs_svf as M  # noqa: E402
from cssvf.datasets import BY_ID, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import load_split  # noqa: E402
from cssvf.thresholds import global_subset  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

orig = M.contrast_attributions
raw = lambda phi: np.transpose(phi, (0, 2, 1))  # noqa: E731


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


for did in (35, 181, 30):
    spec = BY_ID[did]
    X_raw, y_raw, _ = load_raw(did, str(root / "openml_cache"))
    X_df, y, rep = clean(X_raw, y_raw, spec)
    sp = load_split(did, 0, 0, str(root / "splits"))
    tr = np.asarray(sp["train"])
    X = make_preprocessor(X_df).fit_transform(X_df.iloc[tr]).astype(np.float32)
    yt = y[tr]
    K = rep["K"]
    fits = {}
    for name, fn in (("contrast", orig), ("raw", raw)):
        M.contrast_attributions = fn
        fits[name] = M.CSSVF(M.CSSVFConfig(n_jobs=4)).fit(X, yt, seed=sp["seed"])
    M.contrast_attributions = orig
    c, r = fits["contrast"], fits["raw"]
    w = np.full(K, 1.0 / K)
    gc, gr = global_subset(c, w, 0.05), global_subset(r, w, 0.05)
    rho = [spearmanr(c.relevance_[:, k], r.relevance_[:, k]).statistic for k in range(K)]
    print(f"{spec.name}: p={X.shape[1]} K={K}")
    print(f"  per-class relevance Spearman (contrast vs raw): min {min(rho):.3f}, median {np.median(rho):.3f}")
    print(f"  per-class subsets Jaccard: " + ", ".join(f"{jac(c.subsets_[k], r.subsets_[k]):.2f}" for k in range(K)))
    print(f"  union: |contrast| {len(c.union_)}, |raw| {len(r.union_)}, Jaccard {jac(c.union_, r.union_):.2f}")
    print(f"  global (equal-weight) q=.05: |contrast| {len(gc)}, |raw| {len(gr)}, Jaccard {jac(gc, gr):.2f}")
    sys.stdout.flush()
