"""Check that the D-013 ablation switches take effect (A4 in-sample, A5 unbalanced, A8 RF).

On one outer fold of a real dataset, compare default vs each switch: max |difference| of the
mean relevance matrix (p x K), Spearman correlation of the equal-weight global relevance, and
the surrogate sample weights actually used.

Usage:  python analysis/checks/ablation_switch_check.py <repo root> [dataset id, default 181]
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

root = Path(sys.argv[1]).resolve()
did = int(sys.argv[2]) if len(sys.argv) > 2 else 181
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "scripts"))
import cssvf.selectors.cs_svf as M  # noqa: E402
from cssvf.datasets import BY_ID, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.selectors.cs_svf import CSSVFConfig  # noqa: E402
from cssvf.splits import load_split  # noqa: E402
from run_d013_ablations import AblationCSSVF  # noqa: E402

X_raw, y_raw, _ = load_raw(did, str(root / "openml_cache"))
X_df, y, _ = clean(X_raw, y_raw, BY_ID[did])
sp = load_split(did, 0, 0, str(root / "splits"))
tr = np.asarray(sp["train"])
X = make_preprocessor(X_df).fit(X_df.iloc[tr]).transform(X_df.iloc[tr]).astype(np.float32)
y = y[tr]

seen = {}
orig_bw = M.balanced_weights


def spy(y_, K_):
    w = orig_bw(y_, K_)
    seen.setdefault("calls", []).append(w)
    return w


fits = {}
for name, kw in (("default", {}), ("A4_insample", {"in_sample": True}), ("A5_unbalanced", {"balanced": False}),
                 ("A8_rf", {"surrogate": "rf"})):
    seen.clear()
    M.balanced_weights = spy
    sel = AblationCSSVF(CSSVFConfig(n_jobs=4), **kw).fit(X, y, seed=sp["seed"])
    M.balanced_weights = orig_bw
    w = seen.get("calls", [])
    fits[name] = sel
    note = (f"balanced_weights called {len(w)} times, weight range {min(x.min() for x in w):.3f}-{max(x.max() for x in w):.3f}"
            if w else "balanced_weights not called (unit weights or RF class_weight)")
    print(f"{name}: {note}; union size {len(sel.union_)}")
K = fits["default"].relevance_.shape[1]
g = {k: f.relevance_ @ np.full(K, 1.0 / K) for k, f in fits.items()}
for name in ("A4_insample", "A5_unbalanced", "A8_rf"):
    d = np.abs(fits[name].relevance_ - fits["default"].relevance_).max()
    rho = spearmanr(g[name], g["default"]).statistic
    print(f"{name} vs default: max|dR| {d:.6f}; Spearman(global relevance) {rho:.4f}; "
          f"same union {fits[name].union_ == fits['default'].union_}")
