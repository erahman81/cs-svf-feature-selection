"""D-011: cs_svf_global_raw vs cs_svf_global on the real benchmark (read-only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from cssvf.datasets import BY_ID, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402

pd.set_option("display.width", 220, "display.max_rows", 200)
FOLDS = [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)]
DATASETS = [39, 181, 40691, 2, 35, 40498, 1466, 5, 40707, 40685, 1515, 40670, 1476, 1106, 40672, 1113, 1596]
CL = ["xgb", "rf", "lr"]


def nogueira(Z):
    M, d = Z.shape
    kbar = Z.sum(1).mean()
    if kbar <= 0 or kbar >= d:
        return np.nan
    ph = Z.mean(0)
    return 1 - (M / (M - 1) * ph * (1 - ph)).mean() / ((kbar / d) * (1 - kbar / d))


rows = []
for d in DATASETS:
    res = root / "results_full" / str(d)
    f1 = {}
    for lab in ("cs_svf_global", "cs_svf_global_raw"):
        for c in CL:
            r = pd.read_csv(res / f"{lab}__{c}.csv")
            r = r[r.status == "ok"]
            f1[(lab, c)] = r.macro_f1.mean()
            f1[(lab, "n_folds")] = r[["repeat", "fold"]].drop_duplicates().shape[0]
    spec = BY_ID[d]
    X_raw, y_raw, _ = load_raw(d, str(root / "openml_cache"))
    X_df, y, _ = clean(X_raw, y_raw, spec)
    names = {}
    for r_, f_ in FOLDS:
        tr = np.asarray(load_split(d, r_, f_, str(root / "splits"))["train"])
        names[(r_, f_)] = list(make_preprocessor(X_df).fit(X_df.iloc[tr]).get_feature_names_out())
    uni = sorted(set().union(*names.values()))
    pos = {n: i for i, n in enumerate(uni)}
    Z = {lab: np.zeros((len(FOLDS), len(uni)), int) for lab in ("cs_svf_global", "cs_svf_global_raw")}
    jac, k = [], {lab: [] for lab in Z}
    for i, fold in enumerate(FOLDS):
        S = {}
        for lab in Z:
            u = json.loads((res / "subsets" / f"{lab}_r{fold[0]}_f{fold[1]}.json").read_text())["union"]
            S[lab] = {names[fold][j] for j in u}
            Z[lab][i, [pos[n] for n in S[lab]]] = 1
            k[lab].append(len(u))
        a, b = S["cs_svf_global"], S["cs_svf_global_raw"]
        jac.append(len(a & b) / len(a | b))
    rows.append(dict(dataset=spec.name, folds=min(f1[("cs_svf_global", "n_folds")], f1[("cs_svf_global_raw", "n_folds")]),
                     **{f"dF1_{c}": f1[("cs_svf_global_raw", c)] - f1[("cs_svf_global", c)] for c in CL},
                     k_contrast=np.mean(k["cs_svf_global"]), k_raw=np.mean(k["cs_svf_global_raw"]),
                     median_jaccard=float(np.median(jac)),
                     nogueira_contrast=nogueira(Z["cs_svf_global"]), nogueira_raw=nogueira(Z["cs_svf_global_raw"])))
    print(f"done {spec.name}", flush=True)
T = pd.DataFrame(rows)
print("\nPer dataset: raw minus contrast macro-F1; mean subset size; median Jaccard(raw, contrast) over folds; Nogueira")
print(T.round(4).to_string(index=False))
print("\nWilcoxon signed-rank across datasets, raw vs contrast (two-sided):")
for c in CL:
    x = T[f"dF1_{c}"].to_numpy()
    nz = x[np.abs(x) > 1e-12]
    p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
    print(f"  {c}: median {np.median(x):+.4f}, mean {x.mean():+.4f}, raw better {(x > 1e-12).sum()}, "
          f"contrast better {(x < -1e-12).sum()}, ties {(np.abs(x) <= 1e-12).sum()}, p {p:.4f}")
nn = T[["nogueira_contrast", "nogueira_raw"]].dropna()
dn = (nn.nogueira_raw - nn.nogueira_contrast).to_numpy()
print(f"  stability (Nogueira), raw minus contrast: median {np.median(dn):+.4f}, raw more stable {(dn > 0).sum()}, "
      f"less {(dn < 0).sum()}, p {stats.wilcoxon(dn[dn != 0]).pvalue:.4f}")
print(f"  subset size: median k contrast {T.k_contrast.median():.1f}, raw {T.k_raw.median():.1f}; "
      f"median Jaccard overall {T.median_jaccard.median():.3f}")
T.to_csv(Path(sys.argv[2]) / "real_contrast_vs_raw.csv", index=False)
