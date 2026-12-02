"""Selection stability across the 10 outer folds (read-only), from results_full subsets.
Feature indices are mapped to encoded feature names per fold, because the one-hot encoder is
refitted on each training fold and the encoded p differs across folds for some datasets.
argv: repo root, output folder."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
from cssvf.datasets import BY_ID, cap_training_rows, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
FOLDS = [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)]
EQ = ["shap_topk", "gain", "perclass_shap_topk", "mrmr", "anova", "relieff", "l1_lr", "mi", "perm",
      "rus_shap_topk", "random"]
LABELS = ["cs_svf_global", "cs_svf", *[f"{s}@eq" for s in EQ], "boruta", "rfecv"]
SHOW = {"cs_svf": "cs_svf U", "perclass_shap_topk@eq": "perclass_shap_topk@eq U"}


def nogueira(Z):
    """Z: (M, d) 0/1 selection matrix. Nogueira et al. (2018) stability; NaN if undefined."""
    M, d = Z.shape
    kbar = Z.sum(axis=1).mean()
    if kbar <= 0 or kbar >= d:
        return np.nan
    ph = Z.mean(axis=0)
    s2 = M / (M - 1) * ph * (1 - ph)
    return 1 - s2.mean() / ((kbar / d) * (1 - kbar / d))


def jaccard(sets):
    v = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in combinations(sets, 2)]
    return float(np.mean(v))


rows, pc_rows = [], []
for d_id in sorted(int(p.name) for p in (root / "results_full").iterdir() if p.is_dir() and p.name.isdigit()):
    sub = root / "results_full" / str(d_id) / "subsets"
    have = {lab for lab in LABELS if all((sub / f"{lab}_r{r}_f{f}.json").exists() for r, f in FOLDS)}
    if "cs_svf_global" not in have:
        continue
    spec = BY_ID[d_id]
    X_raw, y_raw, _ = load_raw(d_id, str(root / "openml_cache"))
    X_df, y, rep = clean(X_raw, y_raw, spec)
    names_by_fold = {}
    for r, f in FOLDS:
        split = load_split(d_id, r, f, str(root / "splits"))
        tr = np.asarray(split["train"])
        if spec.capped:   # same cap and fit as run.py (C-040)
            tr = cap_training_rows(tr, y, split["seed"])
        pre = make_preprocessor(X_df).fit(X_df.iloc[tr])
        names_by_fold[(r, f)] = list(pre.get_feature_names_out())
    universe = sorted(set().union(*names_by_fold.values()))
    pos = {n: i for i, n in enumerate(universe)}
    for lab in sorted(have):
        sets, Z = [], np.zeros((len(FOLDS), len(universe)), dtype=int)
        per_class = {}
        for i, (r, f) in enumerate(FOLDS):
            s = json.loads((sub / f"{lab}_r{r}_f{f}.json").read_text())
            nm = names_by_fold[(r, f)]
            sel = {nm[j] for j in s["union"]}
            sets.append(sel)
            Z[i, [pos[n] for n in sel]] = 1
            if lab == "cs_svf" and s.get("per_class"):
                for k, idx in s["per_class"].items():
                    per_class.setdefault(int(k), []).append({nm[j] for j in idx})
        rows.append(dict(dataset=spec.name, dataset_id=d_id, selector=SHOW.get(lab, lab), d=len(universe),
                         mean_k=Z.sum(1).mean(), nogueira=nogueira(Z), jaccard=jaccard(sets)))
        if lab == "cs_svf":
            counts = np.bincount(y, minlength=rep["K"])
            for k, ss in per_class.items():
                Zk = np.zeros((len(ss), len(universe)), dtype=int)
                for i, s in enumerate(ss):
                    Zk[i, [pos[n] for n in s]] = 1
                pc_rows.append(dict(dataset=spec.name, cls=k, n_class=int(counts[k]),
                                    mean_k=Zk.sum(1).mean(), nogueira=nogueira(Zk), jaccard=jaccard(ss)))
    print(f"done {spec.name}: {len(have)} selectors", flush=True)

S = pd.DataFrame(rows)
S.to_csv(out / "stability_per_dataset.csv", index=False)
P = pd.DataFrame(pc_rows)
P.to_csv(out / "stability_per_class_cs_svf.csv", index=False)
lines = [f"Stability across 10 outer folds; {S.dataset.nunique()} datasets. Nogueira is NaN when a selector keeps all features."]

wN = S.pivot_table(index="dataset", columns="selector", values="nogueira")
wJ = S.pivot_table(index="dataset", columns="selector", values="jaccard")
wk = S.pivot_table(index="dataset", columns="selector", values="mean_k")
order = ["cs_svf_global", *[f"{s}@eq" if s != "perclass_shap_topk" else "perclass_shap_topk@eq U" for s in EQ],
         "cs_svf U", "boruta", "rfecv"]
order = [o for o in order if o in wN.columns]
summ = pd.DataFrame({"datasets_defined": wN[order].notna().sum(), "median_nogueira": wN[order].median(),
                     "median_jaccard": wJ[order].median(), "median_k": wk[order].median()})
lines += ["", "Median across datasets", summ.round(3).to_string()]

lines += ["", "Per-dataset Nogueira (matched size: cs_svf_global and the @eq rankers)", wN[order].round(3).to_string()]

res = []
for o in order[1:]:
    pair = wN[["cs_svf_global", o]].dropna()
    diff = (pair["cs_svf_global"] - pair[o]).to_numpy()
    nz = diff[np.abs(diff) > 1e-12]
    p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
    res.append([o, len(pair), float(np.median(diff)), int((diff > 1e-12).sum()), int((diff < -1e-12).sum()), p])
R = pd.DataFrame(res, columns=["vs", "n", "median_diff", "global_more_stable", "global_less_stable", "p"])
m = R.vs.str.endswith("@eq") | R.vs.str.endswith("@eq U")
for part in (m, ~m):
    ps = R.loc[part, "p"].to_numpy()
    o_ = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o_):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    R.loc[part, "p_holm"] = adj
R.to_csv(out / "stability_wilcoxon.csv", index=False)
lines += ["", "Wilcoxon signed-rank on Nogueira, cs_svf_global minus each selector (Holm within the @eq family; "
          "own-size selectors adjusted separately)", R.round(4).to_string(index=False)]

pcs = P.groupby("dataset").agg(classes=("cls", "size"), median_nogueira=("nogueira", "median"),
                               min_nogueira=("nogueira", "min"), smallest_class_n=("n_class", "min"))
small = P.loc[P.groupby("dataset").n_class.idxmin(), ["dataset", "nogueira"]].set_index("dataset").nogueira
pcs["smallest_class_nogueira"] = small
pcs["union_nogueira"] = wN.get("cs_svf U")
lines += ["", "Per-class stability within CS-SVF (Mode U subsets per class)", pcs.round(3).to_string(),
          f"median over datasets: per-class median {pcs.median_nogueira.median():.3f}, smallest class "
          f"{pcs.smallest_class_nogueira.median():.3f}, union {pcs.union_nogueira.median():.3f}"]
rho = stats.spearmanr(P.n_class, P.nogueira, nan_policy="omit")
lines.append(f"Spearman(class size, per-class Nogueira) over all classes: {rho.statistic:.3f} (p {rho.pvalue:.2g})")
(out / "stability_summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
