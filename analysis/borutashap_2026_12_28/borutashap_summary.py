"""BorutaShap vs CS-SVF (cs_svf_global), by the rules fixed on 2026-12-26 (before the run).

Same definitions as analysis/final_v2/final_analysis_v2.py: dataset means over 10 outer folds, two-sided Wilcoxon,
Nogueira index on feature names, Holm over this comparison's own family of six (2 metrics x 3 classifiers).
Usage: python borutashap_summary.py <repo root (code)> <results root> <openml cache> <out dir> [arm]
Checks that the CS-SVF stability values it recomputes equal the stored stability_per_dataset.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

code, root, cache, out = (Path(a) for a in sys.argv[1:5])
ARM = sys.argv[5] if len(sys.argv) > 5 else "borutashap"
sys.path.insert(0, str(code))
from cssvf.datasets import BY_ID, cap_training_rows, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import load_split  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
CL, MET, REF = ["xgb", "rf", "lr"], ["macro_f1", "balanced_acc"], "cs_svf_global"
FOLDS = [(r, f) for r in range(2) for f in range(5)]
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)
PILOT = {35, 181, 30, 40707, 1106}


def load(sel, d, c):
    base = root / ("results_full" if sel == REF else "results_borutashap_2026_12_28")
    f = base / str(d) / f"{sel}__{c}.csv"
    if not f.exists():
        return None
    r = pd.read_csv(f)
    return r[r["mode"] == "global"].sort_values(["repeat", "fold"]).reset_index(drop=True)


def nogueira(Z):
    M, dd = Z.shape
    kbar = Z.sum(1).mean()
    if kbar <= 0 or kbar >= dd:
        return np.nan
    ph = Z.mean(0)
    return 1 - (M / (M - 1) * ph * (1 - ph)).mean() / ((kbar / dd) * (1 - kbar / dd))


def jacc(sets):
    v = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if (a | b)]
    return float(np.mean(v)) if v else np.nan


def holm(ps):
    ps = np.asarray(ps, float)
    o, adj, run = np.argsort(ps), np.empty_like(ps), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def fold_names(d, ps):
    if len(set(ps)) == 1 and not (cache / "org/openml/www/datasets" / str(d)).exists():
        return {f: [f"x{j}" for j in range(ps[0])] for f in FOLDS}      # same encoded columns in every fold
    X_raw, y_raw, _ = load_raw(d, str(cache))
    X_df, y, _ = clean(X_raw, y_raw, BY_ID[d])
    nm = {}
    for f in FOLDS:
        s = load_split(d, *f, str(code / "splits"))
        tr = np.asarray(s["train"])
        tr = cap_training_rows(tr, y, s["seed"]) if BY_ID[d].capped else tr
        nm[f] = list(make_preprocessor(X_df).fit(X_df.iloc[tr]).get_feature_names_out())
    assert [len(nm[f]) for f in FOLDS] == list(ps), d
    return nm


acc, st, comp = [], [], []
for d in names:
    tabs = {(s, c): load(s, d, c) for s in (REF, ARM) for c in CL}
    if tabs[(ARM, "xgb")] is None:
        comp.append(dict(ds=names[d], ok_folds=0))
        continue
    a = tabs[(ARM, "xgb")]
    comp.append(dict(ds=names[d], ok_folds=int((a.status == "ok").sum()), dnf=int((a.status == "did_not_finish").sum()),
                     sel_s_median=a.selection_time_s.median(), sel_s_max=a.selection_time_s.max()))
    if (a.status == "ok").sum() < 10:
        continue
    for c in CL:
        x, y_ = tabs[(REF, c)], tabs[(ARM, c)]
        assert (x.status == "ok").all() and (y_.status == "ok").all() and (x.seed.values == y_.seed.values).all()
        acc.append(dict(id=d, ds=names[d], classifier=c, **{f"{m}_{s}": t[m].mean() for m in MET
                                                          for s, t in ((REF, x), (ARM, y_))}))
    nm = fold_names(d, list(a.p.astype(int)))
    pos = {n: i for i, n in enumerate(sorted(set().union(*nm.values())))}
    row = dict(ds=names[d], p=int(a.p.median()))
    for s in (REF, ARM):
        t = tabs[(s, "xgb")]
        sets = [{nm[f][j] for j in json.loads(u)} for f, u in zip(FOLDS, t.selected_union_json)]
        Z = np.zeros((10, len(pos)), int)
        for i, S in enumerate(sets):
            Z[i, [pos[n] for n in S]] = 1
        row |= {f"nog_{s}": nogueira(Z), f"jac_{s}": jacc(sets), f"k_{s}": t.n_selected_union.median()}
    st.append(row)

C, A, S = pd.DataFrame(comp), pd.DataFrame(acc), pd.DataFrame(st)
C.to_csv(out / f"{ARM}_completion.csv", index=False)
A.to_csv(out / f"{ARM}_accuracy_per_dataset.csv", index=False)
S.to_csv(out / f"{ARM}_stability_per_dataset.csv", index=False)
old = pd.read_csv(root / "analysis_final_v2/stability_per_dataset.csv")
old = old[old.sel == REF].set_index("ds")
chk = S.set_index("ds").join(old)
bad = chk[~np.isclose(chk[f"nog_{REF}"], chk.nogueira, atol=1e-9, equal_nan=True) | ~np.isclose(chk[f"jac_{REF}"], chk.jaccard, atol=1e-9)]
print(f"check: CS-SVF stability recomputed on {len(chk)} datasets, {len(bad)} differ from the stored file", list(bad.index))
print(C.round(0).to_string())
print("\nSTABILITY"); print(S.round(3).to_string())
for m in ("nog", "jac"):
    print(m, "medians", S[f"{m}_{REF}"].median().round(3), S[f"{m}_{ARM}"].median().round(3), "defined", S[f"{m}_{REF}"].notna().sum(), S[f"{m}_{ARM}"].notna().sum())
    w = S[[f"{m}_{REF}", f"{m}_{ARM}"]].dropna()
    x = (w.iloc[:, 0] - w.iloc[:, 1]).to_numpy(); nz = x[np.abs(x) > 1e-12]
    print(f"  CS-SVF minus {ARM}: n {len(x)}, medians {w.iloc[:,0].median():.3f}/{w.iloc[:,1].median():.3f}, paired median {np.median(x):+.3f}, "
          f"better/worse {(x>1e-12).sum()}/{(x<-1e-12).sum()}, raw p {stats.wilcoxon(nz).pvalue:.4f}")


def tests(A, tag):
    rows = []
    for m in MET:
        for c in CL:
            q = A[A.classifier == c]
            x = (q[f"{m}_{REF}"] - q[f"{m}_{ARM}"]).to_numpy(); nz = x[np.abs(x) > 1e-12]
            rows.append(dict(set=tag, metric=m, classifier=c, n=len(x), median_diff=np.median(x), mean_diff=x.mean(),
                             wins=(x > .005).sum(), ties=(np.abs(x) <= .005).sum(), losses=(x < -.005).sum(),
                             worst=x.min(), best=x.max(), p=stats.wilcoxon(nz).pvalue))
    R = pd.DataFrame(rows); R["p_holm"] = holm(R.p)
    return R


R = pd.concat([tests(A, "all"), tests(A[~A.id.isin(PILOT)], "non-pilot")])
R.to_csv(out / f"{ARM}_tests.csv", index=False)
print("\nACCURACY (CS-SVF minus BorutaShap; positive = CS-SVF better)"); print(R.round(4).to_string())
