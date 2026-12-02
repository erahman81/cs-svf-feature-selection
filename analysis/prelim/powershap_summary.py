"""PRELIMINARY descriptive summary of Powershap vs cs_svf_global, shap_topk (own size) and all
features on the 22-dataset benchmark (Oct 25, 2026). Not the final analysis: only descriptive
statistics plus a raw, uncorrected paired Wilcoxon for orientation.

Usage:  python analysis/prelim/powershap_summary.py <repo root> <output .md>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(root))
from cssvf.datasets import BY_ID, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402

SEL = ["powershap", "cs_svf_global", "shap_topk", "all"]
CL = ["xgb", "rf", "lr"]
FOLDS = [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)]
ids = sorted(int(p.name) for p in (root / "results_full").iterdir() if p.is_dir() and p.name.isdigit())
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)
rows = []
for d in ids:
    for s in SEL:
        for c in CL:
            f = root / "results_full" / str(d) / f"{s}__{c}.csv"
            r = pd.read_csv(f)
            r = r[r.status == "ok"]
            rows.append(dict(ds=names[d], id=d, sel=s, clf=c, folds=len(r), f1=r.macro_f1.mean(),
                             bal=r.balanced_acc.mean(), k=r.n_selected_union.median(), p=r.p.median()))
T = pd.DataFrame(rows)
assert (T.folds == 10).all(), T[T.folds != 10]
L = ["# Powershap: preliminary descriptive summary", "",
     "*PRELIMINARY, Oct 25, 2026. Descriptive only. It is not the protocol analysis: there is no Holm family, "
     "and the Wilcoxon p-values are raw and uncorrected, for orientation only. 22 datasets, 10 outer folds "
     "each, status ok rows. shap_topk is SHAP top-k at its own inner-CV size.*", ""]

L += ["## Mean and median across the 22 datasets", "",
      "| Classifier | Selector | Macro-F1 mean | Macro-F1 median | Balanced accuracy mean | Balanced accuracy median |",
      "|---|---|---|---|---|---|"]
for c in CL:
    for s in SEL:
        x = T[(T.clf == c) & (T.sel == s)]
        L.append(f"| {c} | {s} | {x.f1.mean():.4f} | {x.f1.median():.4f} | {x.bal.mean():.4f} | {x.bal.median():.4f} |")

L += ["", "## Paired comparison: Powershap minus each other selector (raw Wilcoxon, uncorrected)", "",
      "Each cell gives the median difference, then Powershap better / worse / tied (datasets), then the raw p-value.", "",
      "| Metric | Classifier | vs cs_svf_global | vs shap_topk (own size) | vs all features |", "|---|---|---|---|---|"]
for met, lab in (("f1", "Macro-F1"), ("bal", "Balanced accuracy")):
    for c in CL:
        w = T[T.clf == c].pivot_table(index="ds", columns="sel", values=met)
        cells = []
        for o in ("cs_svf_global", "shap_topk", "all"):
            dlt = (w["powershap"] - w[o]).to_numpy()
            nz = dlt[np.abs(dlt) > 1e-12]
            p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
            cells.append(f"{np.median(dlt):+.4f}, {int((dlt > 1e-12).sum())}/{int((dlt < -1e-12).sum())}/"
                         f"{int((np.abs(dlt) <= 1e-12).sum())}, p {p:.3f}")
        L.append(f"| {lab} | {c} | " + " | ".join(cells) + " |")

L += ["", "## Per dataset: Powershap minus cs_svf_global, macro-F1", "",
      "| Dataset | xgb | rf | lr | k Powershap | k cs_svf_global | p |", "|---|---|---|---|---|---|---|"]
w = T.pivot_table(index="ds", columns=["sel", "clf"], values="f1")
kk = T[T.clf == "xgb"].pivot_table(index="ds", columns="sel", values="k")
pp = T[T.clf == "xgb"].pivot_table(index="ds", columns="sel", values="p")
order = (w[("powershap", "lr")] - w[("cs_svf_global", "lr")]).sort_values().index
for ds in order:
    dl = [w.loc[ds, ("powershap", c)] - w.loc[ds, ("cs_svf_global", c)] for c in CL]
    L.append(f"| {ds} | " + " | ".join(f"{v:+.4f}" for v in dl)
             + f" | {kk.loc[ds, 'powershap']:.0f} | {kk.loc[ds, 'cs_svf_global']:.0f} | {pp.loc[ds, 'all']:.0f} |")

L += ["", "## Retained fraction k/p (median over folds, then median and IQR across datasets)", "",
      "| Selector | Median | IQR | Keeps every feature (median fold) |", "|---|---|---|---|"]
for s in SEL:
    fr = kk[s] / pp["all"]
    L.append(f"| {s} | {fr.median():.3f} | {fr.quantile(.25):.3f}-{fr.quantile(.75):.3f} | {int((fr >= 1).sum())} |")


def nogueira(Z):
    M, dd = Z.shape
    kbar = Z.sum(1).mean()
    if kbar <= 0 or kbar >= dd:
        return np.nan
    ph = Z.mean(0)
    return 1 - (M / (M - 1) * ph * (1 - ph)).mean() / ((kbar / dd) * (1 - kbar / dd))


st = []
for d in ids:
    spec = BY_ID[d]
    X_raw, y_raw, _ = load_raw(d, str(root / "openml_cache"))
    X_df, y, _ = clean(X_raw, y_raw, spec)
    nm = {}
    for r_, f_ in FOLDS:
        tr = np.asarray(load_split(d, r_, f_, str(root / "splits"))["train"])
        nm[(r_, f_)] = list(make_preprocessor(X_df).fit(X_df.iloc[tr]).get_feature_names_out())
    uni = sorted(set().union(*nm.values()))
    pos = {n: i for i, n in enumerate(uni)}
    for s in ("powershap", "cs_svf_global"):
        Z = np.zeros((len(FOLDS), len(uni)), int)
        for i, fold in enumerate(FOLDS):
            u = json.loads((root / "results_full" / str(d) / "subsets" / f"{s}_r{fold[0]}_f{fold[1]}.json").read_text())["union"]
            Z[i, [pos[nm[fold][j]] for j in u]] = 1
        st.append(dict(ds=names[d], sel=s, nogueira=nogueira(Z)))
S = pd.DataFrame(st).pivot_table(index="ds", columns="sel", values="nogueira")
both = S.dropna()
dn = (both["powershap"] - both["cs_svf_global"]).to_numpy()
p = stats.wilcoxon(dn[dn != 0]).pvalue if (dn != 0).any() else 1.0
L += ["", "## Stability (Nogueira, 10 outer folds, feature indices mapped to names per fold)", "",
      f"- Median Nogueira: Powershap {S['powershap'].median():.3f} (defined on {S['powershap'].notna().sum()} datasets); "
      f"cs_svf_global {S['cs_svf_global'].median():.3f} (on {S['cs_svf_global'].notna().sum()}).",
      f"- Paired, where both are defined (n = {len(both)}): median Powershap minus cs_svf_global {np.median(dn):+.3f}; "
      f"Powershap more stable on {int((dn > 0).sum())}, less on {int((dn < 0).sum())}; raw Wilcoxon p {p:.3f}."]
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
