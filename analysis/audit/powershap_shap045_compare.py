"""Audit item 5 (Nov 11, 2026): does the Powershap result change under its supported SHAP version?

Evaluation only; reads results_full/ (E8 Powershap under shap 0.51) and results_powershap_shap045/
(E18: selection under shap 0.45.1 in env ps045, classifiers re-scored in the cs-svf env).
Repeats section 1 of analysis_final_v2 (two-sided Wilcoxon on dataset means, Holm within the
own-size family, per classifier and metric) twice: with the E8 Powershap rows (must reproduce
analysis_final_v2/wilcoxon_holm_full_family.csv) and with E8 replaced by E18. Also compares the
E8 and E18 subsets fold by fold.

Usage: python analysis/audit/powershap_shap045_compare.py <repo>
Writes analysis/audit/powershap_shap045_compare.{md,csv}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root = Path(sys.argv[1]).resolve()
out = root / "analysis" / "audit"
CL = ["xgb", "rf", "lr"]
MET = ["macro_f1", "balanced_acc"]
PRIMARY = "cs_svf_global"
ABLATION = ("cs_svf_global_raw", "cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample",
            "cs_svf_global_unbalanced")
COLS = ["dataset_id", "repeat", "fold", "selector", "classifier", "mode", "macro_f1", "balanced_acc",
        "status", "selected_union_json"]


def load(base, only=None):
    fr = []
    for d in sorted(int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit()):
        for f in (base / str(d)).glob("*__*.csv"):
            lab = f.name.rsplit("__", 1)[0]
            if lab in ABLATION or (only and lab != only):
                continue
            fr.append(pd.read_csv(f, usecols=COLS))
    return pd.concat(fr, ignore_index=True)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def family(D):
    D = D.copy()
    D["sel"] = D.selector.where(D["mode"] == "global", D.selector + " " + D["mode"])
    ok = D[D.status == "ok"]
    G = ok.groupby(["sel", "dataset_id", "classifier"]).agg(
        folds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), balanced_acc=("balanced_acc", "mean")).reset_index()
    C = G[G.folds == 10]
    OWN = [s for s in sorted(C.sel.unique()) if "@eq" not in s and s not in (PRIMARY, "shap_select_val50")]
    rows = []
    for m in MET:
        for c in CL:
            res = []
            for s in OWN:
                w = C[(C.classifier == c) & C.sel.isin([PRIMARY, s])].pivot_table(index="dataset_id", columns="sel", values=m).dropna()
                x = (w[PRIMARY] - w[s]).to_numpy()
                nz = x[np.abs(x) > 1e-12]
                res.append(dict(metric=m, classifier=c, vs=s, n=len(x), median_diff=np.median(x), mean_diff=x.mean(),
                                wins=int((x > 1e-12).sum()), losses=int((x < -1e-12).sum()),
                                p=stats.wilcoxon(nz).pvalue if len(nz) else 1.0))
            for r, a in zip(res, holm([r["p"] for r in res])):
                r["p_holm"] = a
            rows += res
    return pd.DataFrame(rows)


base = load(root / "results_full")
new = load(root / "results_powershap_shap045", only="powershap")
W_old = family(base)
W_new = family(pd.concat([base[base.selector != "powershap"], new], ignore_index=True))

ref = pd.read_csv(root / "analysis_final_v2" / "wilcoxon_holm_full_family.csv")
ref = ref[(ref.family == "own size") & (ref.vs == "powershap")].set_index(["metric", "classifier"])
po = W_old[W_old.vs == "powershap"].set_index(["metric", "classifier"])
pn = W_new[W_new.vs == "powershap"].set_index(["metric", "classifier"])
reproduced = bool(np.allclose(po.loc[ref.index, "p_holm"], ref.p_holm, rtol=1e-9, atol=1e-12))

T = po[["n", "median_diff", "wins", "losses", "p_holm"]].add_suffix("_shap051").join(
    pn[["n", "median_diff", "wins", "losses", "p_holm"]].add_suffix("_shap045")).reset_index()
T.to_csv(out / "powershap_shap045_compare.csv", index=False)

# fold-level subset agreement, classifier-independent (xgb rows)
a = base[(base.selector == "powershap") & (base.classifier == "xgb") & (base.status == "ok")]
b = new[(new.classifier == "xgb") & (new.status == "ok")]
m = a.merge(b, on=["dataset_id", "repeat", "fold"], suffixes=("_o", "_n"))
jac, same = [], 0
for r in m.itertuples():
    s1, s2 = set(json.loads(r.selected_union_json_o)), set(json.loads(r.selected_union_json_n))
    jac.append(len(s1 & s2) / len(s1 | s2) if s1 | s2 else 1.0)
    same += s1 == s2
jac = np.array(jac)

sig_old = int(((po.p_holm < .05) & (po.median_diff > 0)).sum())
sig_new = int(((pn.p_holm < .05) & (pn.median_diff > 0)).sum())
L = ["# Powershap under shap 0.45.1 vs the benchmark run under shap 0.51.0 (audit item 5)", "",
     "Evaluation only. Own-size family, two-sided Wilcoxon on dataset means, Holm per classifier and metric, "
     "exactly as analysis_final_v2 section 1; only the Powershap rows are swapped (E8 -> E18).", "",
     f"- Reproduces analysis_final_v2 for the shap 0.51 rows: {reproduced}.",
     f"- cs_svf_global significantly better than Powershap (Holm p < .05): shap 0.51 in {sig_old} of 6 cells; "
     f"shap 0.45.1 in {sig_new} of 6 cells.",
     f"- Fold subsets (xgb rows, {len(m)} folds): identical in {same}; median Jaccard {np.median(jac):.3f}, "
     f"min {jac.min():.3f}.", "",
     "| metric | classifier | n | median diff 0.51 | Holm p 0.51 | median diff 0.45.1 | wins/losses 0.45.1 | Holm p 0.45.1 |",
     "|---|---|---|---|---|---|---|---|"]
for r in T.itertuples():
    L.append(f"| {r.metric} | {r.classifier} | {r.n_shap045} | {r.median_diff_shap051:+.4f} | {r.p_holm_shap051:.4f} | "
             f"{r.median_diff_shap045:+.4f} | {r.wins_shap045}/{r.losses_shap045} | {r.p_holm_shap045:.4f} |")
(out / "powershap_shap045_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
