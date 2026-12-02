import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 250, "display.max_rows", 1000, "display.max_columns", 40)
root = sys.argv[1]
fs = [f for f in glob.glob(f"{root}/results/*/*.csv") if os.path.basename(os.path.dirname(f)).isdigit()]
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
print("rows", len(d), "status:", d.status.value_counts().to_dict())
d = d[d.status == "ok"].copy()
NAME = {30: "page-blocks", 35: "dermatology", 181: "yeast", 1106: "GCM", 40707: "allbp"}
d["ds"] = d.dataset_id.map(NAME)
DS = ["dermatology", "yeast", "page-blocks", "allbp", "GCM"]
CL = ["xgb", "rf", "lr"]
# one row label per selector and mode; global-mode selectors keep their bare name
d["sel"] = d.selector.where(d["mode"] == "global", d.selector + " " + d["mode"])
folds = d.groupby(["sel", "ds", "classifier"]).size()
print("fold counts per (sel, ds, clf):", folds.value_counts().to_dict())
g = d.groupby(["sel", "ds", "classifier"]).agg(f1=("macro_f1", "mean"), k=("n_selected_union", "mean"),
                                               minrec=("minority_recall", "mean"),
                                               minrec_n=("minority_recall", "count")).reset_index()


def wide(val, sels, ds=DS):
    w = g[g.sel.isin(sels)].pivot_table(index="sel", columns=["classifier", "ds"], values=val)
    return w.reindex(columns=pd.MultiIndex.from_product([CL, ds])).reindex(sels)


print("\n(1) rule (c): cs_svf_rank vs cs_svf_global")
for c in CL:
    t = g[(g.classifier == c) & g.sel.isin(["cs_svf_rank", "cs_svf_global"])].pivot_table(
        index="ds", columns="sel", values=["f1", "k"]).reindex(DS)
    t.loc["mean over 5"] = t.mean()
    t[("f1", "rank - global")] = t[("f1", "cs_svf_rank")] - t[("f1", "cs_svf_global")]
    print(f"\n[{c}]")
    print(t.round(4).to_string())
    print(f"[{c}] mean cs_svf_rank >= cs_svf_global: {t.loc['mean over 5', ('f1', 'cs_svf_rank')] >= t.loc['mean over 5', ('f1', 'cs_svf_global')]}"
          f"; datasets where rank >= global: {(t[('f1', 'rank - global')].iloc[:5] >= 0).sum()}/5")

print("\n(2) rule (b) pilot half: cs_svf U vs cs_svf_rank@eq (macro-F1)")
for c in CL:
    t = g[(g.classifier == c) & g.sel.isin(["cs_svf U", "cs_svf_rank@eq"])].pivot_table(
        index="ds", columns="sel", values=["f1", "k"]).reindex(DS)
    t[("f1", "U - rank@eq")] = t[("f1", "cs_svf U")] - t[("f1", "cs_svf_rank@eq")]
    print(f"\n[{c}]")
    print(t.round(4).to_string())
    print(f"[{c}] datasets with U >= 0.01 better: {(t[('f1', 'U - rank@eq')] >= 0.01).sum()}/5")

BASE = ["random", "anova", "mi", "mrmr", "relieff", "l1_lr", "gain", "perm", "shap_topk", "rus_shap_topk",
        "perclass_shap_topk", "pineda_mi", "boruta", "rfecv"]
PERCLASS = {"perclass_shap_topk", "pineda_mi"}
SELS = ["all", "cs_svf U", "cs_svf E", "cs_svf_global", "cs_svf_rank", "cs_svf_rank@eq"]
for b in BASE:
    for v in ([b, b + "@eq"] if b not in ("boruta", "rfecv") else [b]):
        SELS += [f"{v} U", f"{v} E"] if b in PERCLASS else [v]
missing = [s for s in SELS if s not in set(g.sel)]
print("\nselectors missing from results:", missing)


def ranks(val, ds):
    out = {}
    for c in CL:
        w = g[(g.classifier == c) & g.ds.isin(ds)].pivot_table(index="sel", columns="ds", values=val).reindex(SELS)
        out[c] = w.rank(ascending=False, method="average").mean(axis=1)
    return pd.DataFrame(out)


print("\n(3) macro-F1, every selector (mean over 10 folds)")
for c in CL:
    t = wide("f1", SELS)[c].copy()
    t["avg_rank"] = ranks("f1", DS)[c]
    print(f"\n[{c}] macro-F1; avg_rank over 5 datasets (1 = best of {len(SELS)} rows)")
    print(t.round(4).to_string())
print("\n(3b) n_selected_union (mean over folds; same for every classifier, shown for xgb)")
print(wide("k", SELS)["xgb"].round(1).to_string())

DS4 = ["dermatology", "yeast", "page-blocks", "allbp"]
print("\n(4) minority recall (4 datasets; GCM has no single minority class so its value is NaN)")
for c in CL:
    t = wide("minrec", SELS, DS4)[c].copy()
    t["avg_rank"] = ranks("minrec", DS4)[c]
    print(f"\n[{c}] minority recall; avg_rank over 4 datasets (1 = best)")
    print(t.round(4).to_string())
nn = g[g.ds.isin(DS4) & (g.minrec_n < 10)]
print("\ncells averaged over fewer than 10 folds for minority recall (NaN folds dropped):")
print(nn[["sel", "ds", "classifier", "minrec_n"]].to_string(index=False) if len(nn) else "none")
