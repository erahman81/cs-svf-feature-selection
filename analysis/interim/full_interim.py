"""Interim read-only summary of results_full (completed datasets only)."""
import glob
import os
import sys

import pandas as pd

pd.set_option("display.width", 220, "display.max_rows", 200)
root = sys.argv[1]
fs = [f for f in glob.glob(f"{root}/results_full/*/*.csv")]
d = pd.concat([pd.read_csv(f, usecols=["dataset_id", "repeat", "fold", "selector", "classifier", "mode",
                                       "n_selected_union", "macro_f1", "minority_recall", "status"]) for f in fs])
d = d[d.status == "ok"]
d["sel"] = d.selector.where(d["mode"] == "global", d.selector + " " + d["mode"])
done = d.groupby("dataset_id").selector.nunique()
complete = done[done >= 31].index
print("complete datasets:", len(complete), "| in progress:", sorted(set(done.index) - set(complete)))
d = d[d.dataset_id.isin(complete)]
g = d.groupby(["sel", "dataset_id", "classifier"]).agg(f1=("macro_f1", "mean"), k=("n_selected_union", "mean"),
                                                       mr=("minority_recall", "mean")).reset_index()
CL = ["xgb", "rf", "lr"]

print("\nAverage rank by macro-F1 across complete datasets (1 = best), top 12 + CS-SVF rows")
R = {}
for c in CL:
    w = g[g.classifier == c].pivot_table(index="sel", columns="dataset_id", values="f1")
    R[c] = w.rank(ascending=False, method="average").mean(axis=1)
R = pd.DataFrame(R)
R["mean"] = R.mean(axis=1)
R = R.sort_values("mean")
R["pos"] = range(1, len(R) + 1)
print(R.head(12).round(1).to_string())
print(R.loc[[s for s in R.index if s.startswith("cs_svf") or s == "all"]].round(1).to_string())

print("\nCS-SVF (mode U) vs each size-matched baseline: datasets where CS-SVF macro-F1 is higher / lower / within 0.005")
U = g[g.sel == "cs_svf U"].set_index(["dataset_id", "classifier"]).f1
rows = []
for s in sorted(x for x in g.sel.unique() if x.endswith("@eq") or x.endswith("@eq U")):
    o = g[g.sel == s].set_index(["dataset_id", "classifier"]).f1
    diff = (U - o).dropna()
    rows.append(dict(baseline=s, n=len(diff), cs_higher=int((diff > 0.005).sum()), cs_lower=int((diff < -0.005).sum()),
                     tie=int((diff.abs() <= 0.005).sum()), mean_diff=round(diff.mean(), 4)))
print(pd.DataFrame(rows).sort_values("mean_diff").to_string(index=False))

print("\nmean features selected (union) and macro-F1, averaged over complete datasets and classifiers")
s = g.groupby("sel").agg(f1=("f1", "mean"), k=("k", "mean"), minrec=("mr", "mean")).sort_values("f1", ascending=False)
print(s.round(3).head(15).to_string())
print(s.loc[[x for x in s.index if x.startswith("cs_svf") or x == "all"]].round(3).to_string())
