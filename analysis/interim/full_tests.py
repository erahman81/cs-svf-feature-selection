"""Interim per-dataset tables and significance tests on results_full (complete datasets only).
argv: repo root, output folder."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)
root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cols = ["dataset_id", "repeat", "fold", "selector", "classifier", "mode", "n_selected_union",
        "macro_f1", "minority_recall", "status"]
d = pd.concat([pd.read_csv(f, usecols=cols) for f in glob.glob(str(root / "results_full" / "*" / "*.csv"))])
d = d[d.status == "ok"]
d["sel"] = d.selector.where(d["mode"] == "global", d.selector + " " + d["mode"])
done = d.groupby("dataset_id").selector.nunique()
complete = sorted(done[done >= 31].index)
d = d[d.dataset_id.isin(complete)]
names = {r["openml_id"]: r["name"] for r in pd.read_csv(root / "data_meta" / "dataset_table.csv").to_dict("records")}
d["ds"] = d.dataset_id.map(names)
DS = [names[i] for i in complete]
CL = ["xgb", "rf", "lr"]

# Comparison set for the tests: CS-SVF variants, all features, each baseline at matched size
# (per-class baselines in mode U), plus Boruta and RFECV at their own size.
EQ = ["random@eq", "anova@eq", "mi@eq", "mrmr@eq", "relieff@eq", "l1_lr@eq", "gain@eq", "perm@eq",
      "shap_topk@eq", "rus_shap_topk@eq", "perclass_shap_topk@eq U", "pineda_mi@eq U"]
SET = ["cs_svf U", "cs_svf E", "cs_svf_global", "cs_svf_rank", "all", *EQ, "boruta", "rfecv"]

g = d.groupby(["sel", "ds", "classifier"]).agg(f1=("macro_f1", "mean"), k=("n_selected_union", "mean"),
                                               mr=("minority_recall", "mean")).reset_index()
lines = [f"Interim: {len(complete)} complete datasets; per-fold means over 10 folds; ok rows only.",
         f"Datasets: {', '.join(DS)}", ""]

# Per-dataset tables
tabs = []
for c in CL:
    w = g[(g.classifier == c) & g.sel.isin(SET)].pivot_table(index="ds", columns="sel", values="f1").reindex(DS)[SET]
    w.insert(0, "classifier", c)
    tabs.append(w)
pd.concat(tabs).round(4).to_csv(out / "per_dataset_macro_f1.csv")
k = g[(g.classifier == "xgb") & g.sel.isin(SET)].pivot_table(index="ds", columns="sel", values="k").reindex(DS)[SET]
k.round(1).to_csv(out / "per_dataset_n_selected.csv")
mr = []
for c in CL:
    w = g[(g.classifier == c) & g.sel.isin(SET)].pivot_table(index="ds", columns="sel", values="mr").reindex(DS)[SET]
    w.insert(0, "classifier", c)
    mr.append(w)
pd.concat(mr).round(4).to_csv(out / "per_dataset_minority_recall.csv")

# Friedman + Nemenyi critical difference, per classifier
lines.append("Friedman test over the comparison set (k = %d selectors, N = %d datasets)" % (len(SET), len(DS)))
ranks_all = {}
for c in CL:
    w = g[(g.classifier == c) & g.sel.isin(SET)].pivot_table(index="ds", columns="sel", values="f1").reindex(DS)[SET]
    chi, p = stats.friedmanchisquare(*[w[s].to_numpy() for s in SET])
    r = w.rank(axis=1, ascending=False, method="average").mean().sort_values()
    kk, N = len(SET), len(DS)
    q = stats.studentized_range.ppf(0.95, kk, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(kk * (kk + 1) / (6 * N))
    ranks_all[c] = r
    lines.append(f"[{c}] chi2 = {chi:.2f}, p = {p:.3g}; Nemenyi CD (alpha .05) = {cd:.2f} rank units")
    best = r.iloc[0]
    lines.append("  mean ranks: " + ", ".join(f"{s} {v:.2f}{'' if v - best <= cd else ' *'}" for s, v in r.items()))
    lines.append("  (* = significantly worse than the best-ranked selector by Nemenyi)")
pd.DataFrame(ranks_all).round(2).to_csv(out / "friedman_mean_ranks.csv")
lines.append("")

# Wilcoxon signed-rank: cs_svf U vs each other selector, per classifier, Holm-corrected within classifier
lines.append("Wilcoxon signed-rank, cs_svf U vs each selector (paired over datasets), Holm-adjusted per classifier")
rows = []
for c in CL:
    w = g[(g.classifier == c) & g.sel.isin(SET)].pivot_table(index="ds", columns="sel", values="f1").reindex(DS)[SET]
    res = []
    for s in SET:
        if s == "cs_svf U":
            continue
        diff = (w["cs_svf U"] - w[s]).to_numpy()
        nz = diff[diff != 0]
        p = stats.wilcoxon(nz).pvalue if len(nz) >= 1 else 1.0
        res.append([c, s, float(np.median(diff)), float(diff.mean()), int((diff > 0).sum()), int((diff < 0).sum()),
                    int((diff == 0).sum()), p])
    ps = np.array([x[-1] for x in res])
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    m = len(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    for x, a in zip(res, adj):
        rows.append(x + [a])
W = pd.DataFrame(rows, columns=["classifier", "vs", "median_diff", "mean_diff", "cs_wins", "cs_losses", "ties", "p", "p_holm"])
W.to_csv(out / "wilcoxon_cs_svf_U.csv", index=False)
for c in CL:
    lines.append(f"[{c}]")
    lines.append(W[W.classifier == c].drop(columns="classifier").round(4).to_string(index=False))
lines.append("")
lines.append("Files: per_dataset_macro_f1.csv, per_dataset_minority_recall.csv, per_dataset_n_selected.csv, "
             "friedman_mean_ranks.csv, wilcoxon_cs_svf_U.csv")
(out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
