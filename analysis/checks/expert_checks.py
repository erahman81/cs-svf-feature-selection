"""Read-only checks prompted by the expert feedback (Oct 24, 2026)."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 230, "display.max_rows", 300, "display.max_columns", 40)
root = Path(sys.argv[1])
CL = ["xgb", "rf", "lr"]
PILOT = {35, 181, 30, 40707, 1106}

cols = ["dataset_id", "repeat", "fold", "selector", "classifier", "mode", "n_selected_union", "p",
        "macro_f1", "minority_recall", "status"]
d = pd.concat([pd.read_csv(f, usecols=cols) for f in glob.glob(str(root / "results_full" / "*" / "*.csv"))])
d = d[d.status == "ok"]
d["sel"] = d.selector.where(d["mode"] == "global", d.selector + " " + d["mode"])
done = d.groupby("dataset_id").selector.nunique()
complete = sorted(done[done >= 31].index)
d = d[d.dataset_id.isin(complete)]
names = dict(pd.read_csv(root / "data_meta" / "dataset_table.csv")[["openml_id", "name"]].values)
d["ds"] = d.dataset_id.map(names)
print(f"complete datasets: {len(complete)}; selector variants: {d.sel.nunique()}; run labels: {d.selector.nunique()}")
g = d.groupby(["sel", "dataset_id", "ds", "classifier"]).agg(f1=("macro_f1", "mean"), k=("n_selected_union", "mean"),
                                                           p=("p", "first"), mr=("minority_recall", "mean")).reset_index()

print("\n[1] cs_svf_global minus all features, macro-F1, per dataset and classifier (sorted by worst)")
w = g[g.sel.isin(["cs_svf_global", "all"])].pivot_table(index=["ds", "dataset_id"], columns=["classifier", "sel"], values="f1")
loss = pd.DataFrame({c: w[(c, "cs_svf_global")] - w[(c, "all")] for c in CL})
loss["min"] = loss.min(axis=1)
print(loss.sort_values("min").round(4).to_string())
for c in CL:
    x = loss[c]
    print(f"  {c}: median {x.median():+.4f}, worst {x.min():+.4f}, datasets losing >0.01: {(x < -0.01).sum()}, >0.02: {(x < -0.02).sum()}")

print("\n[2] retained fraction k/p for cs_svf_global, per dataset")
r = g[(g.sel == "cs_svf_global") & (g.classifier == "xgb")][["ds", "dataset_id", "k", "p"]].copy()
r["frac"] = r.k / r.p
print(r.sort_values("frac").round(3).to_string(index=False))
print(f"  median {r.frac.median():.3f}, IQR {r.frac.quantile(.25):.3f}-{r.frac.quantile(.75):.3f}; "
      f"pooled sum(k)/sum(p) {r.k.sum() / r.p.sum():.3f}; GCM share of total p {r[r.ds == 'GCM'].p.sum() / r.p.sum():.2f}")
hi = r.p >= 300
print(f"  high-dim (p>=300, {hi.sum()} datasets) median frac {r[hi].frac.median():.3f}; others median {r[~hi].frac.median():.3f}")

EQG = ["random@eq", "anova@eq", "mi@eq", "mrmr@eq", "relieff@eq", "l1_lr@eq", "gain@eq", "perm@eq",
       "shap_topk@eq", "rus_shap_topk@eq", "perclass_shap_topk@eq U", "pineda_mi@eq U"]
SET = ["cs_svf_global", "cs_svf U", "cs_svf E", "cs_svf_rank", "all", *EQG, "boruta", "rfecv"]


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0; m = len(ps)
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    return adj


def wilcoxon_table(sub, primary):
    rows = []
    for c in CL:
        w = sub[(sub.classifier == c) & sub.sel.isin(SET)].pivot_table(index="ds", columns="sel", values="f1")[SET]
        res = []
        for s in SET:
            if s == primary:
                continue
            diff = (w[primary] - w[s]).to_numpy()
            nz = diff[diff != 0]
            p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
            res.append([c, s, np.median(diff), diff.mean(), (diff > 0).sum(), (diff < 0).sum(), p, diff.min()])
        adj = holm([x[6] for x in res])
        rows += [x + [a] for x, a in zip(res, adj)]
    return pd.DataFrame(rows, columns=["clf", "vs", "median_diff", "mean_diff", "wins", "losses", "p", "worst_diff", "p_holm"])


print("\n[3] Wilcoxon, cs_svf_global as primary (Holm per classifier) - all complete datasets")
W = wilcoxon_table(g, "cs_svf_global")
print(W.round(4).to_string(index=False))
sig = W[W.p_holm < 0.05]
print("  significant:", "; ".join(f"{r.clf}: {'better' if r.median_diff > 0 else 'worse'} than {r.vs}" for r in sig.itertuples()) or "none")

print("\n[4] Pilot vs non-pilot: cs_svf_global minus all and minus shap_topk@eq (mean, per classifier)")
for name, mask in (("pilot (5)", g.dataset_id.isin(PILOT)), ("non-pilot", ~g.dataset_id.isin(PILOT))):
    sub = g[mask]
    for other in ("all", "shap_topk@eq", "cs_svf U"):
        w = sub[sub.sel.isin(["cs_svf_global", other])].pivot_table(index="ds", columns=["classifier", "sel"], values="f1")
        s = "  ".join(f"{c} {(w[(c, 'cs_svf_global')] - w[(c, other)]).mean():+.4f}" for c in CL)
        print(f"  {name:10s} vs {other:13s}: {s}  (n={w.shape[0]})")

print("\n[5] cs_svf_rank: chosen k vs cs_svf_global k, and F1 gap, per dataset (xgb)")
a = g[(g.classifier == "xgb") & g.sel.isin(["cs_svf_rank", "cs_svf_global"])].pivot_table(index="ds", columns="sel", values=["k", "f1"])
a["f1_gap"] = a[("f1", "cs_svf_rank")] - a[("f1", "cs_svf_global")]
print(a.round(3).sort_values("f1_gap").to_string())

print("\n[6] minority recall, cs_svf_global minus all, per classifier: "
      + "  ".join(f"{c} {(g[(g.sel=='cs_svf_global')&(g.classifier==c)].set_index('ds').mr - g[(g.sel=='all')&(g.classifier==c)].set_index('ds').mr).mean():+.4f}" for c in CL))

# ---------------- synthetic FDP
syn = root / "results" / "synthetic"
A = pd.concat([pd.read_csv(syn / f"ablation_{x}.csv") for x in ("main", "signflip", "signflip_mc100")])
A = A[A.relevance == "signed"].copy()
A["fdp"] = np.where(A.n_selected > 0, A.n_noise_selected / A.n_selected.clip(lower=1), 0.0)
# true signal per cell: 3K + 3; a fallback can add at most 1 feature (global) or K (per class)
print("\n[7] FDP for global_equal, main design, signed: by configuration (mean over 5 reps, with SE)")
m = A[(A.design == "main") & (A.method == "global_equal")]
cfg = m.groupby(["q", "n_noise", "delta", "K", "ir"]).fdp.agg(["mean", "sem"]).reset_index()
cfg["above_q_2se"] = (cfg["mean"] - 2 * cfg["sem"]) > cfg.q
print(cfg.groupby(["q", "n_noise"]).agg(configs=("mean", "size"), mean_fdp=("mean", "mean"),
                                       configs_sig_above_q=("above_q_2se", "sum")).round(4).to_string())
print("\n[8] fallback bound: global_equal selects exactly 1 feature (the most a fallback can produce) in how many cells?")
print(A[A.method == "global_equal"].assign(one=lambda x: x.n_selected <= 1).groupby(["design", "q"]).one.mean().round(4).to_string())
print("  FDP excluding cells with <=1 selected (global_equal, main):")
print(m[m.n_selected > 1].groupby(["q", "n_noise"]).fdp.mean().round(4).to_string())
pc = A[(A.design == "main") & (A.method == "per_class_union")]
print("\n  per_class_union, main: share of cells with n_selected <= K (fallback-only possible):",
      round(float((pc.n_selected <= pc.K).mean()), 4))
