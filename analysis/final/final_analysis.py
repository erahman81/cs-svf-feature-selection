"""Final 22-dataset analysis per analysis_plan.md (Oct 24, 2026). Read-only. argv: repo root, output dir."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30)
root, out = Path(sys.argv[1]), Path(sys.argv[2])
CL = ["xgb", "rf", "lr"]
PILOT = {35, 181, 30, 40707, 1106}
PRIMARY = "cs_svf_global"
SET = ["all", "cs_svf U", "shap_topk@eq", "perclass_shap_topk@eq U", "gain@eq", "mrmr@eq", "anova@eq",
       "relieff@eq", "l1_lr@eq", "boruta", "rfecv", "random@eq"]
cols = ["dataset_id", "repeat", "fold", "selector", "classifier", "mode", "n_selected_union", "p",
        "macro_f1", "minority_recall", "status"]
d = pd.concat([pd.read_csv(f, usecols=cols) for f in glob.glob(str(root / "results_full/*/*.csv"))
               if "cs_svf_global_raw" not in f])
d = d[d.status == "ok"]
d["sel"] = d.selector.where(d["mode"] == "global", d.selector + " " + d["mode"])
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)
d["ds"] = d.dataset_id.map(names)
assert d.dataset_id.nunique() == 22
g = d.groupby(["sel", "dataset_id", "ds", "classifier"]).agg(f1=("macro_f1", "mean"), mr=("minority_recall", "mean")).reset_index()
L = []


def P(*a):
    s = " ".join(str(x) for x in a)
    L.append(s)
    print(s)


def wide(val, sels, c):
    return g[(g.classifier == c) & g.sel.isin(sels)].pivot_table(index="ds", columns="sel", values=val)[sels]


P("Final 22-dataset analysis (retrospective plan, Oct 24, 2026). Primary: cs_svf_global; endpoint macro-F1, per classifier.")

# 1 Friedman + Nemenyi
P("\n[1] Friedman + Nemenyi over cs_svf_global and the 12-selector set (k = 13, N = 22)")
rank_rows = {}
for c in CL:
    w = wide("f1", [PRIMARY, *SET], c)
    chi, p = stats.friedmanchisquare(*[w[s].to_numpy() for s in w.columns])
    r = w.rank(axis=1, ascending=False, method="average").mean().sort_values()
    k, N = w.shape[1], w.shape[0]
    cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    rank_rows[c] = r
    P(f"  {c}: chi2 {chi:.2f}, p {p:.2e}, CD {cd:.2f}; best {r.index[0]} {r.iloc[0]:.2f}; cs_svf_global {r[PRIMARY]:.2f}")
    P("    worse than cs_svf_global by > CD: " + (", ".join(s for s, v in r.items() if v - r[PRIMARY] > cd) or "none"))
    P("    better than cs_svf_global by > CD: " + (", ".join(s for s, v in r.items() if r[PRIMARY] - v > cd) or "none"))
pd.DataFrame(rank_rows).round(3).to_csv(out / "friedman_mean_ranks.csv")


# 2 Wilcoxon, Holm
def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


P("\n[2] Wilcoxon signed-rank, cs_svf_global minus each selector, Holm per classifier")
W = []
for c in CL:
    w = wide("f1", [PRIMARY, *SET], c)
    res = []
    for s in SET:
        x = (w[PRIMARY] - w[s]).to_numpy()
        nz = x[np.abs(x) > 1e-12]
        p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
        res.append(dict(classifier=c, vs=s, median_diff=np.median(x), mean_diff=x.mean(), wins=int((x > 1e-12).sum()),
                        losses=int((x < -1e-12).sum()), ties=int((np.abs(x) <= 1e-12).sum()), worst=x.min(), p=p))
    for r_, a in zip(res, holm([r_["p"] for r_ in res])):
        r_["p_holm"] = a
    W += res
W = pd.DataFrame(W)
W.to_csv(out / "wilcoxon_holm.csv", index=False)
for c in CL:
    sub = W[W.classifier == c]
    P(f"  {c}: better than " + (", ".join(f"{r.vs} (p {r.p_holm:.3f})" for r in sub[(sub.p_holm < .05) & (sub.median_diff >= 0) & (sub.mean_diff > 0)].itertuples()) or "none")
      + "; worse than " + (", ".join(f"{r.vs} (p {r.p_holm:.3f})" for r in sub[(sub.p_holm < .05) & (sub.mean_diff < 0)].itertuples()) or "none"))
P(W.round(4).to_string(index=False))


# 3 Bayesian signed-rank (Benavoli et al. 2017)
def bayes_signed_rank(x, rope, s=0.5, n_samples=50000, seed=0):
    """Posterior P(left), P(rope), P(right) for diffs x (positive = primary better)."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([[0.0], np.asarray(x, float)])       # pseudo-observation at 0
    alpha = np.concatenate([[s], np.ones(len(x))])
    pair = z[:, None] + z[None, :]
    left, rp, right = (pair < -2 * rope), (np.abs(pair) <= 2 * rope), (pair > 2 * rope)
    wins = np.zeros(3)
    for chunk in range(0, n_samples, 5000):
        wts = rng.dirichlet(alpha, size=min(5000, n_samples - chunk))   # (S, n+1)
        th = np.stack([np.einsum("si,ij,sj->s", wts, m.astype(float), wts) for m in (left, rp, right)], axis=1)
        wins += np.bincount(th.argmax(axis=1), minlength=3)
    return wins / n_samples


P("\n[3] Bayesian signed-rank, cs_svf_global minus other (P(left) = other better, P(right) = cs_svf_global better)")
B = []
for other in ("all", "shap_topk@eq"):
    for c in CL:
        w = wide("f1", [PRIMARY, other], c)
        x = (w[PRIMARY] - w[other]).to_numpy()
        for rope in (0.005, 0.01, 0.02):
            pl, pr, prt = bayes_signed_rank(x, rope)
            B.append(dict(vs=other, classifier=c, rope=rope, P_left=pl, P_rope=pr, P_right=prt))
B = pd.DataFrame(B)
B.to_csv(out / "bayes_signed_rank.csv", index=False)
P(B.round(3).to_string(index=False))

# 4 per-dataset tables
P("\n[4] Per-dataset macro-F1: cs_svf_global minus all features")
loss = pd.DataFrame({c: wide("f1", [PRIMARY, "all"], c).pipe(lambda w: w[PRIMARY] - w["all"]) for c in CL})
loss["worst"] = loss.min(axis=1)
loss = loss.sort_values("worst")
loss.round(4).to_csv(out / "loss_vs_all.csv")
P(loss.round(4).to_string())
for c in CL:
    P(f"  {c}: median {loss[c].median():+.4f}; losing > .01: {(loss[c] < -.01).sum()}, > .02: {(loss[c] < -.02).sum()}, > .05: {(loss[c] < -.05).sum()}")

P("\n[5] Retained fraction k/p of cs_svf_global (median over folds)")
k = d[(d.sel == PRIMARY) & (d.classifier == "xgb")].assign(frac=lambda x: x.n_selected_union / x.p)
fr = k.groupby("ds").agg(median_frac=("frac", "median"), median_k=("n_selected_union", "median"), p=("p", "median")).sort_values("median_frac")
fr.round(3).to_csv(out / "retained_fraction.csv")
P(fr.round(3).to_string())
wd = fr[fr.p >= 300]
P(f"  all 22: median {fr.median_frac.median():.3f}, IQR {fr.median_frac.quantile(.25):.3f}-{fr.median_frac.quantile(.75):.3f}; "
  f"keeps every feature on {(fr.median_frac >= 1).sum()} datasets")
P(f"  wide (p >= 300, n={len(wd)}: {', '.join(wd.index)}): median {wd.median_frac.median():.3f}, IQR {wd.median_frac.quantile(.25):.3f}-{wd.median_frac.quantile(.75):.3f}")
nw = fr[fr.p < 300]
P(f"  narrow (p < 300, n={len(nw)}): median {nw.median_frac.median():.3f}, IQR {nw.median_frac.quantile(.25):.3f}-{nw.median_frac.quantile(.75):.3f}")

P("\n[6] Minority-class recall, cs_svf_global vs all features")
mr = pd.concat({c: wide("mr", [PRIMARY, "all"], c) for c in CL}, axis=1).dropna()
mrd = pd.DataFrame({c: mr[(c, PRIMARY)] - mr[(c, "all")] for c in CL})
mr.round(4).to_csv(out / "minority_recall.csv")
P(f"  datasets with a minority class: {len(mr)}")
for c in CL:
    x = mrd[c].to_numpy(); nz = x[np.abs(x) > 1e-12]
    P(f"  {c}: cs_svf_global {mr[(c, PRIMARY)].mean():.4f} vs all {mr[(c, 'all')].mean():.4f}; median diff {np.median(x):+.4f}; "
      f"higher {(x > 1e-12).sum()}, lower {(x < -1e-12).sum()}; Wilcoxon p {stats.wilcoxon(nz).pvalue if len(nz) else 1:.3f}")

P("\n[7] Sensitivity: pilot (5) vs non-pilot (17), mean macro-F1 difference cs_svf_global minus other")
rows = []
for grp, mask in (("pilot", g.dataset_id.isin(PILOT)), ("non-pilot", ~g.dataset_id.isin(PILOT))):
    for other in ("all", "shap_topk@eq", "cs_svf U", "anova@eq", "boruta"):
        for c in CL:
            w = g[mask & (g.classifier == c) & g.sel.isin([PRIMARY, other])].pivot_table(index="ds", columns="sel", values="f1")
            x = (w[PRIMARY] - w[other]).to_numpy()
            rows.append(dict(group=grp, vs=other, classifier=c, n=len(x), mean_diff=x.mean(), median_diff=np.median(x)))
S = pd.DataFrame(rows)
S.to_csv(out / "sensitivity_pilot.csv", index=False)
P(S.pivot_table(index=["vs", "classifier"], columns="group", values="mean_diff").round(4).to_string())

P("\n[8] Stability (Nogueira) from analysis_interim_2026-10-24/stability")
st = pd.read_csv(root.parent.parent / "analysis_interim_2026-10-24" / "stability" / "stability_per_dataset.csv")
sw = pd.read_csv(root.parent.parent / "analysis_interim_2026-10-24" / "stability" / "stability_wilcoxon.csv")
sm = st.groupby("selector").agg(datasets=("nogueira", lambda x: x.notna().sum()), median_nogueira=("nogueira", "median"),
                                median_jaccard=("jaccard", "median")).sort_values("median_nogueira", ascending=False)
sm.round(3).to_csv(out / "stability_summary.csv")
P(sm.round(3).to_string())
P(sw.round(4).to_string(index=False))
(out / "results_summary.txt").write_text("\n".join(L), encoding="utf-8")
