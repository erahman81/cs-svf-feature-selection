"""Review checks B1-B3 (Nov 18, 2026; evaluation only, stored outputs only, no refitting).

B1  Primary real-data tests restricted to the 17 non-pilot datasets: Holm-corrected Wilcoxon (same two
    families, per classifier and metric), Friedman on the three method sets, Bayesian signed-rank (ROPE .01,
    with .005 and .02) for all features, SHAP top-k (own and matched) and Powershap. Same code paths as
    analysis/final_v2/final_analysis_v2.py, with PILOT datasets dropped before any test.
B2  Synthetic descriptive tests with the configuration (mean over its 5 replicates) as the unit:
    Table 10 ablations (72 configurations; A8 23), class contrast vs raw at q .01/.05/.20 (72), and the
    nonlinear decision-rule table (48). The pre-registered nonlinear rule keeps its stated unit (cells);
    this is a sensitivity analysis only.
B3  Table 10 reference rows: the CPU default (360 cells), the GPU reference (360) and the GPU reference on
    A8's 115 cells, with mean subset size, and every variant's subset-size change.

Usage:  python analysis/review_2026_11_18/quick_checks.py <repo root> <output dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
CL = ["xgb", "rf", "lr"]
MET = ["macro_f1", "balanced_acc"]
PILOT = {35, 181, 30, 40707, 1106}
PRIMARY = "cs_svf_global"
ABLATION = ("cs_svf_global_raw", "cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample",
            "cs_svf_global_unbalanced")
CK = ["delta", "K", "ir", "n_noise", "rep"]
CFG = ["delta", "K", "ir", "n_noise"]
md = ["# Review checks B1-B3 (Nov 18, 2026)", "", "Evaluation only, from stored outputs. Retrospective and descriptive.", ""]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def wilcox(x):
    nz = x[np.abs(x) > 1e-12]
    return stats.wilcoxon(nz).pvalue if len(nz) else 1.0


def bsr(x, rope, s=0.5, n=50000, seed=0):   # identical to final_analysis_v2.py
    rng = np.random.default_rng(seed)
    z = np.concatenate([[0.0], x]); a = np.concatenate([[s], np.ones(len(x))])
    pr = z[:, None] + z[None, :]
    ms = [(pr < -2 * rope).astype(float), (np.abs(pr) <= 2 * rope).astype(float), (pr > 2 * rope).astype(float)]
    wins = np.zeros(3)
    for k in range(0, n, 5000):
        w = rng.dirichlet(a, size=min(5000, n - k))
        th = np.stack([np.einsum("si,ij,sj->s", w, m, w) for m in ms], 1)
        wins += np.bincount(th.argmax(1), minlength=3)
    return wins / n


# ------------------------------------------------------------------ B1
frames = []
for d in sorted(int(p.name) for p in (root / "results_full").iterdir() if p.is_dir() and p.name.isdigit()):
    for f in (root / "results_full" / str(d)).glob("*__*.csv"):
        if f.name.rsplit("__", 1)[0] in ABLATION:
            continue
        frames.append(pd.read_csv(f, usecols=["dataset_id", "repeat", "fold", "selector", "classifier", "mode",
                                              "macro_f1", "balanced_acc", "status"]))
D = pd.concat(frames, ignore_index=True)
D["sel"] = D.selector.where(D["mode"] == "global", D.selector + " " + D["mode"])
G = D[D.status == "ok"].groupby(["sel", "dataset_id", "classifier"]).agg(
    folds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), balanced_acc=("balanced_acc", "mean")).reset_index()
complete_all = G[G.folds == 10]
sels = sorted(complete_all.sel.unique())
EQ = [s for s in sels if "@eq" in s and not s.startswith("cs_svf_rank@eq")]
OWN = [s for s in sels if "@eq" not in s and s not in (PRIMARY, "shap_select_val50")]
res_all = {}
for subset, cdf in (("all 22", complete_all), ("non-pilot 17", complete_all[~complete_all.dataset_id.isin(PILOT)])):
    def wide(metric, c, cols, cdf=cdf):
        return cdf[(cdf.classifier == c) & cdf.sel.isin(cols)].pivot_table(index="dataset_id", columns="sel", values=metric)
    rows = []
    for fam, members in (("matched size", EQ), ("own size", OWN)):
        for metric in MET:
            for c in CL:
                res = []
                for s in members:
                    w = wide(metric, c, [PRIMARY, s]).dropna()
                    x = (w[PRIMARY] - w[s]).to_numpy()
                    res.append(dict(datasets=subset, family=fam, metric=metric, classifier=c, vs=s, n=len(x),
                                    mean_diff=x.mean(), median_diff=np.median(x), p=wilcox(x)))
                for r_, a in zip(res, holm([r_["p"] for r_ in res])):
                    r_["p_holm"] = a
                rows += res
    W = pd.DataFrame(rows); res_all[subset] = W
    fr = []
    for fam, members, drop in (("matched size", EQ, None), ("own size", OWN, "shap_select"), ("own size", OWN, None)):
        cols = [PRIMARY] + [s for s in members if s != drop]
        for metric in MET:
            for c in CL:
                w = wide(metric, c, cols).dropna()
                st, p = stats.friedmanchisquare(*[w[s].to_numpy() for s in cols])
                rk = w[cols].rank(axis=1, ascending=False).mean()
                fr.append(dict(datasets=subset, family=fam + (f" without {drop}" if drop else " with shap_select"),
                               metric=metric, classifier=c, methods=len(cols), n=len(w), chi2=st, p=p,
                               primary_mean_rank=rk[PRIMARY], primary_position=int((rk < rk[PRIMARY]).sum()) + 1))
    brows = []
    for metric in MET:
        for other in ("all", "shap_topk", "shap_topk@eq", "powershap"):
            for c in CL:
                w = wide(metric, c, [PRIMARY, other]).dropna()
                x = (w[PRIMARY] - w[other]).to_numpy()
                for rope in (0.01, 0.005, 0.02):
                    pl, pr_, prt = bsr(x, rope)
                    brows.append(dict(datasets=subset, metric=metric, vs=other, classifier=c, n=len(x), rope=rope,
                                      P_other_better=pl, P_rope=pr_, P_cs_svf_better=prt))
    tag = subset.replace(" ", "_")
    W.to_csv(out / f"b1_wilcoxon_holm_{tag}.csv", index=False)
    pd.DataFrame(fr).to_csv(out / f"b1_friedman_{tag}.csv", index=False)
    pd.DataFrame(brows).to_csv(out / f"b1_bayes_{tag}.csv", index=False)

md += ["## B1. Primary tests on the 17 non-pilot datasets", "",
       "Significant Holm cells (p_holm < .05) per family: all 22 datasets against the 17 non-pilot datasets.", "",
       "| Family | Metric | Classifier | CS-SVF better (22) | CS-SVF worse (22) | CS-SVF better (17) | CS-SVF worse (17) |",
       "|---|---|---|---|---|---|---|"]
for fam in ("matched size", "own size"):
    for metric in MET:
        for c in CL:
            cells = []
            for subset in ("all 22", "non-pilot 17"):
                W = res_all[subset]
                s = W[(W.family == fam) & (W.metric == metric) & (W.classifier == c) & (W.p_holm < .05)]
                cells += [", ".join(s[s.mean_diff > 0].vs) or "none", ", ".join(s[s.mean_diff < 0].vs) or "none"]
            md.append(f"| {fam} | {metric} | {c} | " + " | ".join(cells) + " |")
md.append("")

# ------------------------------------------------------------------ B2 and B3
syn = root / "results" / "synthetic"
b2 = []


def cfg_test(a: pd.Series, b: pd.Series, label: str, q=None, metric=""):
    j = pd.concat([a, b], axis=1, keys=["v", "r"]).dropna()
    cells_p = wilcox((j.v - j.r).to_numpy())
    g = j.groupby(level=CFG).mean()
    x = (g.v - g.r).to_numpy()
    b2.append(dict(comparison=label, metric=metric, q=q, cells=len(j), configurations=len(g),
                   mean_delta=(j.v - j.r).mean(), p_cells=cells_p, p_configurations=wilcox(x),
                   higher_configs=int((x > 1e-12).sum()), lower_configs=int((x < -1e-12).sum())))


b3 = []
for part, ref in (("cpu", "default_cpu"), ("gpu", "reference_gpu")):
    A = pd.read_csv(syn / f"d013_ablations_synthetic_{part}.csv")
    A = A[(A.method == "global") & ((A.q == 0.05) | A.q.isna())]
    R = A[A.variant == ref].set_index(CK)
    b3.append(dict(row=f"{ref} (all cells)", cells=len(R), min_class_own_recall=R.min_class_own_recall.mean(),
                   signal_recall=R.signal_recall.mean(), n_noise_selected=R.n_noise_selected.mean(),
                   n_selected=R.n_selected.mean()))
    for v in [x for x in A.variant.unique() if x != ref]:
        V = A[A.variant == v].set_index(CK)
        j = V.join(R, rsuffix="_ref", how="inner")
        if v == "A8_rf":
            Rj = j[[c + "_ref" for c in ("min_class_own_recall", "signal_recall", "n_noise_selected", "n_selected")]]
            b3.append(dict(row=f"{ref} on the A8 cells", cells=len(j), min_class_own_recall=Rj.iloc[:, 0].mean(),
                           signal_recall=Rj.iloc[:, 1].mean(), n_noise_selected=Rj.iloc[:, 2].mean(),
                           n_selected=Rj.iloc[:, 3].mean()))
        b3.append(dict(row=v, cells=len(j), min_class_own_recall=j.min_class_own_recall.mean(),
                       signal_recall=j.signal_recall.mean(), n_noise_selected=j.n_noise_selected.mean(),
                       n_selected=j.n_selected.mean(), n_selected_delta=(j.n_selected - j.n_selected_ref).mean(),
                       n_selected_p=wilcox((j.n_selected - j.n_selected_ref).to_numpy())))
        for m in ("min_class_own_recall", "signal_recall", "n_noise_selected"):
            cfg_test(V[m], R[m], f"Table 10: {v} vs {ref}", 0.05, m)
pd.DataFrame(b3).to_csv(out / "b3_table10_reference_rows.csv", index=False)

# contrast vs raw (A2): contrast = signed global_equal rows of ablation_main.csv, raw = contrast_raw_main.csv
C = pd.read_csv(syn / "ablation_main.csv"); Rw = pd.read_csv(syn / "contrast_raw_main.csv")
for q in (0.01, 0.05, 0.2):
    a = C[(C.relevance == "signed") & (C.method == "global_equal") & np.isclose(C.q, q)].set_index(CK).min_class_own_recall
    b = Rw[(Rw.method == "global_equal") & np.isclose(Rw.q, q)].set_index(CK).min_class_own_recall
    cfg_test(a, b, "A2: contrast vs raw, global subset", q, "min_class_own_recall")

# nonlinear decision-rule table on configuration means
N = pd.read_csv(syn / "nonlinear_main.csv")
for blk in ("min_I", "min_V", "min_L"):
    for q in (0.01, 0.05, 0.2):
        a = N[(N.method == "cs_svf_global") & np.isclose(N.q, q)].set_index(CK)[blk]
        b = N[(N.method == "anova") & (N.size_rule == "@global") & np.isclose(N.q, q)].set_index(CK)[blk]
        cfg_test(a, b, "Nonlinear: CS-SVF vs ANOVA at matched size", q, blk)
B2 = pd.DataFrame(b2); B2.to_csv(out / "b2_synthetic_configuration_unit.csv", index=False)

md += ["## B2. Synthetic tests with the configuration as the unit", "",
       "| Comparison | Metric | q | Cells | Configurations | Mean Δ | p (cells) | p (configurations) | Configs higher / lower |",
       "|---|---|---|---|---|---|---|---|---|"]
for r in B2.itertuples():
    md.append(f"| {r.comparison} | {r.metric} | {r.q} | {r.cells} | {r.configurations} | {r.mean_delta:+.3f} | "
              f"{r.p_cells:.2g} | {r.p_configurations:.2g} | {r.higher_configs} / {r.lower_configs} |")
md += ["", "## B3. Table 10 reference rows (q = .05)", "",
       "| Row | Cells | Smallest-class own recall | Signal recall | Noise selected | Mean size | Size Δ | Size p |",
       "|---|---|---|---|---|---|---|---|"]
for r in pd.DataFrame(b3).itertuples():
    sd = getattr(r, "n_selected_delta", np.nan); sp = getattr(r, "n_selected_p", np.nan)
    md.append(f"| {r.row} | {r.cells} | {r.min_class_own_recall:.3f} | {r.signal_recall:.3f} | {r.n_noise_selected:.2f} | "
              f"{r.n_selected:.1f} | {'' if pd.isna(sd) else f'{sd:+.1f}'} | {'' if pd.isna(sp) else f'{sp:.2g}'} |")
(out / "quick_checks.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
