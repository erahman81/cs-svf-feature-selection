"""Review arm B4 summary (Nov 18, 2026; evaluation only, descriptive).

Synthetic: pooled_shadow (sample-pooled mean |SHAP| + CS-SVF's shadow rule) against the CPU default CS-SVF run
on the same 360 cells (d013 default_cpu): smallest-class own-block recall, signal recall, noise selected and
subset size at q .01/.05/.20 (own size), and the pooled ranking at CS-SVF's size (matched size). Raw paired
Wilcoxon over cells and over configurations (mean of 5 replicates). Equal-weight pooled |SHAP| is secondary.

Real (only datasets with all 10 folds ok): cs_svf_global minus pooled_shadow per classifier and endpoint:
mean/median difference, wins/ties/losses (tie |d| <= .005), raw Wilcoxon and Holm over the 6 cells, Bayesian
signed-rank (ROPE .01); subset size; Nogueira and Jaccard stability across the 10 folds (names per fold, C-040),
with SHAP top-k at own size for reference.

Usage:  python analysis/review_2026_11_18/pooled_shadow_summary.py <repo root> <output dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from cssvf.datasets import BY_ID, cap_training_rows, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402

CK = ["delta", "K", "ir", "n_noise", "rep"]
CFG = ["delta", "K", "ir", "n_noise"]
MS = ["min_class_own_recall", "signal_recall", "n_noise_selected", "n_selected"]
FOLDS = [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)]
md = ["# Review arm B4: shadow-stopped sample-pooled mean |SHAP| (Nov 18, 2026)", "",
      "Evaluation only; descriptive, raw p-values unless marked Holm.", ""]


def wilcox(x):
    x = np.asarray(x, float); nz = x[np.abs(x) > 1e-12]
    return stats.wilcoxon(nz).pvalue if len(nz) else 1.0


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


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


# ------------------------------------------------------------------ synthetic
P = pd.read_csv(root / "results_review_2026_11_18/synthetic/pooled_shadow_main.csv")
A = pd.read_csv(root / "results/synthetic/d013_ablations_synthetic_cpu.csv")
R = A[(A.variant == "default_cpu") & (A.method == "global") & A.q.notna()]
srows = []
for q in (0.01, 0.05, 0.2):
    Rq = R[np.isclose(R.q, q)].set_index(CK)
    for method in ("pooled_prior", "pooled_prior_matched", "pooled_equal"):
        Pq = P[(P.method == method) & np.isclose(P.q, q)].set_index(CK)
        j = Pq[MS].join(Rq[MS], rsuffix="_cs", how="inner")
        row = dict(q=q, arm=method, cells=len(j))
        for m in MS:
            d = j[m + "_cs"] - j[m]          # CS-SVF minus pooled
            g = d.groupby(level=CFG).mean()
            row.update({f"{m}_pooled": j[m].mean(), f"{m}_cs_svf": j[m + "_cs"].mean(), f"{m}_diff": d.mean(),
                        f"{m}_p_cells": wilcox(d), f"{m}_p_configs": wilcox(g),
                        f"{m}_cs_higher_cells": int((d > 1e-12).sum()), f"{m}_cs_lower_cells": int((d < -1e-12).sum())})
        srows.append(row)
S = pd.DataFrame(srows); S.to_csv(out / "b4_synthetic.csv", index=False)
md += ["## Synthetic main design (CPU, paired with the CPU default CS-SVF run)", "",
       "Diff = CS-SVF minus pooled arm; p over cells / over configurations; cells CS-SVF higher / lower.", "",
       "| q | Arm | Cells | Own recall CS-SVF / pooled (diff; p; hi/lo) | Signal recall | Noise selected | Size |",
       "|---|---|---|---|---|---|---|"]
for r in S.itertuples():
    cells = []
    for m in MS:
        g = lambda s: getattr(r, f"{m}_{s}")
        cells.append(f"{g('cs_svf'):.3f} / {g('pooled'):.3f} ({g('diff'):+.3f}; {g('p_cells'):.2g} / {g('p_configs'):.2g}; "
                     f"{g('cs_higher_cells')}/{g('cs_lower_cells')})")
    md.append(f"| {r.q} | {r.arm} | {r.cells} | " + " | ".join(cells) + " |")
md.append("")

# ------------------------------------------------------------------ real
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)
rr = root / "results_review_2026_11_18"
frames = []
for d in sorted(int(p.name) for p in rr.iterdir() if p.is_dir() and p.name.isdigit()):
    for f in (rr / str(d)).glob("pooled_shadow__*.csv"):
        frames.append(pd.read_csv(f))
    for f in (root / "results_full" / str(d)).glob("cs_svf_global__*.csv"):
        frames.append(pd.read_csv(f))
    for f in (root / "results_full" / str(d)).glob("shap_topk__*.csv"):
        frames.append(pd.read_csv(f))
if frames:
    D = pd.concat(frames, ignore_index=True)
    ok = D[D.status == "ok"]
    G = ok.groupby(["selector", "dataset_id", "classifier"]).agg(
        folds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), balanced_acc=("balanced_acc", "mean"),
        k=("n_selected_union", "median"), p=("p", "median")).reset_index()
    G = G[G.folds == 10]
    done = sorted(set(G[G.selector == "pooled_shadow"].dataset_id))
    G = G[G.dataset_id.isin(done)]
    md += [f"## Real benchmark: {len(done)} of 22 datasets complete", "",
           "Datasets: " + ", ".join(names[d] for d in done), ""]
    rows = []
    for metric in ("macro_f1", "balanced_acc"):
        for c in ("xgb", "rf", "lr"):
            w = G[G.classifier == c].pivot_table(index="dataset_id", columns="selector", values=metric)[
                ["cs_svf_global", "pooled_shadow"]].dropna()
            x = (w.cs_svf_global - w.pooled_shadow).to_numpy()
            pl, pr_, prt = bsr(x, 0.01)
            rows.append(dict(metric=metric, classifier=c, n=len(x), mean_diff=x.mean(), median_diff=np.median(x),
                             wins=int((x > .005).sum()), ties=int((np.abs(x) <= .005).sum()), losses=int((x < -.005).sum()),
                             worst=x.min(), best=x.max(), p=wilcox(x), P_pooled_better=pl, P_rope=pr_, P_cs_svf_better=prt))
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p); T.to_csv(out / "b4_real_accuracy.csv", index=False)
    md += ["### Accuracy, CS-SVF minus pooled arm (dataset means over 10 folds)", "",
           "| Metric | Classifier | n | Mean | Median | W/T/L (tie .005) | Worst / best | p | Holm p (6) | P(pooled better / ROPE .01 / CS-SVF better) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        md.append(f"| {r.metric} | {r.classifier} | {r.n} | {r.mean_diff:+.4f} | {r.median_diff:+.4f} | {r.wins}/{r.ties}/{r.losses} | "
                  f"{r.worst:+.3f} / {r.best:+.3f} | {r.p:.3g} | {r.p_holm:.3g} | {r.P_pooled_better:.3f} / {r.P_rope:.3f} / {r.P_cs_svf_better:.3f} |")
    K = G[G.classifier == "xgb"].assign(frac=lambda x: x.k / x.p).pivot_table(index="dataset_id", columns="selector", values="frac")
    kk = G[G.classifier == "xgb"].pivot_table(index="dataset_id", columns="selector", values="k")
    md += ["", f"- **Subset size (median fold k):** median retained fraction CS-SVF {K.cs_svf_global.median():.3f}, "
           f"pooled {K.pooled_shadow.median():.3f}; pooled larger on {int((kk.pooled_shadow > kk.cs_svf_global).sum())}, "
           f"smaller on {int((kk.pooled_shadow < kk.cs_svf_global).sum())} datasets. Per dataset: " +
           "; ".join(f"{names[d]} {kk.loc[d, 'cs_svf_global']:g} vs {kk.loc[d, 'pooled_shadow']:g}" for d in kk.index), ""]

    def nogueira(Z):
        M, dd = Z.shape; kbar = Z.sum(1).mean()
        if kbar <= 0 or kbar >= dd:
            return np.nan
        ph = Z.mean(0)
        return 1 - (M / (M - 1) * ph * (1 - ph)).mean() / ((kbar / dd) * (1 - kbar / dd))

    def jacc(sets):
        v = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if (a | b)]
        return float(np.mean(v)) if v else np.nan

    st = []
    for d in done:
        X_raw, y_raw, _ = load_raw(int(d), str(root / "openml_cache"))
        X_df, y, _rep = clean(X_raw, y_raw, BY_ID[int(d)])
        nm = {}
        for fold in FOLDS:
            split = load_split(int(d), *fold, str(root / "splits"))
            tr = np.asarray(split["train"])
            if BY_ID[int(d)].capped:
                tr = cap_training_rows(tr, y, split["seed"])
            nm[fold] = list(make_preprocessor(X_df).fit(X_df.iloc[tr]).get_feature_names_out())
        uni = sorted(set().union(*nm.values())); pos = {n: i for i, n in enumerate(uni)}
        for lab, base in (("cs_svf_global", root / "results_full"), ("shap_topk", root / "results_full"), ("pooled_shadow", rr)):
            fs = [base / str(d) / "subsets" / f"{lab}_r{r}_f{f}.json" for r, f in FOLDS]
            if not all(f.exists() for f in fs):
                continue
            Z = np.zeros((len(FOLDS), len(uni)), int); sets = []
            for i, (f, fold) in enumerate(zip(fs, FOLDS)):
                S_ = {nm[fold][j] for j in json.loads(f.read_text())["union"]}; sets.append(S_); Z[i, [pos[n] for n in S_]] = 1
            st.append(dict(dataset_id=d, ds=names[d], sel=lab, nogueira=nogueira(Z), jaccard=jacc(sets)))
    ST = pd.DataFrame(st); ST.to_csv(out / "b4_real_stability.csv", index=False)
    md += ["### Stability across the 10 outer folds (names per fold)", "",
           "| Selector | Nogueira median | Jaccard median | Datasets defined |", "|---|---|---|---|"]
    for lab in ("cs_svf_global", "pooled_shadow", "shap_topk"):
        x = ST[ST.sel == lab]
        md.append(f"| {lab} | {x.nogueira.median():.3f} | {x.jaccard.median():.3f} | {x.nogueira.notna().sum()} |")
    for other in ("pooled_shadow", "shap_topk"):
        for m in ("nogueira", "jaccard"):
            w = ST.pivot_table(index="ds", columns="sel", values=m)
            if other not in w:
                continue
            w = w[["cs_svf_global", other]].dropna(); x = (w.cs_svf_global - w[other]).to_numpy()
            md.append(f"- CS-SVF minus {other}, {m}: n {len(x)}, paired median {np.median(x):+.3f}, "
                      f"higher/lower {int((x > 1e-12).sum())}/{int((x < -1e-12).sum())}, raw p {wilcox(x):.3g}")
    w = ST.pivot_table(index="ds", columns="sel", values="nogueira")
    if {"pooled_shadow", "shap_topk"} <= set(w):
        w2 = w[["pooled_shadow", "shap_topk"]].dropna(); x = (w2.pooled_shadow - w2.shap_topk).to_numpy()
        md.append(f"- pooled minus SHAP top-k (own size), nogueira: n {len(x)}, paired median {np.median(x):+.3f}, "
                  f"higher/lower {int((x > 1e-12).sum())}/{int((x < -1e-12).sum())}, raw p {wilcox(x):.3g}")
    md.append("")
(out / "b4_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
