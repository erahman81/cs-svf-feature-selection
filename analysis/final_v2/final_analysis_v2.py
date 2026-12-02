"""analysis_final_v2 (Oct 28, 2026): the 22-dataset analysis redone to protocol.

RETROSPECTIVE. The plan (analysis/final/analysis_plan.md plus v2_plan_additions.md and D-013a)
was fixed after interim results had been seen; nothing here is confirmatory.

Primary method: cs_svf_global. Co-primary endpoints: macro-F1 and balanced accuracy, per
classifier, never averaged across classifiers. Inference unit: the dataset.

Families (Holm within each family, per classifier and metric):
  matched size  every @eq variant run (rankers cut to cs_svf_global's per-fold size)
  own size      every own-size selector run, plus all features; shap-select is tested on the
                datasets where it completed (its N is smaller), shap_select_val50 is a
                sensitivity arm reported outside the family
Friedman omnibus per family (complete cases), added Oct 30 (D-022). No Nemenyi. Ablation labels (cs_svf_global_raw, cs_svf_global_pct*, _insample, _unbalanced)
are excluded from the comparison families.

Usage:  python analysis/final_v2/final_analysis_v2.py <repo root> <output dir>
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

CL = ["xgb", "rf", "lr"]
MET = {"macro_f1": "Macro-F1", "balanced_acc": "Balanced accuracy"}
PILOT = {35, 181, 30, 40707, 1106}
PRIMARY = "cs_svf_global"
ABLATION = ("cs_svf_global_raw", "cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample",
            "cs_svf_global_unbalanced")
SHAPLEY = {"shap_topk", "rus_shap_topk", "perclass_shap_topk", "powershap", "shap_select", "shap_select_val50"}
NON_SHAPLEY = {"random", "anova", "mi", "mrmr", "relieff", "l1_lr", "gain", "perm", "boruta", "rfecv", "pineda_mi"}
TIE = 0.005
FOLDS = [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)]
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)

# ------------------------------------------------------------------ load
frames = []
for d in sorted(int(p.name) for p in (root / "results_full").iterdir() if p.is_dir() and p.name.isdigit()):
    for f in (root / "results_full" / str(d)).glob("*__*.csv"):
        lab = f.name.rsplit("__", 1)[0]
        if lab in ABLATION:
            continue
        frames.append(pd.read_csv(f, usecols=["dataset_id", "repeat", "fold", "selector", "classifier", "mode",
                                              "n_selected_union", "p", "macro_f1", "balanced_acc",
                                              "minority_recall", "status", "selection_time_s"]))
D = pd.concat(frames, ignore_index=True)
D["sel"] = D.selector.where(D["mode"] == "global", D.selector + " " + D["mode"])
D["ds"] = D.dataset_id.map(names)
ok = D[D.status == "ok"]
status_tab = D[D.classifier == "xgb"].groupby(["sel", "ds"]).status.agg(lambda s: s.value_counts().to_dict())
G = ok.groupby(["sel", "ds", "dataset_id", "classifier"]).agg(
    folds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), balanced_acc=("balanced_acc", "mean"),
    minority_recall=("minority_recall", "mean"), k=("n_selected_union", "median"), p=("p", "median")).reset_index()
complete = G[G.folds == 10]          # a dataset counts for a method only with all 10 folds ok
sels = sorted(complete.sel.unique())
EQ = [s for s in sels if "@eq" in s and not s.startswith("cs_svf_rank@eq")]   # cs_svf_rank@eq == primary by construction
OWN = [s for s in sels if "@eq" not in s and s not in (PRIMARY, "shap_select_val50")]
L = ["# analysis_final_v2: 22-dataset benchmark, redone to protocol", "",
     "*RETROSPECTIVE analysis, Oct 28, 2026. The plan was fixed after interim results had been seen (see "
     "analysis_plan.md, v2_plan_additions.md and D-013a), so nothing here is confirmatory. Primary method "
     "cs_svf_global. Co-primary endpoints: macro-F1 and balanced accuracy, per classifier. Unit: dataset, "
     "mean over 10 outer folds; a dataset counts for a method only if all 10 folds are status ok.*", "",
     f"- Matched-size family ({len(EQ)}): " + ", ".join(EQ) + ". cs_svf_rank@eq is left out because it is "
     "identical to cs_svf_global by construction.",
     f"- Own-size family ({len(OWN)}): " + ", ".join(OWN) + ".",
     "- Sensitivity arm, outside the families: shap_select_val50.", ""]


def wide(metric, c, cols):
    return complete[(complete.classifier == c) & complete.sel.isin(cols)].pivot_table(index="ds", columns="sel", values=metric)


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


# ------------------------------------------------------------------ 1 Holm-corrected Wilcoxon
rows = []
for fam, members in (("matched size", EQ), ("own size", OWN)):
    for metric in MET:
        for c in CL:
            res = []
            for s in members:
                w = wide(metric, c, [PRIMARY, s]).dropna()
                x = (w[PRIMARY] - w[s]).to_numpy()
                nz = x[np.abs(x) > 1e-12]
                p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
                res.append(dict(family=fam, metric=metric, classifier=c, vs=s, n=len(x), median_diff=np.median(x),
                                mean_diff=x.mean(), wins=int((x > 1e-12).sum()), losses=int((x < -1e-12).sum()),
                                ties=int((np.abs(x) <= 1e-12).sum()), worst=x.min(), p=p))
            for r_, a in zip(res, holm([r_["p"] for r_ in res])):
                r_["p_holm"] = a
            rows += res
W = pd.DataFrame(rows)
W.to_csv(out / "wilcoxon_holm_full_family.csv", index=False)
L += ["## 1. Holm-corrected Wilcoxon: cs_svf_global minus each method", "",
      "These are two-sided tests on dataset means, Holm-corrected within each family, classifier and metric. "
      "Significant comparisons are listed with Holm p < .05.", ""]
for fam in ("matched size", "own size"):
    for metric, mlab in MET.items():
        for c in CL:
            s = W[(W.family == fam) & (W.metric == metric) & (W.classifier == c) & (W.p_holm < .05)]
            better = ", ".join(f"{r.vs} ({r.p_holm:.3f})" for r in s[s.mean_diff > 0].itertuples()) or "none"
            worse = ", ".join(f"{r.vs} ({r.p_holm:.3f})" for r in s[s.mean_diff < 0].itertuples()) or "none"
            L.append(f"- **{fam}, {mlab}, {c}:** better than {better}; worse than {worse}")
    L.append("")

# ------------------------------------------------------------------ 1b Friedman omnibus (Section 5 v0.1, added Oct 30)
fr = []
for fam, members, drop in (("matched size", EQ, None), ("own size", OWN, None), ("own size", OWN, "shap_select")):
    cols = [PRIMARY] + [s for s in members if s != drop]
    for metric in MET:
        for c in CL:
            w = wide(metric, c, cols).dropna()   # complete cases: datasets every method in the set finished
            st, p = stats.friedmanchisquare(*[w[s].to_numpy() for s in cols])
            rk = w[cols].rank(axis=1, ascending=False).mean()
            fr.append(dict(family=fam + (f" without {drop}" if drop else ""), metric=metric, classifier=c,
                           methods=len(cols), n=len(w), chi2=st, p=p, primary_mean_rank=rk[PRIMARY],
                           primary_rank_position=int((rk < rk[PRIMARY]).sum()) + 1))
F = pd.DataFrame(fr)
F.to_csv(out / "friedman.csv", index=False)
L += ["### 1b. Friedman omnibus test (pre-specified in Section 5 v0.1; added Oct 30, D-022)", "",
      "Friedman test across methods on dataset means, complete cases only (datasets on which every method in "
      "the set completed all 10 folds), per family, classifier and metric. The own-size family is also shown "
      "without shap_select, which completed only 13 datasets. Mean rank: 1 is best. Mean ranks are descriptive; "
      "no post-hoc rank test is used.", "",
      "| Family | Metric | Classifier | Methods | Datasets | χ² | p | cs_svf_global mean rank (position) |",
      "|---|---|---|---|---|---|---|---|"]
for r in F.itertuples():
    L.append(f"| {r.family} | {MET[r.metric]} | {r.classifier} | {r.methods} | {r.n} | {r.chi2:.1f} | {r.p:.2g} | "
             f"{r.primary_mean_rank:.1f} ({r.primary_rank_position}) |")
L.append("")

# ------------------------------------------------------------------ 2 Bayesian signed-rank
def bsr(x, rope, s=0.5, n=50000, seed=0):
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


BV = ["all", "shap_topk", "shap_topk@eq", "powershap"]
brows = []
for metric in MET:
    for other in BV:
        for c in CL:
            w = wide(metric, c, [PRIMARY, other]).dropna()
            x = (w[PRIMARY] - w[other]).to_numpy()
            for rope in (0.01, 0.005, 0.02):
                pl, pr_, prt = bsr(x, rope)
                brows.append(dict(metric=metric, vs=other, classifier=c, n=len(x), rope=rope,
                                  role="primary" if rope == 0.01 else "sensitivity", P_other_better=pl,
                                  P_rope=pr_, P_cs_svf_better=prt))
BS = pd.DataFrame(brows)
BS.to_csv(out / "bayes_signed_rank.csv", index=False)
L += ["## 2. Bayesian signed-rank test (Benavoli et al.; s = 0.5, 50,000 draws)", "",
      "ROPE .01 is primary; .005 and .02 are sensitivity analyses. Each cell gives P(other better) / P(rope) / "
      "P(cs_svf_global better).", "",
      "| Metric | vs | ROPE | xgb | rf | lr |", "|---|---|---|---|---|---|"]
for metric, mlab in MET.items():
    for other in BV:
        for rope in (0.01, 0.005, 0.02):
            cells = []
            for c in CL:
                r = BS[(BS.metric == metric) & (BS.vs == other) & (BS.classifier == c) & (BS.rope == rope)].iloc[0]
                cells.append(f"{r.P_other_better:.3f} / {r.P_rope:.3f} / {r.P_cs_svf_better:.3f}")
            L.append(f"| {mlab} | {other} | {rope}{' (primary)' if rope == 0.01 else ''} | " + " | ".join(cells) + " |")
L.append("")

# ------------------------------------------------------------------ 3 wins / ties / losses
L += ["## 3. Wins / ties / losses for cs_svf_global (datasets; a tie is |difference| <= 0.005)", ""]
strongest = {}
for c in CL:
    cand = [s for s in sels if s.split("@")[0].split(" ")[0] in NON_SHAPLEY - {"random"}]   # random is a control
    mean = complete[(complete.classifier == c) & complete.sel.isin(cand)].groupby("sel").macro_f1.mean()
    strongest[c] = mean.idxmax()
L.append("The strongest non-Shapley baseline is the non-Shapley method (own size or @eq; the random control "
         "is excluded) with the highest mean macro-F1 for that classifier: " + ", ".join(f"{c} {strongest[c]}" for c in CL) + ".")
L += ["", "| Metric | Classifier | vs shap_topk (own) | vs shap_topk@eq | vs powershap | vs strongest non-Shapley |",
      "|---|---|---|---|---|---|"]
wtl, loss_lines = [], []
for metric, mlab in MET.items():
    for c in CL:
        cells = []
        for other in ("shap_topk", "shap_topk@eq", "powershap", strongest[c]):
            w = wide(metric, c, [PRIMARY, other]).dropna()
            x = (w[PRIMARY] - w[other]).to_numpy()
            wn, ti, lo = int((x > TIE).sum()), int((np.abs(x) <= TIE).sum()), int((x < -TIE).sum())
            cells.append(f"{wn}/{ti}/{lo}")
            wtl.append(dict(metric=metric, classifier=c, vs=other, wins=wn, ties=ti, losses=lo))
            lost = (w[PRIMARY] - w[other]).sort_values()
            lost = lost[lost < -TIE]
            loss_lines.append(f"- {mlab}, {c}, vs {other}: " + (", ".join(f"{k_} {v_:+.3f}" for k_, v_ in lost.items()) or "none"))
        L.append(f"| {mlab} | {c} | " + " | ".join(cells) + " |")
pd.DataFrame(wtl).to_csv(out / "wins_ties_losses.csv", index=False)
L += ["", "Datasets where cs_svf_global loses (difference < -0.005):", ""] + loss_lines
L.append("")

# ------------------------------------------------------------------ 4 loss vs all, retained fraction
loss = pd.DataFrame({c: wide("macro_f1", c, [PRIMARY, "all"]).pipe(lambda w: w[PRIMARY] - w["all"]) for c in CL})
loss.round(4).to_csv(out / "loss_vs_all.csv")
fr = (ok[(ok.sel == PRIMARY) & (ok.classifier == "xgb")].assign(frac=lambda x: x.n_selected_union / x.p)
      .groupby("ds").agg(frac=("frac", "median"), k=("n_selected_union", "median"), p=("p", "median")))
fr["all_kept_median_fold"] = fr.frac >= 1
fr.round(4).to_csv(out / "retained_fraction.csv")
wd = fr[fr.p >= 300]
L += ["## 4. Accuracy loss against all features, and retained fraction", "",
      "| Classifier | Median | Datasets losing more than .01 | ...more than .02 | ...more than .05 | Worst |",
      "|---|---|---|---|---|---|"]
for c in CL:
    x = loss[c]
    L.append(f"| {c} | {x.median():+.4f} | {(x < -.01).sum()} | {(x < -.02).sum()} | {(x < -.05).sum()} | "
             f"{x.idxmin()} {x.min():+.4f} |")
fr_old = pd.read_csv(root / "analysis/outputs/final_2026-10-24/retained_fraction.csv").set_index("ds")   # 3-decimal fractions
fr_cmp = fr_old.rename(columns={"p": "p_old"}).join(fr, how="inner")
moved = fr_cmp[((fr_cmp.median_frac - fr_cmp.frac).abs() > .001) | (fr_cmp.median_k != fr_cmp.k)]
assert len(moved) == 1 and moved.index[0] == "cardiotocography", f"retained-fraction note no longer holds: {list(moved.index)}"
ctg = moved.iloc[0]
L += ["", f"- **Retained fraction (k/p), median over folds:** median {fr.frac.median():.3f}, IQR {fr.frac.quantile(.25):.3f}–{fr.frac.quantile(.75):.3f}.",
      f"  The Oct 24 analysis reported median {fr_old.median_frac.median():.3f}; the change to {fr.frac.median():.3f} comes entirely from the "
      f"cardiotocography D-014 rerun ({ctg.median_frac:.3f}, k {ctg.median_k:g} of {ctg.p_old:g} -> {ctg.frac:.2f}, k {ctg.k:g} of {ctg.p:g}). "
      f"The other {len(fr_cmp) - 1} datasets are unchanged.",
      f"- **Canonical 'all features kept' count (median fold):** {int(fr.all_kept_median_fold.sum())} datasets "
      f"({', '.join(fr.index[fr.all_kept_median_fold])}).",
      f"- **Wide datasets (p ≥ 300, {len(wd)}):** median {wd.frac.median():.3f}, IQR {wd.frac.quantile(.25):.3f}–{wd.frac.quantile(.75):.3f}. "
      f"**Other datasets ({len(fr) - len(wd)}):** median {fr[fr.p < 300].frac.median():.3f}.", ""]

# ------------------------------------------------------------------ 5 pilot vs non-pilot
L += ["## 5. Pilot (5) vs non-pilot (17): mean macro-F1 difference, cs_svf_global minus other", "",
      "| vs | Classifier | Pilot | Non-pilot |", "|---|---|---|---|"]
for other in ("all", "shap_topk", "shap_topk@eq", "powershap"):
    for c in CL:
        w = complete[(complete.classifier == c) & complete.sel.isin([PRIMARY, other])].pivot_table(
            index=["dataset_id"], columns="sel", values="macro_f1").dropna()
        dlt = w[PRIMARY] - w[other]
        L.append(f"| {other} | {c} | {dlt[dlt.index.isin(PILOT)].mean():+.4f} | {dlt[~dlt.index.isin(PILOT)].mean():+.4f} |")
L.append("")

# ------------------------------------------------------------------ 6 minority recall
L += ["## 6. Minority-class recall: cs_svf_global vs all features", "",
      "run.py records minority recall only for imbalanced datasets; the 5 with IR ≤ 3 have none.", ""]
for c in CL:
    w = wide("minority_recall", c, [PRIMARY, "all"]).dropna()
    x = (w[PRIMARY] - w["all"]).to_numpy(); nz = x[np.abs(x) > 1e-12]
    L.append(f"- {c}: {w[PRIMARY].mean():.4f} vs {w['all'].mean():.4f} (n = {len(w)}); median difference {np.median(x):+.4f}; "
             f"raw Wilcoxon p {stats.wilcoxon(nz).pvalue if len(nz) else 1:.3f}")
L.append("")


# ------------------------------------------------------------------ 7 stability
def nogueira(Z):
    M, dd = Z.shape; kbar = Z.sum(1).mean()
    if kbar <= 0 or kbar >= dd:
        return np.nan
    ph = Z.mean(0)
    return 1 - (M / (M - 1) * ph * (1 - ph)).mean() / ((kbar / dd) * (1 - kbar / dd))


def jacc(sets):
    v = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if (a | b)]
    return float(np.mean(v)) if v else np.nan


def fold_names(d, fold, X_df, y):   # same cap and fit as run.py (C-040)
    split = load_split(int(d), *fold, str(root / "splits"))
    tr = np.asarray(split["train"])
    if BY_ID[int(d)].capped:
        tr = cap_training_rows(tr, y, split["seed"])
    return list(make_preprocessor(X_df).fit(X_df.iloc[tr]).get_feature_names_out())


STAB = [PRIMARY, "shap_topk", "shap_topk@eq", "powershap", "boruta", "mrmr@eq", "anova@eq", "cs_svf"]
st, pcs = [], []
for d in sorted(G.dataset_id.unique()):
    X_raw, y_raw, _ = load_raw(int(d), str(root / "openml_cache"))
    X_df, y, rep = clean(X_raw, y_raw, BY_ID[int(d)])
    nm = {f: fold_names(d, f, X_df, y) for f in FOLDS}
    uni = sorted(set().union(*nm.values())); pos = {n: i for i, n in enumerate(uni)}
    for lab in STAB:
        fs = [root / "results_full" / str(d) / "subsets" / f"{lab}_r{r}_f{f}.json" for r, f in FOLDS]
        if not all(f.exists() for f in fs):
            continue
        Z = np.zeros((len(FOLDS), len(uni)), int); sets = []; pcl = {}
        for i, (f, fold) in enumerate(zip(fs, FOLDS)):
            s = json.loads(f.read_text())
            S = {nm[fold][j] for j in s["union"]}; sets.append(S); Z[i, [pos[n] for n in S]] = 1
            if lab == "cs_svf" and s.get("per_class"):
                for k, idx in s["per_class"].items():
                    pcl.setdefault(int(k), []).append({nm[fold][j] for j in idx})
        st.append(dict(ds=names[int(d)], sel=lab if lab != "cs_svf" else "cs_svf U", nogueira=nogueira(Z), jaccard=jacc(sets)))
        counts = np.bincount(y, minlength=rep["K"])
        for k, ss in pcl.items():
            Zk = np.zeros((len(ss), len(uni)), int)
            for i, S in enumerate(ss):
                Zk[i, [pos[n] for n in S]] = 1
            pcs.append(dict(ds=names[int(d)], cls=k, n_class=int(counts[k]), nogueira=nogueira(Zk)))
ST = pd.DataFrame(st); ST.to_csv(out / "stability_per_dataset.csv", index=False)
PC = pd.DataFrame(pcs); PC.to_csv(out / "stability_per_class_cs_svf.csv", index=False)
L += ["## 7. Stability across the 10 outer folds (feature indices mapped to names per fold)", "",
      "| Selector | Nogueira median | Jaccard median | Datasets defined |", "|---|---|---|---|"]
for lab in [PRIMARY, "shap_topk", "shap_topk@eq", "powershap", "boruta", "mrmr@eq", "anova@eq", "cs_svf U"]:
    x = ST[ST.sel == lab]
    L.append(f"| {lab} | {x.nogueira.median():.3f} | {x.jaccard.median():.3f} | {x.nogueira.notna().sum()} |")
L += ["", "Paired differences, cs_svf_global minus other, on the datasets where both are defined:", ""]
for other in ("shap_topk@eq", "shap_topk", "powershap", "boruta"):
    for m in ("nogueira", "jaccard"):
        w = ST.pivot_table(index="ds", columns="sel", values=m)[[PRIMARY, other]].dropna()
        x = (w[PRIMARY] - w[other]).to_numpy(); nz = x[np.abs(x) > 1e-12]
        L.append(f"- vs {other}, {m}: n {len(x)}; difference of medians {w[PRIMARY].median() - w[other].median():+.3f}; "
                 f"paired median {np.median(x):+.3f}, mean {x.mean():+.3f}, IQR {np.quantile(x, .25):+.3f} to {np.quantile(x, .75):+.3f}; "
                 f"better/worse {int((x > 1e-12).sum())}/{int((x < -1e-12).sum())}; raw Wilcoxon p {stats.wilcoxon(nz).pvalue if len(nz) else 1:.3f}")
sm = PC.loc[PC.groupby("ds").n_class.idxmin()]
L += ["", f"- **Per-class stability (CS-SVF Mode U subsets):** median over datasets of the per-class median "
      f"{PC.groupby('ds').nogueira.median().median():.3f}; smallest class {sm.nogueira.median():.3f}; "
      f"GCM per-class median {PC[PC.ds == 'GCM'].nogueira.median():.3f}.", ""]
own_k = ok[(ok.classifier == "xgb") & ok.sel.isin(["shap_topk", PRIMARY])].assign(frac=lambda x: x.n_selected_union / x.p)
own_k = own_k.groupby(["sel", "ds"]).agg(k=("n_selected_union", "median"), frac=("frac", "median"), p=("p", "median")).reset_index()
L += ["Own-size subset size (xgb rows, status ok): median over datasets of the per-dataset median over folds. Wide means p >= 300.", "",
      "| Group | Datasets | k shap_topk | k cs_svf_global | Retained fraction shap_topk | Retained fraction cs_svf_global |", "|---|---|---|---|---|---|"]
for grp, keep in (("All", own_k.p > 0), ("Wide", own_k.p >= 300), ("Other", own_k.p < 300)):
    a_, b_ = own_k[keep & (own_k.sel == "shap_topk")], own_k[keep & (own_k.sel == PRIMARY)]
    L.append(f"| {grp} | {len(a_)} | {a_.k.median():g} | {b_.k.median():g} | {a_.frac.median():.3f} | {b_.frac.median():.3f} |")
L.append("")

# ------------------------------------------------------------------ 8 fallback, shap-select completion
def flags(lab):
    n_ = f_ = 0; d_ = set()
    for f in (root / "results_full").glob(f"[0-9]*/subsets/{lab}_r[0-9]_f[0-9].json"):
        v = json.loads(f.read_text()).get("fallback") or []
        n_ += len(v); f_ += int(sum(bool(t) for t in v)); d_.add(f.parts[-3])
    return f_, n_, len(d_)


gf = list((root / "results_full").glob("[0-9]*/subsets/cs_svf_global_r[0-9]_f[0-9].json"))
g1 = sum(1 for f in gf if len(json.loads(f.read_text())["union"]) == 1)
fb, fb_total, fb_d = flags("cs_svf")
rf_, rn_, rd_ = flags("cs_svf_global_raw")
L += ["## 8. Fallback frequency", "",
      f"- **Canonical count. CS-SVF per-class fallback (cs_svf, one flag per class per fold): {fb} of {fb_total} "
      f"class-folds** over {fb_d} datasets. The denominator is 10 folds × the sum of K over the 22 datasets "
      f"(184 classes); cardiotocography has K = 10 before and after the D-014 rerun, so the rerun does not change it.",
      f"- cs_svf_global folds with a single feature (the only case where its fallback could apply): {g1} of {len(gf)}.",
      "- The no-fallback sensitivity analysis is therefore identical to the reported results.",
      "- **Reconciliation with the interim count (Oct 25: 0 of 2,280 class-folds; 0 of 390 global folds).** "
      "The interim 390 equals 22 cs_svf_global datasets plus 17 cs_svf_global_raw datasets, × 10 folds. So "
      "that count pooled the raw-attribution ablation label (D-011) with the primary label. The interim "
      "class-fold total cannot be reproduced exactly from the current files and is superseded by the "
      "canonical count above. The pooling matters: cs_svf_global_raw (ablation only, outside every family) "
      f"falls back in {rf_} of {rn_} class-folds over {rd_} datasets, against 0 for the contrast method.", ""]
ss = status_tab.loc["shap_select"] if "shap_select" in status_tab.index.get_level_values(0) else pd.Series(dtype=object)
L += ["## 9. shap-select completion (package defaults, 1 h per-fold budget, D-016)", "",
      "| Dataset | Status counts (10 folds) |", "|---|---|"]
for ds_, v in ss.items():
    L.append(f"| {ds_} | {v} |")
usable = sorted(complete[(complete.sel == "shap_select") & (complete.classifier == "xgb")].ds)
L += ["", f"- **Rule: a dataset is usable only if all 10 outer folds are status ok** (the same rule as for every method). "
      f"Under it, shap-select is usable on {len(usable)} datasets: {', '.join(usable)}. Its tests use those datasets only.",
      "- **Shuttle** has 9 ok folds and 1 error: repeat 0, fold 3 failed at the selection step for all three "
      "classifiers, and no subset was written. The cause is not recorded in the result row. "
      "The all-folds rule excludes it. The earlier count of 14 counted any dataset with at least one ok fold, "
      "which included shuttle.", ""]
v50 = []
for c in CL:
    w = wide("macro_f1", c, ["shap_select", "shap_select_val50", PRIMARY]).dropna()
    v50.append(f"{c}: val50 minus default {np.median(w['shap_select_val50'] - w['shap_select']):+.4f}, "
               f"cs_svf_global minus val50 {np.median(w[PRIMARY] - w['shap_select_val50']):+.4f} (n {len(w)})")
L += ["- **Sensitivity, shap_select_val50 (50% validation share), median macro-F1 differences:** " + "; ".join(v50), ""]

# ------------------------------------------------------------------ 10 C-029 non-linear design
N = pd.read_csv(root / "results/synthetic/nonlinear_main.csv")
CK = ["delta", "K", "ir", "n_noise", "rep"]
L += ["## 10. C-029 non-linear synthetic design (240 cells; pre-registered decision rule)", "",
      "The rule: claim an advantage over univariate filters only if cs_svf_global's smallest-class recall "
      "on I and on V exceeds ANOVA's at matched size by at least 0.05 in at least 2 of 3 q values, with a "
      "paired Wilcoxon over cells at p < .05. Below, Δ is the mean over cells of cs_svf_global minus "
      "anova@global.", "",
      "| Block | q | cs_svf_global | anova@global | Δ | Wilcoxon p | Meets |", "|---|---|---|---|---|---|---|"]
dec, crow = {}, []
for blk in ("min_I", "min_V", "min_L"):
    hits = 0
    for q in (0.01, 0.05, 0.2):
        a = N[(N.method == "cs_svf_global") & (N.q == q)].set_index(CK)[blk]
        b = N[(N.method == "anova") & (N.size_rule == "@global") & (N.q == q)].set_index(CK)[blk]
        j = pd.concat([a, b], axis=1, keys=["c", "a"]).dropna()
        x = (j.c - j.a).to_numpy(); nz = x[np.abs(x) > 1e-12]
        p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
        meets = bool(x.mean() >= 0.05 and p < 0.05); hits += meets
        crow.append(dict(block=blk, q=q, n=len(x), cs_svf=j.c.mean(), anova=j.a.mean(), delta=x.mean(), p=p, meets=meets))
        L.append(f"| {blk[4:]} | {q} | {j.c.mean():.3f} | {j.a.mean():.3f} | {x.mean():+.3f} | {p:.2g} | {'yes' if meets else 'no'} |")
    dec[blk] = hits
pd.DataFrame(crow).to_csv(out / "c029_decision_rule.csv", index=False)
passed = dec["min_I"] >= 2 and dec["min_V"] >= 2
L += ["", f"- **Decision rule: {'MET' if passed else 'NOT MET'}.** The q values meeting it are I {dec['min_I']}/3 and "
      f"V {dec['min_V']}/3 (L {dec['min_L']}/3, which the rule doesn't require).", "",
      "Mean smallest-class recall by block at q = .05 (matched methods at |cs_svf_global|; own-size rows have no q):", "",
      "| Method | Size | L | I | V | Shared | Noise selected | n cells ok |", "|---|---|---|---|---|---|---|---|"]
sub = N[(N.status == "ok") & ((N.q == 0.05) | N.q.isna())]
for (m, sr), g in sub.groupby(["method", "size_rule"]):
    L.append(f"| {m} | {sr} | {g.min_L.mean():.3f} | {g.min_I.mean():.3f} | {g.min_V.mean():.3f} | "
             f"{g.shared_recall.mean():.3f} | {g.n_noise_selected.mean():.1f} | {len(g)} |")
dnf = N[N.status != "ok"].groupby(["method", "size_rule", "n_noise"]).size()
L += ["", "- **Not finished (D-016 budget):** " + ("; ".join(f"{m} {s} noise {nn}: {v} rows" for (m, s, nn), v in dnf.items()) or "none") + ".", ""]

# ------------------------------------------------------------------ 11 D-013 ablations
L += ["## 11. Ablations (D-013)", "",
      "### 11a. Synthetic main design (noise 20 and 200; 5 replicates)", "",
      "Each row is the variant's global subset at q = .05 (A3 has no q), compared cell by cell with its reference arm on the "
      "same cells: default_cpu for A3/A4/A5 and reference_gpu for A7/A8. Δ is the mean over cells of variant minus "
      "reference; p is a raw paired Wilcoxon over cells (uncorrected, descriptive).", "",
      "| Variant | Reference | Cells | Min-class own recall | Δ | p | Signal recall | Δ | Noise selected | Δ | Size |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
abl = []
for part, ref in (("cpu", "default_cpu"), ("gpu", "reference_gpu")):
    f = root / f"results/synthetic/d013_ablations_synthetic_{part}.csv"
    if not f.exists():
        continue
    A = pd.read_csv(f)
    A = A[(A.method == "global") & ((A.q == 0.05) | A.q.isna())]
    cells_done = A[CK].drop_duplicates().shape[0]
    R = A[A.variant == ref].set_index(CK)
    for v in [x for x in A.variant.unique() if x != ref]:
        V = A[A.variant == v].set_index(CK)
        j = V.join(R, rsuffix="_ref", how="inner")
        row = dict(part=part, variant=v, reference=ref, cells=len(j))
        cells = [v, ref, str(len(j))]
        for m in ("min_class_own_recall", "signal_recall", "n_noise_selected"):
            x = (j[m] - j[m + "_ref"]).to_numpy(); nz = x[np.abs(x) > 1e-12]
            p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
            row.update({m: j[m].mean(), m + "_delta": x.mean(), m + "_p": p})
            cells += [f"{j[m].mean():.3f}", f"{x.mean():+.3f}"] + ([f"{p:.2g}"] if m == "min_class_own_recall" else [])
        row["n_selected"] = j.n_selected.mean(); cells.append(f"{j.n_selected.mean():.1f}")
        abl.append(row); L.append("| " + " | ".join(cells) + " |")
    if part == "gpu" and cells_done < 360:
        L.append(f"| *synthetic-gpu in progress: {cells_done} of 360 cells* | | | | | | | | | | |")
pd.DataFrame(abl).to_csv(out / "ablations_synthetic.csv", index=False)
L += ["", "A8 (RF surrogate) covers only the 115 δ .5 cells finished before D-017 (the 5 missing δ .5 cells are the replicates of K = 10, IR = 200, noise = 200).", "",
      "### 11b. Pilot datasets (5; 10 outer folds; run.py fold loop)", "",
      "Mean over the 5 pilot datasets of the variant minus cs_svf_global; k is the median fold size, averaged over datasets.", "",
      "| Variant | Classifier | Macro-F1 Δ | Balanced accuracy Δ | k variant | k cs_svf_global |", "|---|---|---|---|---|---|"]
pil = []
for d in sorted(PILOT):
    for f in (root / "results_full" / str(d)).glob("cs_svf_global*__*.csv"):
        lab = f.name.rsplit("__", 1)[0]
        if lab in ("cs_svf_global", "cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample", "cs_svf_global_unbalanced"):
            r = pd.read_csv(f); r = r[r.status == "ok"]
            pil.append(dict(ds=d, lab=lab, c=r.classifier.iloc[0], folds=len(r), f1=r.macro_f1.mean(),
                            bal=r.balanced_acc.mean(), k=r.n_selected_union.median()))
P = pd.DataFrame(pil); P.to_csv(out / "ablations_pilot.csv", index=False)
for lab in ("cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample", "cs_svf_global_unbalanced"):
    for c in CL:
        w = P[P.c == c].pivot_table(index="ds", columns="lab", values=["f1", "bal", "k"])
        L.append(f"| {lab.replace('cs_svf_global_', '')} | {c} | {(w['f1'][lab] - w['f1'][PRIMARY]).mean():+.4f} | "
                 f"{(w['bal'][lab] - w['bal'][PRIMARY]).mean():+.4f} | {w['k'][lab].mean():.1f} | {w['k'][PRIMARY].mean():.1f} |")
kk = P[P.c == "xgb"].pivot_table(index="ds", columns="lab", values="k")
L += ["", f"- Folds: every pilot ablation row is status ok in {int((P.folds == 10).sum())} of {len(P)} dataset × label × classifier files.",
      "- Median fold size per dataset (cs_svf_global / pct75 / pct90 / insample / unbalanced): " + "; ".join(
          f"{names[d]} {kk.loc[d, PRIMARY]:.0f} / {kk.loc[d, 'cs_svf_global_pct75']:.0f} / {kk.loc[d, 'cs_svf_global_pct90']:.0f} / "
          f"{kk.loc[d, 'cs_svf_global_insample']:.0f} / {kk.loc[d, 'cs_svf_global_unbalanced']:.0f}" for d in kk.index) + ".",
      "- On GCM, pct75 and pct90 coincide: more than 90% of its features have relevance exactly 0 (never used by a "
      "surrogate tree), so both percentiles are 0 and the cutoff keeps every nonzero feature. On the small "
      "datasets the percentile cutoffs keep 1–3 features. A fixed percentile therefore ties the subset size to p "
      "and to the zero mass, not to the evidence, which is what the shadow test replaces.", ""]

L += ["## 12. Still to add (placeholders)", "",
      "- Isolated re-timing, with selection and training time separated.", ""]
(out / "results_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
