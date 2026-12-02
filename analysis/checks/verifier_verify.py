import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
# repo root: first argument, or derived from this file's location (analysis/checks/);
# the analysis tables are read from the copies under analysis/outputs/
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
FA = R / "analysis/outputs/final_2026-10-24"
ST = R / "analysis/outputs/interim_2026-10-24/stability"
meta = pd.read_csv(R / "data_meta/dataset_table.csv")
names = dict(meta[["openml_id", "name"]].values)

cols = ["dataset_id", "repeat", "fold", "selector", "classifier", "mode", "n_selected_union", "p", "macro_f1", "minority_recall", "status", "selected_per_class_json"]
files = [f for f in glob.glob(str(R / "results_full/*/*.csv"))]
raw_files = [f for f in files if "cs_svf_global_raw" in f]
files = [f for f in files if "cs_svf_global_raw" not in f]
d = pd.concat([pd.read_csv(f, usecols=cols) for f in files])
print("rows", len(d), "status counts", d.status.value_counts().to_dict())
d = d[d.status == "ok"].copy()
d["lab"] = np.where(d["mode"] == "global", d.selector, d.selector + " " + d["mode"].astype(str))
d["ds"] = d.dataset_id.map(names)
labs = sorted(d.lab.unique()); runlabs = sorted(d.selector.unique())
print("run labels", len(runlabs), "variants", len(labs)); print(labs)
SET = ["all", "cs_svf U", "shap_topk@eq", "perclass_shap_topk@eq U", "gain@eq", "mrmr@eq", "anova@eq",
       "relieff@eq", "l1_lr@eq", "boruta", "rfecv", "random@eq"]
print("absent from 12-set (excl primary):", [l for l in labs if l not in SET and l != "cs_svf_global"])
cnt = d.groupby(["lab", "dataset_id", "classifier"]).size()
print("fold count distribution", cnt.value_counts().to_dict())
print("cells with <10 folds:", cnt[cnt < 10].to_dict())

g = d.groupby(["lab", "ds", "classifier"]).agg(f1=("macro_f1", "mean"), mr=("minority_recall", "mean")).reset_index()

def holm_adj(p):
    p = np.asarray(p, float); m = len(p); idx = np.argsort(p)
    adj = np.minimum(1, (m - np.arange(m)) * p[idx]); adj = np.maximum.accumulate(adj)
    out = np.empty(m); out[idx] = adj; return out

print("\n=== Task 2: independent Wilcoxon + Holm")
ref = pd.read_csv(FA / "wilcoxon_holm.csv")
rows = []
for c in ["xgb", "rf", "lr"]:
    piv = g[g.classifier == c].pivot(index="ds", columns="lab", values="f1")
    res = []
    for s in SET:
        x = (piv["cs_svf_global"] - piv[s]).dropna()
        x = x.round(12)
        p = stats.wilcoxon(x, zero_method="wilcox").pvalue
        pp = stats.wilcoxon(x, zero_method="pratt").pvalue
        res.append(dict(classifier=c, vs=s, n=len(x), med=x.median(), mean=x.mean(), wins=(x > 0).sum(), losses=(x < 0).sum(), p=p, p_pratt=pp))
    ph = holm_adj([r["p"] for r in res]); php = holm_adj([r["p_pratt"] for r in res])
    for r, a, b in zip(res, ph, php): r["p_holm"] = a; r["p_holm_pratt"] = b
    rows += res
W = pd.DataFrame(rows).merge(ref[["classifier", "vs", "p", "p_holm", "mean_diff", "wins", "losses"]], on=["classifier", "vs"], suffixes=("", "_ref"))
W["max_abs_p_diff"] = (W.p - W.p_ref).abs()
print(W.round(4).to_string(index=False))
print("max |p - p_ref|", W.max_abs_p_diff.max(), " max |p_holm-ref|", (W.p_holm - W.p_holm_ref).abs().max())
print("significant (Holm<.05):"); print(W[W.p_holm < .05][["classifier", "vs", "mean", "p_holm", "p_holm_pratt"]].round(4).to_string(index=False))

print("\n=== Extra: cs_svf_global vs EVERY variant (unadjusted and Holm over all 35), per classifier")
for c in ["xgb", "rf", "lr"]:
    piv = g[g.classifier == c].pivot(index="ds", columns="lab", values="f1")
    others = [l for l in labs if l != "cs_svf_global"]
    res = []
    for s in others:
        x = (piv["cs_svf_global"] - piv[s]).dropna().round(12)
        p = stats.wilcoxon(x).pvalue if (x != 0).any() else 1.0
        res.append((s, len(x), x.mean(), (x > 0).sum(), (x < 0).sum(), p))
    E = pd.DataFrame(res, columns=["vs", "n", "mean", "w", "l", "p"]); E["p_holm35"] = holm_adj(E.p)
    print(c, "global worse (mean<0, p<.05 unadj):", E[(E["mean"] < 0) & (E.p < .05)].round(4).to_dict("records"))
    print(c, "rows for excluded variants:"); print(E[~E.vs.isin(SET)].round(4).to_string(index=False))

print("\n=== Task 2b: Bayesian signed rank reimplementation")
def bsr(x, rope, s=0.5, S=50000, seed=12345):
    rng = np.random.default_rng(seed)
    z = np.r_[0.0, x]; a = np.r_[s, np.ones(len(x))]
    Z = z[:, None] + z[None, :]
    ML = (Z < -2 * rope).astype(float); MR = (Z > 2 * rope).astype(float); MO = 1 - ML - MR
    w = rng.dirichlet(a, S)
    tl = np.einsum("si,ij,sj->s", w, ML, w); tr = np.einsum("si,ij,sj->s", w, MR, w); to = np.einsum("si,ij,sj->s", w, MO, w)
    k = np.argmax(np.c_[tl, to, tr], axis=1)
    return np.bincount(k, minlength=3) / S
bref = pd.read_csv(FA / "bayes_signed_rank.csv")
for other in ["all", "shap_topk@eq"]:
    for c in ["xgb", "rf", "lr"]:
        piv = g[g.classifier == c].pivot(index="ds", columns="lab", values="f1")
        x = (piv["cs_svf_global"] - piv[other]).dropna().to_numpy()
        for rope in (0.005, 0.01, 0.02):
            pl, po, pr = bsr(x, rope)
            rr = bref[(bref.vs == other) & (bref.classifier == c) & (np.isclose(bref.rope, rope))].iloc[0]
            print(f"{other:13s} {c} rope {rope}: mine L {pl:.3f} R0 {po:.3f} R {pr:.3f} | file L {rr.P_left:.3f} R0 {rr.P_rope:.3f} R {rr.P_right:.3f}")

print("\n=== Stability (a), (f)")
st = pd.read_csv(ST / "stability_per_dataset.csv")
sp = st.pivot(index="dataset", columns="selector", values="nogueira")
for s in ["shap_topk@eq", "mi@eq", "l1_lr@eq", "boruta", "mrmr@eq", "anova@eq", "relieff@eq", "gain@eq", "perm@eq", "rus_shap_topk@eq", "perclass_shap_topk@eq U", "rfecv", "random@eq", "cs_svf U"]:
    x = (sp["cs_svf_global"] - sp[s]).dropna()
    q1, q3 = x.quantile([.25, .75])
    print(f"{s:24s} n {len(x)} paired mean {x.mean():+.4f} paired median {x.median():+.4f} IQR [{q1:+.4f},{q3:+.4f}] "
          f"diff of medians {sp['cs_svf_global'].median() - sp[s].median():+.4f} (on common: {sp.loc[x.index,'cs_svf_global'].median()-sp.loc[x.index,s].median():+.4f}) "
          f"W p {stats.wilcoxon(x.round(12)).pvalue:.4f}")
x = (sp["cs_svf_global"] - sp["shap_topk@eq"]).dropna().sort_values()
print("per-dataset diffs vs shap_topk@eq:"); print(x.round(3).to_string())
# Holm within full @eq family of 11 and own-size family
eqfam = ["shap_topk@eq", "gain@eq", "perclass_shap_topk@eq U", "mrmr@eq", "anova@eq", "relieff@eq", "l1_lr@eq", "mi@eq", "perm@eq", "rus_shap_topk@eq", "random@eq"]
ps = [stats.wilcoxon((sp["cs_svf_global"] - sp[s]).dropna().round(12)).pvalue for s in eqfam]
print("Holm @eq family:", dict(zip(eqfam, np.round(holm_adj(ps), 4))))
allfam = eqfam + ["cs_svf U", "boruta", "rfecv"]
ps = [stats.wilcoxon((sp["cs_svf_global"] - sp[s]).dropna().round(12)).pvalue for s in allfam]
print("Holm all 14:", dict(zip(allfam, np.round(holm_adj(ps), 4))))

print("\n=== (b) synthetic q=0.05 smallest-class own recall")
ab = pd.read_csv(R / "results/synthetic/ablation_main.csv"); cr = pd.read_csv(R / "results/synthetic/contrast_raw_main.csv"); bl = pd.read_csv(R / "results/synthetic/baselines_main.csv")
ab = ab[(ab.relevance == "signed") & (ab.design == "main")]; cr = cr[(cr.relevance == "signed") & (cr.design == "main")]
print("ablation q values", sorted(ab.q.unique()), "methods", ab.method.unique(), "n_noise", sorted(ab.n_noise.unique()), "sign_flip", ab.sign_flip.unique())
print("contrast_raw transforms", cr["transform"].unique(), "methods", cr.method.unique())
keys = ["delta", "K", "ir", "n_noise", "rep", "sign_flip"]
for q in sorted(ab.q.unique()):
    for m in ["per_class_union", "global_equal"]:
        a = ab[(ab.q == q) & (ab.method == m)]; r_ = cr[(cr.q == q) & (cr.method == m) & (cr["transform"] == "raw")]
        mm = a.merge(r_, on=keys, suffixes=("_c", "_r"))
        print(f"q {q} {m:16s} contrast(all cells) {a.min_class_own_recall.mean():.3f} noise {a.n_noise_selected.mean():.2f} k {a.n_selected.mean():.1f} | "
              f"matched cells n={len(mm)} contrast {mm.min_class_own_recall_c.mean():.3f} raw {mm.min_class_own_recall_r.mean():.3f} noise c {mm.n_noise_selected_c.mean():.2f} r {mm.n_noise_selected_r.mean():.2f} k c {mm.n_selected_c.mean():.1f} r {mm.n_selected_r.mean():.1f}")
print("contrast_raw transform x method x q means:")
print(cr.groupby(["q", "method", "transform"])[["min_class_own_recall", "n_noise_selected", "n_selected"]].mean().round(3))
print("contrast_raw cells:", cr.groupby(keys).ngroups, " ablation cells:", ab.groupby(keys).ngroups)
print("ANOVA etc. baselines:")
print(bl[bl.design == "main"].groupby(["selector", "size_rule"])[["min_class_own_recall", "n_noise_selected", "n_selected"]].mean().round(3))
# CS-SVF global at q=0.05 on the same cells as baselines
bcells = bl[bl.design == "main"][keys].drop_duplicates()
a5 = ab[(ab.q == 0.05)].merge(bcells, on=keys)
print("CS-SVF on baseline cells q=0.05:", a5.groupby("method")[["min_class_own_recall", "n_noise_selected", "n_selected"]].mean().round(3))

print("\n=== (e) case-study candidates: CS-SVF Mode U per-class subset sizes (xgb rows)")
cu = d[(d.selector == "cs_svf") & (d["mode"] == "U") & (d.classifier == "xgb")].copy()
def pcs(js):
    o = json.loads(js); return [len(v) for v in o.values()]
cu["pc"] = cu.selected_per_class_json.map(pcs)
out = []
for ds, gg in cu.groupby("ds"):
    sizes = np.array([s for l in gg.pc for s in l])
    out.append(dict(ds=ds, p=gg.p.median(), K=len(gg.pc.iloc[0]), union_med=gg.n_selected_union.median(), perclass_med=np.median(sizes), perclass_min=sizes.min(), perclass_max=sizes.max(), frac_union=gg.n_selected_union.median() / gg.p.median()))
O = pd.DataFrame(out).set_index("ds")
pcst = pd.read_csv(ST / "stability_per_class_cs_svf.csv")
print(pcst.head(3).to_string())
print(O.round(2).sort_values("frac_union").to_string())

print("\n=== Real contrast vs raw: sign check on GCM")
rr = pd.concat([pd.read_csv(f, usecols=cols) for f in raw_files]); rr = rr[rr.status == "ok"]
rr["ds"] = rr.dataset_id.map(names)
gr = rr.groupby(["ds", "classifier"]).macro_f1.mean().unstack()
gc = g[g.lab == "cs_svf_global"].pivot(index="ds", columns="classifier", values="f1")
print("cs_svf_global (contrast) minus raw:"); print((gc.loc[gr.index] - gr).round(4).to_string())
dd = (gc.loc[gr.index] - gr)
for c in ["xgb", "rf", "lr"]:
    x = dd[c].round(12); print(c, "mean", round(x.mean(), 4), "median", round(x.median(), 4), "W p", round(stats.wilcoxon(x).pvalue, 3) if (x != 0).any() else 1)
rc = pd.read_csv(R / "analysis/outputs/interim_2026-10-24/real_contrast_vs_raw.csv")
x = (rc.nogueira_contrast - rc.nogueira_raw).dropna(); print("stability contrast-raw: mean", round(x.mean(), 4), "median", round(x.median(), 4), "W p", round(stats.wilcoxon(x.round(12)).pvalue, 3))

print("\n=== Mode E / U vs global")
for c in ["xgb", "rf", "lr"]:
    piv = g[g.classifier == c].pivot(index="ds", columns="lab", values="f1"); pm = g[g.classifier == c].pivot(index="ds", columns="lab", values="mr")
    for s in ["cs_svf E", "cs_svf U"]:
        x = (piv["cs_svf_global"] - piv[s]).round(12); y = (pm["cs_svf_global"] - pm[s]).dropna().round(12)
        print(c, s, "F1 mean diff", round(x.mean(), 4), "p", round(stats.wilcoxon(x).pvalue, 4), "| minority recall mean diff", round(y.mean(), 4), "n", len(y), "p", round(stats.wilcoxon(y).pvalue, 4) if (y != 0).any() else 1)

