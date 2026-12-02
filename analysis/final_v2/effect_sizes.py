"""Effect sizes and paired differences for every Holm-corrected comparison (audit item 12, Nov 6, 2026).

EVALUATION ONLY. Reads the same per-fold result files as final_analysis_v2.py, with the same loader,
the same dataset means (mean over the 10 outer folds, a dataset counts only with all 10 folds ok) and
the same families, and recomputes the Wilcoxon and Holm p-values so that each effect size sits next
to the p-value it belongs to. The script asserts that p and p_holm equal the tracked
analysis_final_v2/wilcoxon_holm_full_family.csv.

Per family, endpoint, classifier and comparator (difference = CS-SVF minus comparator, per dataset):
  n                 datasets in the comparison
  median_diff       median paired difference
  mean_diff         mean paired difference
  hl                Hodges-Lehmann estimate (median of the Walsh averages)
  hl_lo, hl_hi      distribution-free 95% confidence interval for the pseudo-median, from the
                    Walsh averages and the exact Wilcoxon signed-rank critical value
                    (conservative, achieved coverage >= .95; reported in column hl_cover)
  r_rb              matched-pairs rank-biserial correlation (W+ - W-) / (W+ + W-), on the nonzero
                    differences, the same pairs scipy.stats.wilcoxon uses (zero_method "wilcox")
  wins, ties, losses  datasets with difference > 0, = 0, < 0 (exact zero, as in the Holm table)
  wtl_005           wins / ties / losses with a tie at |difference| <= .005 (Table 8 convention)
  p, p_holm         two-sided Wilcoxon p and its Holm adjustment within family x endpoint x classifier

Usage:  python analysis/final_v2/effect_sizes.py <repo root> <output dir>
Writes: <out>/effect_sizes.csv and <out>/effect_sizes.md
"""
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)

CL = ["xgb", "rf", "lr"]
MET = ["macro_f1", "balanced_acc"]
PRIMARY = "cs_svf_global"
ABLATION = ("cs_svf_global_raw", "cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample",
            "cs_svf_global_unbalanced")
TIE = 0.005
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)

# ------------------------------------------------------------------ load (as final_analysis_v2.py)
frames = []
for d in sorted(int(p.name) for p in (root / "results_full").iterdir() if p.is_dir() and p.name.isdigit()):
    for f in (root / "results_full" / str(d)).glob("*__*.csv"):
        if f.name.rsplit("__", 1)[0] in ABLATION:
            continue
        frames.append(pd.read_csv(f, usecols=["dataset_id", "selector", "classifier", "mode", "macro_f1",
                                              "balanced_acc", "status"]))
D = pd.concat(frames, ignore_index=True)
D["sel"] = D.selector.where(D["mode"] == "global", D.selector + " " + D["mode"])
D["ds"] = D.dataset_id.map(names)
ok = D[D.status == "ok"]
G = ok.groupby(["sel", "ds", "classifier"]).agg(folds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"),
                                                balanced_acc=("balanced_acc", "mean")).reset_index()
complete = G[G.folds == 10]
sels = sorted(complete.sel.unique())
EQ = [s for s in sels if "@eq" in s and not s.startswith("cs_svf_rank@eq")]
OWN = [s for s in sels if "@eq" not in s and s not in (PRIMARY, "shap_select_val50")]


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def signed_rank_null(n):
    """Exact null distribution of W+ for n untied nonzero pairs: counts over 0..n(n+1)/2."""
    c = np.zeros(n * (n + 1) // 2 + 1); c[0] = 1
    for k in range(1, n + 1):
        c[k:] = c[k:] + c[:-k].copy()
    return c / c.sum()


def hl_ci(x, level=0.95):
    """Hodges-Lehmann estimate and distribution-free CI from Walsh averages (all pairs i <= j)."""
    x = np.asarray(x, float); n = len(x)
    walsh = np.sort([(x[i] + x[j]) / 2 for i, j in combinations_with_replacement(range(n), 2)])
    est = float(np.median(walsh))
    if n < 6:
        return est, np.nan, np.nan, np.nan
    pmf = signed_rank_null(n); cdf = np.cumsum(pmf)
    # largest c with P(W+ <= c - 1) <= alpha/2; CI = [walsh_(c), walsh_(M + 1 - c)] (1-based)
    a2 = (1 - level) / 2
    c = int(np.searchsorted(cdf, a2, side="right"))      # number of values with cdf <= a2
    c = max(c, 1)
    cover = 1 - 2 * (cdf[c - 1] if c - 1 >= 0 else 0.0)
    M = len(walsh)
    return est, float(walsh[c - 1]), float(walsh[M - c]), float(cover)


def rank_biserial(x):
    nz = x[np.abs(x) > 1e-12]
    if not len(nz):
        return 0.0
    r = stats.rankdata(np.abs(nz))
    wp, wm = r[nz > 0].sum(), r[nz < 0].sum()
    return float((wp - wm) / (wp + wm))


rows = []
for fam, members in (("matched size", EQ), ("own size", OWN)):
    for metric in MET:
        for c in CL:
            res = []
            for s in members:
                w = complete[(complete.classifier == c) & complete.sel.isin([PRIMARY, s])].pivot_table(
                    index="ds", columns="sel", values=metric).dropna()
                x = (w[PRIMARY] - w[s]).to_numpy()
                nz = x[np.abs(x) > 1e-12]
                p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
                hl, lo, hi, cover = hl_ci(x)
                res.append(dict(family=fam, metric=metric, classifier=c, vs=s, n=len(x),
                                median_diff=float(np.median(x)), mean_diff=float(x.mean()),
                                hl=hl, hl_lo=lo, hl_hi=hi, hl_cover=cover, r_rb=rank_biserial(x),
                                wins=int((x > 1e-12).sum()), ties=int((np.abs(x) <= 1e-12).sum()),
                                losses=int((x < -1e-12).sum()),
                                wtl_005=f"{int((x > TIE).sum())}/{int((np.abs(x) <= TIE).sum())}/{int((x < -TIE).sum())}",
                                p=float(p)))
            for r_, a in zip(res, holm([r_["p"] for r_ in res])):
                r_["p_holm"] = float(a)
            rows += res
E = pd.DataFrame(rows)

# consistency with the tracked Holm table (same data, same code path)
ref = root / "analysis_final_v2" / "wilcoxon_holm_full_family.csv"
if ref.exists():
    W = pd.read_csv(ref)
    m = E.merge(W, on=["family", "metric", "classifier", "vs"], suffixes=("", "_ref"))
    assert len(m) == len(E) == len(W), (len(m), len(E), len(W))
    for col in ("n", "median_diff", "mean_diff", "p", "p_holm", "wins", "losses", "ties"):
        assert np.allclose(m[col].astype(float), m[col + "_ref"].astype(float), atol=1e-12), col
E.to_csv(out / "effect_sizes.csv", index=False)


# ------------------------------------------------------------------ markdown summary
def f3(v):
    if pd.isna(v):
        return "—"
    s = f"{abs(v):.3f}".lstrip("0") if abs(v) < 1 else f"{abs(v):.3f}"
    return ("−" if v < -5e-4 else ("+" if v > 5e-4 else "")) + s


def fp(p):
    return "< .001" if p < .001 else f"{p:.3f}".lstrip("0")


L = ["# Effect sizes for the Holm-corrected Wilcoxon comparisons", "",
     "*Evaluation only, `analysis/final_v2/effect_sizes.py`. Difference = CS-SVF minus comparator, per dataset "
     "(mean over 10 outer folds). HL: Hodges-Lehmann pseudo-median with its distribution-free 95% CI. r_rb: "
     "matched-pairs rank-biserial correlation (+1: CS-SVF higher on every dataset). p and Holm p are identical "
     "to `wilcoxon_holm_full_family.csv` (asserted).*", ""]
for fam in ("matched size", "own size"):
    for metric in MET:
        L += [f"## {fam}, {metric}", "",
              "| Comparator | Classifier | n | Median Δ | HL Δ [95% CI] | r_rb | W/T/L (±.005) | Holm p |",
              "|---|---|---|---|---|---|---|---|"]
        sub = E[(E.family == fam) & (E.metric == metric)]
        for v in sorted(sub.vs.unique(), key=str.lower):
            for c in CL:
                r = sub[(sub.vs == v) & (sub.classifier == c)].iloc[0]
                L.append(f"| {v} | {c} | {r.n} | {f3(r.median_diff)} | {f3(r.hl)} [{f3(r.hl_lo)}, {f3(r.hl_hi)}] | "
                         f"{r.r_rb:+.2f} | {r.wtl_005} | {fp(r.p_holm)} |")
        L.append("")
(out / "effect_sizes.md").write_text("\n".join(L) + "\n", encoding="utf-8")

# ------------------------------------------------------------------ manuscript-shaped draft (Table 6 layout)
NAME = {'anova': 'ANOVA F', 'gain': 'GBDT gain', 'l1_lr': 'L1 logistic regression', 'mi': 'Mutual information',
        'mrmr': 'mRMR', 'perm': 'Permutation importance', 'relieff': 'ReliefF', 'random': 'Random subset',
        'rus_shap_topk': 'Undersampled SHAP top-k', 'shap_topk': 'SHAP top-k',
        'perclass_shap_topk U': 'Per-class SHAP top-k, Mode U', 'perclass_shap_topk E': 'Per-class SHAP top-k, Mode E',
        'pineda_mi U': 'Pineda-Bautista (MI), Mode U', 'pineda_mi E': 'Pineda-Bautista (MI), Mode E',
        'cs_svf U': 'CS-SVF Mode U', 'cs_svf E': 'CS-SVF Mode E', 'cs_svf_rank': 'CS-SVF ranking, inner-CV size',
        'all': 'All features', 'boruta': 'Boruta', 'rfecv': 'RFECV (random forest)', 'powershap': 'Powershap',
        'shap_select': 'Shap-select (n = 13)'}
CELLS = [(m, c) for m in MET for c in CL]
T = ["**Table 6 (effect sizes, draft).** Same comparisons and layout as Table 6. Each cell gives the "
     "Hodges-Lehmann estimate of the CS-SVF-minus-comparator difference over datasets, its distribution-free "
     "95% confidence interval, and the matched-pairs rank-biserial correlation r (+1: CS-SVF higher on every "
     "dataset with a nonzero difference). Holm-adjusted p-values are in Table 6. F1, macro-F1; BA, balanced "
     "accuracy.", ""]
for fam, lab in (("matched size", "(a) Matched size"), ("own size", "(b) Own size")):
    T += [lab, "", "| Comparator | XGB F1 | RF F1 | LR F1 | XGB BA | RF BA | LR BA |", "|---|---|---|---|---|---|---|"]
    sub = E[E.family == fam]
    for v in sorted(sub.vs.unique(), key=lambda v: NAME[v.replace("@eq", "")].lower()):
        cells = []
        for m, c in CELLS:
            r = sub[(sub.vs == v) & (sub.metric == m) & (sub.classifier == c)].iloc[0]
            cells.append(f"{f3(r.hl)} [{f3(r.hl_lo)}, {f3(r.hl_hi)}]; r {r.r_rb:+.2f}".replace("+0.", "+.")
                         .replace("-0.", "−.").replace("r +1.00", "r 1.00"))
        T.append(f"| {NAME[v.replace('@eq', '')]} | " + " | ".join(cells) + " |")
    T.append("")
(out / "effect_sizes_table6_draft.md").write_text("\n".join(T) + "\n", encoding="utf-8")
print(f"wrote {out / 'effect_sizes.csv'} ({len(E)} rows)")
