"""Duplicate-row sensitivity analysis (forensic audit of Nov 12, 2026, finding M2). EVALUATION ONLY.

Eleven datasets contain instances with identical feature values, and the stored stratified folds can
place such copies in both the training and the test part (analysis/audit/duplicate_rows.csv). This
script asks whether those copies change the comparisons between selectors.

Nothing is re-split, re-cleaned, re-selected or refitted. The script reads the per-instance
predictions archived by analysis/audit/archive_predictions.py (results_audit/predictions/, E19), which
were produced with the stored splits, the stored subsets and the benchmark classifiers, and re-scores
every fold on the test instances that have NO exact feature copy in that fold's (capped) training
data. Macro-F1 and balanced accuracy are computed exactly as cssvf.metrics.evaluate does. The
Holm-corrected Wilcoxon analysis of analysis/final_v2/final_analysis_v2.py (section 1) is then
repeated on the re-scored values: same unit (dataset mean over 10 folds), same completion rule, same
two families, same Holm families.

Reading rule, written before the analysis is run:
  R1  "Never significantly worse" holds under the sensitivity analysis if no cell has a Holm p < .05
      with a negative mean difference (CS-SVF minus comparator).
  R2  The Powershap and Shap-select statements hold if the number of significant cells in favour of
      CS-SVF is unchanged (5 of 6 and 6 of 6 in the benchmark run archived here).
  R3  Every other cell whose significance at Holm p < .05 differs from the benchmark is listed. The
      paper reports the count and names the cells; no cell is dropped.
If R1 or R2 fails, the claim is narrowed in the paper to what the sensitivity analysis supports.
The analysis is retrospective and is labelled so.

Usage (repo root first):
    python analysis/audit/duplicate_sensitivity.py <repo> [--pred results_audit/predictions]
           [--out analysis/audit] [--datasets 181 39]
Writes
    duplicate_sensitivity_folds.csv     per dataset, fold, selector label, classifier: scores on all
                                        test rows (checked against the stored row) and on unique rows
    duplicate_sensitivity_wilcoxon.csv  the Wilcoxon/Holm table on unique rows, next to the benchmark
                                        values recomputed from the archive
    duplicate_sensitivity_summary.md    rules R1 to R3 applied
With --datasets the script only writes the fold file (a partial run cannot be tested).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--pred", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--datasets", nargs="*", type=int, default=None)
args = ap.parse_args()
root = Path(args.root).resolve()
pred = Path(args.pred) if args.pred else root / "results_audit" / "predictions"
out = Path(args.out) if args.out else root / "analysis" / "audit"
sys.path.insert(0, str(root))
from cssvf.datasets import BENCHMARK, cap_training_rows, clean, load_raw  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402

PRIMARY = "cs_svf_global"
ABLATION = ("cs_svf_global_raw", "cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample",
            "cs_svf_global_unbalanced")
CL = ["xgb", "rf", "lr"]
MET = ["macro_f1", "balanced_acc"]
KEY = ["selector", "classifier", "mode"]


def score(y_true, y_pred, K):
    """Macro-F1 and balanced accuracy with the conventions of cssvf.metrics.evaluate."""
    return (f1_score(y_true, y_pred, average="macro", labels=np.arange(K), zero_division=0),
            balanced_accuracy_score(y_true, y_pred))


# ------------------------------------------------------------------ 1 re-score every fold
rows = []
for spec in [s for s in BENCHMARK if args.datasets is None or s.openml_id in args.datasets]:
    did = spec.openml_id
    X_raw, y_raw, _ = load_raw(did, str(root / "openml_cache"))
    X_df, y, report = clean(X_raw, y_raw, spec)
    K = report["K"]
    h = pd.util.hash_pandas_object(X_df.astype(str), index=False).to_numpy()   # one hash per feature row
    stored = pd.concat([pd.read_csv(f, usecols=["repeat", "fold", "selector", "classifier", "mode", "macro_f1",
                                                "balanced_acc", "status"])
                        for f in sorted((root / "results_full" / str(did)).glob("*__*.csv"))], ignore_index=True)
    stored = stored[stored.status == "ok"].set_index(["repeat", "fold"] + KEY)
    for r in range(N_REPEATS):
        for f in range(N_FOLDS):
            split = load_split(did, r, f, str(root / "splits"))
            tr = np.asarray(split["train"])
            if spec.capped:
                tr = cap_training_rows(tr, y, split["seed"])
            in_train = set(h[tr].tolist())
            P = pd.read_parquet(pred / str(did) / f"r{r}_f{f}.parquet", columns=KEY + ["row", "y_true", "y_pred"])
            P["unique"] = ~pd.Series(h[P["row"].to_numpy()]).isin(in_train).to_numpy()
            for (sel, c, mode), g in P.groupby(KEY, sort=False):
                u = g[g["unique"]]
                f1a, baa = score(g.y_true.to_numpy(), g.y_pred.to_numpy(), K)
                f1u, bau = score(u.y_true.to_numpy(), u.y_pred.to_numpy(), K) if len(u) else (np.nan, np.nan)
                s = stored.loc[(r, f, sel, c, mode)]
                rows.append(dict(dataset_id=did, ds=spec.name, repeat=r, fold=f, selector=sel, classifier=c, mode=mode,
                                 n_test=len(g), n_unique=len(u), classes_unique=int(u.y_true.nunique()), K=K,
                                 macro_f1_all=f1a, balanced_acc_all=baa, macro_f1_unique=f1u, balanced_acc_unique=bau,
                                 max_abs_diff_stored=max(abs(f1a - s.macro_f1), abs(baa - s.balanced_acc))))
    print(f"{spec.name}: done", flush=True)
D = pd.DataFrame(rows)
D.to_csv(out / "duplicate_sensitivity_folds.csv", index=False)
if args.datasets is not None:
    print("partial run: fold file only")
    sys.exit(0)

# ------------------------------------------------------------------ 2 Wilcoxon/Holm as in final_analysis_v2 section 1
D = D[~D.selector.isin(ABLATION)].copy()
D["sel"] = D.selector.where(D["mode"] == "global", D.selector + " " + D["mode"])


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


def family_tests(suffix):
    G = D.groupby(["sel", "ds", "classifier"]).agg(folds=("fold", "size"), **{m: (f"{m}_{suffix}", "mean") for m in MET}).reset_index()
    complete = G[G.folds == 10]
    sels = sorted(complete.sel.unique())
    EQ = [s for s in sels if "@eq" in s and not s.startswith("cs_svf_rank@eq")]
    OWN = [s for s in sels if "@eq" not in s and s not in (PRIMARY, "shap_select_val50")]
    res_all = []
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
                    res.append(dict(family=fam, metric=metric, classifier=c, vs=s, n=len(x), median_diff=np.median(x),
                                    mean_diff=x.mean(), p=p))
                for r_, a in zip(res, holm([r_["p"] for r_ in res])):
                    r_["p_holm"] = a
                res_all += res
    return pd.DataFrame(res_all)


IDX = ["family", "metric", "classifier", "vs"]
W = family_tests("unique").merge(family_tests("all"), on=IDX, suffixes=("_unique", "_all"))
ref = pd.read_csv(root / "analysis_final_v2" / "wilcoxon_holm_full_family.csv")[IDX + ["p_holm"]].rename(columns={"p_holm": "p_holm_benchmark"})
W = W.merge(ref, on=IDX, how="left")
W.to_csv(out / "duplicate_sensitivity_wilcoxon.csv", index=False)

# ------------------------------------------------------------------ 3 the reading rules
sig_u, sig_a = W.p_holm_unique < .05, W.p_holm_all < .05
worse = W[sig_u & (W.mean_diff_unique < 0)]
changed = W[sig_u != sig_a]
share = D.drop_duplicates(["dataset_id", "repeat", "fold"]).groupby("ds").apply(lambda g: 1 - g.n_unique.sum() / g.n_test.sum())
L = ["# Duplicate-row sensitivity analysis (forensic audit finding M2)", "",
     "*Evaluation only, retrospective. `analysis/audit/duplicate_sensitivity.py`. Every fold re-scored on the test instances "
     "without an exact feature copy in its training data; nothing re-split, re-selected or refitted. Reading rules R1 to R3 "
     "are in the script's docstring and were written before the run.*", "",
     f"- Archive check: largest |score recomputed from the archive on all test rows − stored benchmark score| = {D.max_abs_diff_stored.max():.4f}.",
     f"- Largest |Holm p recomputed from the archive on all rows − benchmark Holm p| = {(W.p_holm_all - W.p_holm_benchmark).abs().max():.4f}.",
     f"- Datasets with removed test rows: " + ", ".join(f"{k} ({100 * v:.1f}%)" for k, v in share[share > 0].sort_values(ascending=False).items()) + ".",
     f"- Folds where the unique test rows miss at least one class: {int((D.drop_duplicates(['dataset_id', 'repeat', 'fold']).classes_unique < D.drop_duplicates(['dataset_id', 'repeat', 'fold']).K).sum())}.", "",
     f"**R1.** Cells with CS-SVF significantly worse on unique rows: {len(worse)} of {len(W)}"
     + ("." if worse.empty else ": " + "; ".join(f"{r.family}, {r.metric}, {r.classifier}, {r.vs} (Holm p {r.p_holm_unique:.3f})" for r in worse.itertuples()) + "."), ""]
for vs in ("powershap", "shap_select"):
    x = W[(W.family == "own size") & (W.vs == vs)]
    L.append(f"**R2, {vs}.** Significant cells in favour of CS-SVF: {int(((x.p_holm_unique < .05) & (x.mean_diff_unique > 0)).sum())} of {len(x)} "
             f"on unique rows, {int(((x.p_holm_all < .05) & (x.mean_diff_all > 0)).sum())} of {len(x)} on all rows.")
L += ["", f"**R3.** Cells whose significance at Holm p < .05 differs between unique rows and all rows: {len(changed)} of {len(W)}.", ""]
if len(changed):
    L += ["| Family | Metric | Classifier | Comparator | Holm p, all rows | Holm p, unique rows | Mean diff, unique rows |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r.family} | {r.metric} | {r.classifier} | {r.vs} | {r.p_holm_all:.3f} | {r.p_holm_unique:.3f} | {r.mean_diff_unique:+.4f} |"
          for r in changed.itertuples()]
(out / "duplicate_sensitivity_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
