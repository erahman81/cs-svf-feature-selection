"""E15 isolated re-timing summary (D-021). Read-only.

Usage: python analysis/retiming/retiming_summary.py <repo root>
Writes analysis/retiming/retiming_summary.md and retiming_summary.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1]).resolve()
out = root / "analysis" / "retiming"
NAMES = {39: "ecoli", 1466: "cardiotocography", 6: "letter", 1515: "micro-mass", 1106: "GCM"}
METHODS = ["cs_svf_global", "shap_topk", "boruta", "mrmr", "powershap", "shap_select", "all"]

rows, match = [], []
for d, name in NAMES.items():
    for m in METHODS:
        f = root / "results_retiming" / str(d) / f"{m}__xgb.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        ok = r[r.status == "ok"]
        rows.append(dict(dataset=name, method=m, folds_ok=len(ok), folds=len(r),
                         sel_median_s=ok.selection_time_s.median(), sel_min_s=ok.selection_time_s.min(),
                         sel_max_s=ok.selection_time_s.max(), xgb_train_median_s=ok.train_time_s.median(),
                         k_median=ok.n_selected_union.median()))
        b = pd.read_csv(root / "results_full" / str(d) / f"{m}__xgb.csv")
        b = b[(b.repeat == 0) & (b.status == "ok")].set_index("fold")
        a = ok.set_index("fold")
        common = a.index.intersection(b.index)
        same = sum(json.loads(a.loc[i, "selected_union_json"]) == json.loads(b.loc[i, "selected_union_json"])
                   for i in common)
        bench = b.loc[common, "selection_time_s"].median() if len(common) else float("nan")
        match.append(dict(dataset=name, method=m, folds_compared=len(common), same_subset=same,
                          bench_sel_median_s=bench))

t = pd.DataFrame(rows).merge(pd.DataFrame(match), on=["dataset", "method"])
t.to_csv(out / "retiming_summary.csv", index=False)

L = ["# E15 isolated re-timing (D-021)", "",
     "*Descriptive timings on one machine (i7-11800H, 8 threads, one process at a time, otherwise idle), "
     "repeat 0, folds 0-4. Selection time is the selector fit only; training time is XGBoost on the selected "
     "subset. No complexity or scalability claim. Benchmark medians are the same 5 folds from results_full, "
     "measured under contention.*", "",
     "| Dataset | Method | Folds ok | Selection median s (min-max) | Benchmark median s | XGB train median s | k median | Same subset as benchmark |",
     "|---|---|---|---|---|---|---|---|"]
for r in t.itertuples():
    L.append(f"| {r.dataset} | {r.method} | {r.folds_ok}/{r.folds} | {r.sel_median_s:.1f} ({r.sel_min_s:.1f}-{r.sel_max_s:.1f}) | "
             f"{r.bench_sel_median_s:.1f} | {r.xgb_train_median_s:.2f} | {r.k_median:.0f} | {r.same_subset}/{r.folds_compared} |")
L += ["", "Shap-select was not run on micro-mass and GCM (it never completed there in the benchmark; D-021)."]
# Interpretation of the mismatches, checked by hand on Oct 29-30 (benchmark --n-jobs 4, queue_full.ps1:63).
L += ["", "**Subset mismatches with the benchmark (same seeds):**",
      "- GCM cs_svf_global, fold 1: 34 features vs 33 in the benchmark, all 33 shared. Macro-F1 .536 vs .583 "
      "(38 test samples). The timing runs used 8 threads, while the benchmark used 4 (`scripts/queues/queue_full.ps1:63`, "
      "`--n-jobs 4`). The difference is consistent with possible thread-count-dependent non-determinism in histogram "
      "boosting. This is not verified: exact reproduction would need that fold rerun with 4 threads.",
      "- cardiotocography shap_select, folds 1 and 2: 9 vs 8 and 7 vs 8 features (7 and 5 shared). Shap-select's "
      "internal fitting differs between runs.",
      "- All other 31 dataset x method cells match the benchmark on all 5 folds.",
      "- The benchmark results stay as reported. These runs are for timing only."]
(out / "retiming_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
