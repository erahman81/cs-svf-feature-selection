"""Counts the manuscript reports that no tracked output stored (Nov 6, 2026; audit item 2). EVALUATION ONLY.

Reads the git-ignored per-fold subset files results_full/<id>/subsets/cs_svf_global_r<r>_f<f>.json and writes
analysis_final_v2/raw_counts.csv (tracked), so the number gate can trace these numbers to a file:
  surrogate_fits            CS-SVF surrogate fits over the benchmark (folds x B resamples x 2 halves)
  early_stopping_skipped    fits whose log says early stopping was skipped
  early_stopping_datasets   datasets with at least one skipped fit
  early_stopping_kdd        skipped fits on KDDCup99 (OpenML 1113)
and analysis_final_v2/shap_select_status.csv: per dataset, the Shap-select folds that ended ok, error or
did_not_finish (from results_full/<id>/shap_select__xgb.csv; the three classifier files share one selection).
Also, each from git-ignored results, so the manuscript numbers trace to a tracked file (Nov 7, 2026):
  analysis_final_v2/shap_select_errors.csv     distinct error messages per dataset in results_full/shap_select_d016.log
  analysis_final_v2/superseded_ctg_macro_f1.csv pre-rule-5 cardiotocography macro-F1 per selector and classifier
                                               (results_full/_superseded_leak/1466/, kept apart, not used in the paper)
  analysis_final_v2/pilot_rules.csv            the Oct 21 pilot decision rules (C-020) recomputed from results/<id>/
                                               (5 pilot datasets): rule (c) inner-CV size vs FDR subset, GCM sizes,
                                               rule (b) Mode U vs cs_svf_rank@eq

Usage:  python analysis/numbers/raw_counts.py <repo root>
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1]).resolve()
B = int(re.search(r"n_resamples: int = (\d+)", (root / "cssvf/selectors/cs_svf.py").read_text()).group(1))
fits = skipped = kdd = 0
ds_skip = set()
for f in sorted((root / "results_full").glob("*/subsets/cs_svf_global_r*_f*.json")):
    if not re.fullmatch(r"cs_svf_global_r\d+_f\d+\.json", f.name):      # skip ablation labels (_raw, _pct75, ...)
        continue
    d = json.loads(f.read_text())
    n = sum("early stopping skipped" in m for m in d.get("log", []))
    fits += 2 * B
    skipped += n
    if n:
        ds_skip.add(f.parts[-3])
        kdd += n if f.parts[-3] == "1113" else 0
rows = [("surrogate_fits", fits), ("early_stopping_skipped", skipped), ("early_stopping_datasets", len(ds_skip)),
        ("early_stopping_kdd", kdd)]
pd.DataFrame(rows, columns=["item", "value"]).to_csv(root / "analysis_final_v2" / "raw_counts.csv", index=False)
print(dict(rows))

ss = []
for f in sorted((root / "results_full").glob("*/shap_select__xgb.csv")):
    st = pd.read_csv(f).status.value_counts()
    ss.append({"openml_id": int(f.parts[-2]), "folds": int(st.sum()), "ok": int(st.get("ok", 0)),
               "error": int(st.get("error", 0)), "did_not_finish": int(st.get("did_not_finish", 0))})
dt = pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name", "n", "p_encoded", "K"]]
ss = dt.merge(pd.DataFrame(ss), on="openml_id", how="right").sort_values("openml_id")
ss.to_csv(root / "analysis_final_v2" / "shap_select_status.csv", index=False)
print(ss.to_string(index=False))

# Shap-select error messages, per dataset, from the run log
err, cur = [], None
for line in (root / "results_full" / "shap_select_d016.log").read_text(errors="replace").splitlines():
    m = re.match(r"begin (\d+) shap_select", line)
    if m:
        cur = int(m.group(1))
    elif line.startswith("RuntimeError: ") and cur is not None:
        err.append((cur, line.split("RuntimeError: ")[-1].strip()))
e = pd.DataFrame(err, columns=["openml_id", "message"]).value_counts().rename("n").reset_index()
e["gib"] = e.message.str.extract(r"allocate ([\d.]+) GiB")[0].astype(float)
e.sort_values(["openml_id", "n"], ascending=[True, False]).to_csv(root / "analysis_final_v2" / "shap_select_errors.csv", index=False)

# Superseded (pre-rule-5) cardiotocography results
sup = pd.concat([pd.read_csv(f) for f in sorted((root / "results_full/_superseded_leak/1466").glob("*__*.csv"))])
sup = sup[sup.status == "ok"]
g = sup.groupby(["selector", "mode", "classifier"], dropna=False).macro_f1.agg(["median", "mean", "min", "count"]).reset_index()
g["matched_size"] = g.selector.str.endswith("@eq")
g.to_csv(root / "analysis_final_v2" / "superseded_ctg_macro_f1.csv", index=False)

# Pilot decision rules (C-020), recomputed from the pilot result files
pil = pd.concat([pd.read_csv(f) for f in sorted((root / "results").glob("[0-9]*/*__*.csv"))])
pil = pil[pil.status == "ok"]
mm = pil.groupby(["selector", "mode", "classifier", "dataset_id"]).agg(f1=("macro_f1", "mean"), k=("n_selected_union", "mean")).reset_index()
rows = []
for c in ("xgb", "rf", "lr"):
    r_ = mm[(mm.selector == "cs_svf_rank") & (mm.classifier == c)].f1.mean()
    g_ = mm[(mm.selector == "cs_svf_global") & (mm.classifier == c)].f1.mean()
    rows += [("rule_c_rank_mean_f1", c, r_), ("rule_c_global_mean_f1", c, g_), ("rule_c_rank_ge_global", c, float(r_ >= g_))]
    u = mm[(mm.selector == "cs_svf") & (mm["mode"] == "U") & (mm.classifier == c)].set_index("dataset_id").f1
    e_ = mm[(mm.selector == "cs_svf_rank@eq") & (mm.classifier == c)].set_index("dataset_id").f1
    rows += [("rule_b_max_U_minus_rank_eq", c, (u - e_).max()), ("rule_b_datasets_U_ge_rank_eq_by_01", c, float(((u - e_) >= .01).sum()))]
rows.append(("rule_c_classifiers_rank_ge_global", "all", sum(v for i, _, v in rows if i == "rule_c_rank_ge_global")))
rows.append(("rule_c_classifiers", "all", 3.0))
for s_ in ("cs_svf_rank", "cs_svf_global"):
    rows.append((f"gcm_mean_k_{s_}", "all", mm[(mm.selector == s_) & (mm.dataset_id == 1106)].k.mean()))
pd.DataFrame(rows, columns=["item", "classifier", "value"]).to_csv(root / "analysis_final_v2" / "pilot_rules.csv", index=False)

