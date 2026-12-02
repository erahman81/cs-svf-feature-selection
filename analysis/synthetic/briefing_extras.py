"""Extra read-only numbers for the expert briefing: mc100 rules (a)/(b), realised FDP, selection time."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220, "display.max_rows", 200)
root = Path(sys.argv[1])
syn = root / "results" / "synthetic"
CELL = ["delta", "K", "ir", "n_noise", "rep"]

a = pd.concat([pd.read_csv(syn / f"ablation_{x}.csv") for x in ("main", "signflip", "signflip_mc100")])
print("cells per design:", a.groupby("design")[CELL].apply(lambda g: len(g.drop_duplicates())).to_dict())

print("\n(a) absolute minus signed, mean over all methods and q")
w = a.pivot_table(index=["design", "method", "q"] + CELL, columns="relevance", values=["min_class_own_recall", "n_noise_selected"])
diff = pd.DataFrame({m: w[(m, "absolute")] - w[(m, "signed")] for m in ("min_class_own_recall", "n_noise_selected")}).reset_index()
print(diff.groupby("design")[["min_class_own_recall", "n_noise_selected"]].mean().round(4).to_string())

print("\n(b) per_class_union minus global_equal_matched, signed, min_class_own_recall")
s = a[(a.relevance == "signed") & a.method.isin(["per_class_union", "global_equal_matched"])]
p = s.pivot_table(index=["design", "q"] + CELL, columns="method", values="min_class_own_recall").reset_index()
p["d"] = p.per_class_union - p.global_equal_matched
print(p.groupby(["design", "q"]).agg(pcu=("per_class_union", "mean"), gem=("global_equal_matched", "mean"),
                                    diff=("d", "mean"), higher=("d", lambda x: (x > 0).sum()),
                                    lower=("d", lambda x: (x < 0).sum())).round(4).to_string())

print("\nRealised false-discovery proportion (noise selected / selected; 0 if nothing selected), signed relevance")
s = a[a.relevance == "signed"].copy()
s["fdp"] = np.where(s.n_selected > 0, s.n_noise_selected / s.n_selected.clip(lower=1), 0.0)
t = s[s.method.isin(["per_class_union", "global_equal"])].groupby(["design", "method", "q"]).agg(
    mean_fdp=("fdp", "mean"), share_cells_fdp_gt_q=("fdp", lambda x: np.nan), n=("fdp", "size")).reset_index()
t["share_cells_fdp_gt_q"] = [
    (s[(s.design == r.design) & (s.method == r.method) & (s.q == r.q)].fdp > r.q).mean() for r in t.itertuples()]
print(t.round(4).to_string(index=False))
print("\nmean FDP by n_noise (main design, signed):")
print(s[(s.design == "main") & s.method.isin(["per_class_union", "global_equal"])].groupby(
    ["method", "q", "n_noise"]).fdp.mean().unstack().round(4).to_string())

print("\nSelection time per fold (s), results_full, complete datasets, median across datasets of the per-dataset median")
cols = ["dataset_id", "selector", "classifier", "mode", "selection_time_s", "status"]
d = pd.concat([pd.read_csv(f, usecols=cols) for f in glob.glob(str(root / "results_full" / "*" / "*__xgb.csv"))])
d = d[(d.status == "ok") & (d["mode"].isin(["global", "U"]))]
done = d.groupby("dataset_id").selector.nunique()
d = d[d.dataset_id.isin(done[done >= 31].index)]
own = [x for x in d.selector.unique() if not x.endswith("@eq")]
m = d[d.selector.isin(own)].groupby(["selector", "dataset_id"]).selection_time_s.median().groupby("selector")
print(pd.DataFrame({"median_s": m.median(), "max_s": m.max()}).sort_values("median_s").round(1).to_string())
