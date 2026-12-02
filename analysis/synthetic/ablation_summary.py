import sys
import pandas as pd

pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 30)
root = sys.argv[1]
d = pd.concat([pd.read_csv(f"{root}/results/synthetic/ablation_{x}.csv") for x in ("main", "signflip")])
CELL = ["delta", "K", "ir", "n_noise", "rep"]
M = ["min_class_own_recall", "mean_own_recall", "shared_recall", "signal_recall", "n_noise_selected", "n_selected"]
print("rows", len(d), "| cells per design", d.groupby("design")[CELL].apply(lambda g: len(g.drop_duplicates())).to_dict())
print("NaN counts:", d[M].isna().sum().to_dict())

print("\n(1) design x relevance x method x q, means over cells")
print(d.groupby(["design", "relevance", "method", "q"])[M].mean().round(4).to_string())

print("\n(2) rule (a): absolute minus signed")
key = ["design", "method", "q"] + CELL
w = d.pivot_table(index=key, columns="relevance", values=["min_class_own_recall", "n_noise_selected"])
diff = pd.DataFrame({m: w[(m, "absolute")] - w[(m, "signed")] for m in ("min_class_own_recall", "n_noise_selected")}).reset_index()
print("all methods and q:")
print(diff.groupby("design")[["min_class_own_recall", "n_noise_selected"]].mean().round(4).to_string())
print("per_class_union only (all q):")
print(diff[diff.method == "per_class_union"].groupby("design")[["min_class_own_recall", "n_noise_selected"]].mean().round(4).to_string())
print("per_class_union only, by q:")
print(diff[diff.method == "per_class_union"].groupby(["design", "q"])[["min_class_own_recall", "n_noise_selected"]].mean().round(4).to_string())

for design in ("main", "signflip"):
    print(f"\n({3 if design == 'main' else 4}) rule (b), {design}, signed: per_class_union vs global_equal_matched")
    s = d[(d.design == design) & (d.relevance == "signed") & d.method.isin(["per_class_union", "global_equal_matched"])]
    p = s.pivot_table(index=["q"] + CELL, columns="method", values="min_class_own_recall").reset_index()
    p["diff"] = p.per_class_union - p.global_equal_matched
    def summ(g):
        return pd.Series(dict(n_cells=len(g), pcu=g.per_class_union.mean(), gem=g.global_equal_matched.mean(),
                              mean_diff=g["diff"].mean(), higher=(g["diff"] > 0).sum(),
                              lower=(g["diff"] < 0).sum(), tied=(g["diff"] == 0).sum()))
    print("by q:")
    print(p.groupby("q").apply(summ, include_groups=False).round(4).to_string())
    print("by q x K:")
    print(p.groupby(["q", "K"]).apply(summ, include_groups=False).round(4).to_string())
    print("by K (all q):")
    print(p.groupby("K").apply(summ, include_groups=False).round(4).to_string())
