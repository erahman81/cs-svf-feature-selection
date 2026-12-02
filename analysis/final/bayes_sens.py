import sys, numpy as np, pandas as pd
sys.argv = [sys.argv[0]] + sys.argv[1:]
src = open(sys.argv[1], encoding="utf-8").read()
start = src.index("def bayes_signed_rank"); end = src.index("P(\"\\n[3]")
exec(src[start:end])
o = sys.argv[2]
fr = pd.read_csv(o + "/retained_fraction.csv", index_col=0)
keep = fr[fr.median_frac < 1].index
import glob
rows = []
d = pd.concat([pd.read_csv(f, usecols=["dataset_id","selector","classifier","mode","macro_f1","status"]) for f in glob.glob(sys.argv[3] + "/results_full/*/*.csv") if "raw" not in f])
d = d[d.status == "ok"]; names = dict(pd.read_csv(sys.argv[3] + "/data_meta/dataset_table.csv")[["openml_id","name"]].values)
d["ds"] = d.dataset_id.map(names); d = d[d.ds.isin(keep) & (d["mode"] == "global")]
g = d.groupby(["selector","ds","classifier"]).macro_f1.mean().unstack(0)
for other in ("all", "shap_topk@eq"):
    for c in ("xgb","rf","lr"):
        x = (g.xs(c, level="classifier")["cs_svf_global"] - g.xs(c, level="classifier")[other]).to_numpy()
        for rope in (0.005, 0.01, 0.02):
            pl, pr, prt = bayes_signed_rank(x, rope)
            rows.append(dict(vs=other, classifier=c, n=len(x), rope=rope, P_left=pl, P_rope=pr, P_right=prt))
r = pd.DataFrame(rows); r.to_csv(o + "/bayes_signed_rank_excl_full_subsets.csv", index=False); print(r.round(3).to_string(index=False))
