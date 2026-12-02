"""D-010 synthetic baselines vs cs_svf_global on the main design (read-only)."""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 220, "display.max_rows", 200)
syn = Path(sys.argv[1]) / "results" / "synthetic"
CELL = ["delta", "K", "ir", "n_noise", "rep"]
M = ["min_class_own_recall", "mean_own_recall", "signal_recall", "n_noise_selected", "n_selected"]
b = pd.read_csv(syn / "baselines_main.csv")
a = pd.read_csv(syn / "ablation_main.csv")
g = a[(a.relevance == "signed") & (a.method == "global_equal")].copy()
print("cells: baselines", len(b[CELL].drop_duplicates()), "| cs_svf_global", len(g[CELL].drop_duplicates()))

print("\n(1) Matched size: each baseline cut at |cs_svf_global| for that cell and q (means over cells)")
rows = []
for q in sorted(g.q.unique()):
    gq = g[g.q == q].set_index(CELL)[M]
    rows.append(dict(q=q, selector="cs_svf_global", **gq.mean().to_dict()))
    for s in sorted(b.selector.unique()):
        bq = b[(b.selector == s) & (b.size_rule == f"@{q:g}")]
        if bq.empty:
            continue
        bq = bq.set_index(CELL)[M]
        dif = (gq["min_class_own_recall"] - bq["min_class_own_recall"]).dropna()
        dn = (gq["n_noise_selected"] - bq["n_noise_selected"]).dropna()
        rows.append(dict(q=q, selector=s, **bq.mean().to_dict(),
                         cs_better_smallest=int((dif > 0).sum()), cs_worse_smallest=int((dif < 0).sum()),
                         cs_less_noise=int((dn < 0).sum()), cs_more_noise=int((dn > 0).sum())))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n(2) Own size (inner-CV f for rankers; Boruta's own rule), means over cells; cs_svf_global at q = 0.05 for reference")
own = b[b.size_rule == "own"].groupby("selector")[M].mean()
own.loc["cs_svf_global (q=.05)"] = g[g.q == 0.05][M].mean()
print(own.round(3).to_string())

print("\n(3) By noise level, matched size at q = 0.05: smallest-class recall / noise selected")
t = b[b.size_rule == "@0.05"].groupby(["selector", "n_noise"])[["min_class_own_recall", "n_noise_selected"]].mean().unstack()
gg = g[g.q == 0.05].groupby("n_noise")[["min_class_own_recall", "n_noise_selected"]].mean().unstack()
t.loc["cs_svf_global"] = gg
print(t.round(3).to_string())

print("\n(4) By K, matched size at q = 0.05: smallest-class own-block recall")
t = b[b.size_rule == "@0.05"].groupby(["selector", "K"]).min_class_own_recall.mean().unstack()
t.loc["cs_svf_global"] = g[g.q == 0.05].groupby("K").min_class_own_recall.mean()
print(t.round(3).to_string())
print("\nmedian fit time per cell (s):", b.groupby("selector").fit_time_s.median().round(1).to_dict())
