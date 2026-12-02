"""Contrast vs raw per-class SHAP on the main synthetic design (D-010 / C-023). Read-only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220, "display.max_rows", 200)
syn = Path(sys.argv[1]) / "results" / "synthetic"
CELL = ["delta", "K", "ir", "n_noise", "rep"]
M = ["min_class_own_recall", "mean_own_recall", "signal_recall", "n_noise_selected", "n_selected"]
c = pd.read_csv(syn / "ablation_main.csv")
c = c[(c.relevance == "signed") & c.method.isin(["per_class_union", "global_equal", "global_equal_matched"])]
c = c.assign(transform="contrast")
r = pd.read_csv(syn / "contrast_raw_main.csv").assign(transform="raw")
d = pd.concat([c, r], ignore_index=True)
print("cells:", d.groupby("transform")[CELL].apply(lambda g: len(g.drop_duplicates())).to_dict())

print("\n(1) Same q: means over 360 cells")
t = d[d.method != "global_equal_matched"].pivot_table(index=["method", "q"], columns="transform", values=M[:4])
for m in M[:4]:
    t[(m, "diff")] = t[(m, "contrast")] - t[(m, "raw")]
cols = [(m, s) for m in M[:4] for s in ("contrast", "raw", "diff")]
print(t[cols].round(4).to_string())

print("\n(2) Paired cells, same q: contrast higher / lower on smallest-class own-block recall")
p = d[d.method != "global_equal_matched"].pivot_table(index=["method", "q"] + CELL, columns="transform",
                                                       values="min_class_own_recall").reset_index()
p["d"] = p.contrast - p.raw
print(p.groupby(["method", "q"]).agg(higher=("d", lambda x: (x > 0).sum()), lower=("d", lambda x: (x < 0).sum()),
                                    tied=("d", lambda x: (x == 0).sum())).to_string())

print("\n(3) Matched noise: raw recall interpolated at contrast's noise count, per cell (piecewise linear over the 3 q points)")


def at_noise(g, target, col):
    g = g.groupby("n_noise_selected")[col].mean().sort_index()
    x, y = g.index.to_numpy(float), g.to_numpy(float)
    return float(np.interp(target, x, y)), bool(target < x.min() or target > x.max())


rows = []
for method in ("global_equal", "per_class_union"):
    sub = d[d.method == method]
    for key, g in sub.groupby(CELL):
        gc, gr = g[g["transform"] == "contrast"], g[g["transform"] == "raw"]
        for _, row in gc.iterrows():
            out = {"method": method, "q": row.q, "noise": row.n_noise_selected, "cell_noise": key[3]}
            for col in ("min_class_own_recall", "mean_own_recall", "signal_recall"):
                v, ext = at_noise(gr, row.n_noise_selected, col)
                out[col] = row[col] - v
                out["extrapolated"] = ext
            rows.append(out)
mn = pd.DataFrame(rows)
print("contrast minus raw at the same number of noise features (positive = contrast better):")
print(mn.groupby(["method", "q"]).agg(mean_noise=("noise", "mean"), d_smallest=("min_class_own_recall", "mean"),
                                     d_mean_own=("mean_own_recall", "mean"), d_signal=("signal_recall", "mean"),
                                     share_extrapolated=("extrapolated", "mean")).round(4).to_string())
print("\nsame, interpolated points only (contrast noise inside raw's range):")
print(mn[~mn.extrapolated].groupby(["method", "q"]).agg(n=("noise", "size"), d_smallest=("min_class_own_recall", "mean"),
                                                        d_mean_own=("mean_own_recall", "mean"),
                                                        d_signal=("signal_recall", "mean")).round(4).to_string())

print("\n(4) Matched size: global top-|U| (global_equal_matched), contrast vs raw")
s = d[d.method == "global_equal_matched"].pivot_table(index="q", columns="transform", values=M)
print(s.round(4).to_string())

print("\n(5) By noise level, global_equal at q = 0.05")
print(d[(d.method == "global_equal") & (d.q == 0.05)].pivot_table(index="n_noise", columns="transform",
                                                                  values=M[:4]).round(4).to_string())
print("\nraw fallback: share of cells with >=1 class falling back:", round(float((r.fallback_classes > 0).mean()), 4))
