"""Tracked sources for the numbers added to manuscript v9 (Nov 12, 2026). EVALUATION ONLY: reads the
cached datasets, the stored splits and the stored result rows; fits nothing and changes no result.

    python analysis/audit/v9_text_sources.py <repo root> [<out dir, default analysis/audit>]

Writes
  cap_class_counts.csv         per capped training fold: size of the smallest class before and after the
                               50,000-instance cap (cssvf.datasets.cap_training_rows), classes below 10
  duplicate_rows.csv           per dataset: share of test instances with an exact feature copy in their
                               training fold (after the cap), mean over the 10 folds; groups of identical
                               feature rows that carry more than one label
  own_size_keep_all.csv        per own-size selector: folds in which it kept every feature
  matched_size_union_excess.csv  per matched-size selector: folds whose subset is larger than CS-SVF's
  fold_p_range.csv             per dataset: smallest and largest number of encoded features over folds
"""
import glob
import json
import os
import pickle
import sys
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, "analysis", "audit")
sys.path.insert(0, R)
import cssvf.datasets as dsm  # noqa: E402


def load_raw(i):
    """The cached OpenML table. cssvf.datasets.load_raw needs the openml package; without it, read the
    cached pickle directly (same table)."""
    try:
        X, y, _ = dsm.load_raw(i, f"{R}/openml_cache")
        return X, y
    except ImportError:
        base = f"{R}/openml_cache/org/openml/www/datasets/{i}"
        df, _, _ = pickle.load(open(f"{base}/dataset_{i}.pkl.py3", "rb"))
        ns = "{http://openml.org/openml}"
        t = ET.parse(f"{base}/description.xml").getroot().find(ns + "default_target_attribute").text
        return df.drop(columns=t), df[t]


cap, dup = [], []
for d in sorted(dsm.BY_ID):
    spec = dsm.BY_ID[d]
    X, y = load_raw(d)
    Xc, yc, rep = dsm.clean(X, y, spec)
    K = rep["K"]
    h = pd.util.hash_pandas_object(Xc.astype(str), index=False).values
    g = pd.DataFrame({"h": h, "y": np.asarray(yc)}).groupby("h").y.nunique()
    share = []
    for s in json.load(open(f"{R}/splits/{d}.json"))["splits"]:
        tr, te = np.array(s["train"]), np.array(s["test"])
        if spec.capped:
            full = np.bincount(yc[tr], minlength=K)
            trc = dsm.cap_training_rows(tr, yc, s["seed"])
            c = np.bincount(yc[trc], minlength=K)
            k = int(np.argmin(full))
            cap.append(dict(dataset_id=d, name=spec.name, repeat=s["repeat"], fold=s["fold"], n_train_uncapped=len(tr),
                            n_train_capped=len(trc), smallest_class_uncapped=int(full[k]), smallest_class_capped=int(c[k]),
                            classes_below_10=int((c < 10).sum())))
            tr = trc
        trh = set(h[tr])
        share.append(np.mean([x in trh for x in h[te]]))
    dup.append(dict(dataset_id=d, name=spec.name, n_folds=len(share), test_in_train_pct=round(100 * float(np.mean(share)), 4),
                    label_conflict_groups=int((g > 1).sum())))
pd.DataFrame(cap).to_csv(f"{OUT}/cap_class_counts.csv", index=False)
pd.DataFrame(dup).to_csv(f"{OUT}/duplicate_rows.csv", index=False)

fr = []
for f in glob.glob(os.path.join(R, "results_full", "[0-9]*", "*__*.csv")):
    x = pd.read_csv(f, usecols=["dataset_id", "repeat", "fold", "classifier", "p", "n_selected_union", "status"])
    x["label"] = os.path.basename(f).rsplit("__", 1)[0]
    fr.append(x)
D = pd.concat(fr, ignore_index=True)
ok = D[(D.status == "ok") & (D.classifier == "xgb")].drop_duplicates(["dataset_id", "repeat", "fold", "label"])
KEY = ["dataset_id", "repeat", "fold"]
GLOBAL = ["anova", "mi", "mrmr", "relieff", "l1_lr", "gain", "perm", "shap_topk", "rus_shap_topk", "cs_svf_rank"]
own = ok[~ok.label.str.contains("@eq") & ~ok.label.str.startswith("cs_svf_global_") & (ok.label != "all")]
t = (own.assign(full=own.n_selected_union >= own.p).groupby("label")
     .agg(folds=("full", "size"), keep_all_folds=("full", "sum")).reset_index())
t["keep_all_pct"] = (100 * t.keep_all_folds / t.folds).round(4)
t["group"] = np.where(t.label.isin(GLOBAL), "global ranking", "other")
t.to_csv(f"{OUT}/own_size_keep_all.csv", index=False)

cs = ok[ok.label == "cs_svf_global"].set_index(KEY).n_selected_union
rows = []
for lab in sorted(l for l in ok.label.unique() if l.endswith("@eq")):
    dlt = (ok[ok.label == lab].set_index(KEY).n_selected_union - cs).dropna()
    rows.append(dict(label=lab, folds=len(dlt), folds_larger=int((dlt > 0).sum()), folds_smaller=int((dlt < 0).sum()),
                     max_excess=int(dlt.max())))
pd.DataFrame(rows).to_csv(f"{OUT}/matched_size_union_excess.csv", index=False)

a = D[D.label == "all"].groupby("dataset_id").p.agg(p_min="min", p_max="max").reset_index()
a["name"] = [dsm.BY_ID[i].name for i in a.dataset_id]
a.to_csv(f"{OUT}/fold_p_range.csv", index=False)
print("written to", OUT)
