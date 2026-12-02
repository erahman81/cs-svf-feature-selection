"""Fixed-k stability check for SHAP top-k (D-024, Nov 4, 2026). EVALUATION ONLY.

Question: is the own-size stability gap between cs_svf_global and shap_topk (paired median
+.439 Nogueira, results_summary section 7) explained by shap_topk's inner-CV subset size
varying across folds? The method code (cssvf/, run.py) is not changed.

Step 1, `score`: for every dataset and outer fold, rebuild the training fold exactly as run.py
does (same split, cap and preprocessor), recompute the shap_topk ranking scores
(MeanAbsShap.scores, the benchmark surrogate) with the fold's stored seed, and save them to
results_fixedk/<id>/shap_scores_r<r>_f<f>.npz with the encoded feature names. Resumable:
existing files are skipped. Reproducibility check: the top-k of the new scores must equal the
stored shap_topk and shap_topk@eq subsets of the same fold.

Step 2, `analyze`: Nogueira and Jaccard over the 10 folds for
  shap_topk_fixk_own : top-k with k = median of shap_topk's own-size k over the 10 folds
  shap_topk_fixk_cs  : top-k with k = median of cs_svf_global's k over the 10 folds
next to the stored cs_svf_global, shap_topk (own size) and shap_topk@eq subsets, all mapped
to encoded names with the same per-fold preprocessor.

Pre-specified reading (written before any score was computed):
  The k-variation mechanism is SUPPORTED if, over datasets where all are defined, the paired
  median of Nogueira(shap_topk_fixk_own) - Nogueira(shap_topk own size) is at least half of
  the paired median of Nogueira(cs_svf_global) - Nogueira(shap_topk own size) on the same
  datasets. Otherwise it is NOT ESTABLISHED. Wilcoxon p-values are raw and descriptive.

Usage:
  python analysis/stability_fixedk/fixedk_stability.py score   <repo> [--n-jobs 4] [--datasets ID ...]
  python analysis/stability_fixedk/fixedk_stability.py analyze <repo> <out dir>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FOLDS = [(r, f) for r in range(2) for f in range(5)]


def setup(root):
    sys.path.insert(0, str(root))


def fold_data(root, d_id, r, f, cache):
    from cssvf.datasets import BY_ID, cap_training_rows, clean, load_raw, make_preprocessor
    from cssvf.splits import load_split
    spec = BY_ID[d_id]
    if d_id not in cache:
        cache[d_id] = load_raw(spec.openml_id, str(root / "openml_cache"))
    X_raw, y_raw, _ = cache[d_id]
    X_df, y, _ = clean(X_raw, y_raw, spec)
    split = load_split(spec.openml_id, r, f, str(root / "splits"))
    seed = split["seed"]
    tr = np.asarray(split["train"])
    if spec.capped:
        tr = cap_training_rows(tr, y, seed)
    pre = make_preprocessor(X_df)
    X_tr = pre.fit_transform(X_df.iloc[tr]).astype(np.float32)
    return X_tr, y[tr], seed, list(pre.get_feature_names_out())


def datasets(root):
    return sorted(int(p.name) for p in (root / "results_full").iterdir()
                  if p.is_dir() and p.name.isdigit()
                  and all((p / "subsets" / f"shap_topk_r{r}_f{f}.json").exists() for r, f in FOLDS))


def top(scores, k):   # identical tie rule to baselines._top
    return sorted(np.argsort(-scores, kind="stable")[:k].tolist())


def cmd_score(root, n_jobs, only):
    from cssvf.selectors.baselines import MeanAbsShap
    out = root / "results_fixedk"
    out.mkdir(exist_ok=True)
    log = open(out / "score_progress.log", "a", encoding="utf-8")
    cache = {}
    for d in (only or datasets(root)):
        for r, f in FOLDS:
            path = out / str(d) / f"shap_scores_r{r}_f{f}.npz"
            if path.exists():
                continue
            t0 = time.perf_counter()
            X, y, seed, names = fold_data(root, d, r, f, cache)
            stored = json.loads((root / "results_full" / str(d) / "subsets" / f"shap_topk_r{r}_f{f}.json").read_text())
            if stored.get("seed") is not None and int(stored["seed"]) != int(seed):
                raise RuntimeError(f"{d} r{r} f{f}: split seed {seed} != stored seed {stored['seed']}")
            s = np.nan_to_num(np.asarray(MeanAbsShap(n_jobs=n_jobs).scores(X, y, seed), float), nan=-np.inf)
            checks = {}
            for lab in ("shap_topk", "shap_topk@eq"):
                p = root / "results_full" / str(d) / "subsets" / f"{lab}_r{r}_f{f}.json"
                if p.exists():
                    u = json.loads(p.read_text())["union"]
                    checks[lab] = top(s, len(u)) == sorted(u)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, scores=s, names=np.array(names, dtype=object), seed=seed)
            secs = time.perf_counter() - t0
            log.write(json.dumps(dict(dataset=d, r=r, f=f, p=len(names), secs=round(secs, 1), **checks)) + "\n")
            log.flush()
            print(f"{d} r{r} f{f} p={len(names)} {secs:.1f}s match={checks}", flush=True)
        cache.pop(d, None)
    print("score done", flush=True)


def nogueira(Z):
    M, dd = Z.shape
    kbar = Z.sum(1).mean()
    if kbar <= 0 or kbar >= dd:
        return np.nan
    ph = Z.mean(0)
    return 1 - (M / (M - 1) * ph * (1 - ph)).mean() / ((kbar / dd) * (1 - kbar / dd))


def jacc(sets):
    v = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if (a | b)]
    return float(np.mean(v)) if v else np.nan


def md(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:   # tabulate not installed
        return "```\n" + df.to_string(index=index) + "\n```"


def cmd_analyze(root, out):
    out.mkdir(parents=True, exist_ok=True)
    names_tab = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)
    sc_root = root / "results_fixedk"
    rows, krows, match = [], [], []
    for d in datasets(root):
        files = [sc_root / str(d) / f"shap_scores_r{r}_f{f}.npz" for r, f in FOLDS]
        if not all(p.exists() for p in files):
            print(f"skip {d}: scores incomplete", flush=True)
            continue
        Z = [np.load(p, allow_pickle=True) for p in files]
        nm = [list(z["names"]) for z in Z]
        sc = [z["scores"] for z in Z]
        uni = sorted(set().union(*nm))
        pos = {n: i for i, n in enumerate(uni)}
        sub = root / "results_full" / str(d) / "subsets"

        def stored(lab):
            fs = [sub / f"{lab}_r{r}_f{f}.json" for r, f in FOLDS]
            return [json.loads(p.read_text())["union"] for p in fs] if all(p.exists() for p in fs) else None

        S = {lab: stored(lab) for lab in ("cs_svf_global", "shap_topk", "shap_topk@eq")}
        for i in range(10):
            for lab in ("shap_topk", "shap_topk@eq"):
                if S[lab] is not None:
                    match.append(dict(dataset=names_tab[d], fold=i, label=lab,
                                      match=top(sc[i], len(S[lab][i])) == sorted(S[lab][i])))
        k_own = int(np.ceil(np.median([len(u) for u in S["shap_topk"]]) - 1e-9))
        k_cs = int(np.ceil(np.median([len(u) for u in S["cs_svf_global"]]) - 1e-9)) if S["cs_svf_global"] else None
        krows.append(dict(dataset=names_tab[d], d=len(uni), k_own_min=min(len(u) for u in S["shap_topk"]),
                          k_own_max=max(len(u) for u in S["shap_topk"]), k_fix_own=k_own, k_fix_cs=k_cs))
        sets_by = {lab: [{nm[i][j] for j in S[lab][i]} for i in range(10)] for lab in S if S[lab] is not None}
        sets_by["shap_topk_fixk_own"] = [{nm[i][j] for j in top(sc[i], min(k_own, len(nm[i])))} for i in range(10)]
        if k_cs:
            sets_by["shap_topk_fixk_cs"] = [{nm[i][j] for j in top(sc[i], min(k_cs, len(nm[i])))} for i in range(10)]
        for lab, sets in sets_by.items():
            M = np.zeros((10, len(uni)), int)
            for i, s in enumerate(sets):
                M[i, [pos[n] for n in s]] = 1
            rows.append(dict(dataset=names_tab[d], sel=lab, mean_k=M.sum(1).mean(), nogueira=nogueira(M), jaccard=jacc(sets)))
    R = pd.DataFrame(rows)
    R.to_csv(out / "fixedk_stability_per_dataset.csv", index=False)
    K = pd.DataFrame(krows)
    K.to_csv(out / "fixedk_sizes.csv", index=False)
    Mt = pd.DataFrame(match)
    Mt.to_csv(out / "fixedk_reproducibility.csv", index=False)
    W = R.pivot(index="dataset", columns="sel", values="nogueira")
    WJ = R.pivot(index="dataset", columns="sel", values="jaccard")
    order = [c for c in ["cs_svf_global", "shap_topk", "shap_topk@eq", "shap_topk_fixk_own", "shap_topk_fixk_cs"] if c in W]
    L = ["# Fixed-k stability check for SHAP top-k (D-024)", "",
         "*Evaluation only. Rankings recomputed with the benchmark surrogate and stored fold seeds. Raw "
         "Wilcoxon p-values, descriptive. The decision rule was written in the script before any score was computed.*", "",
         f"Reproducibility: {int(Mt.match.sum())} of {len(Mt)} stored shap_topk / shap_topk@eq fold subsets are "
         "reproduced exactly by the recomputed ranking.", "",
         "| Selector | Nogueira median | Jaccard median | Datasets defined |", "|---|---|---|---|"]
    for c in order:
        L.append(f"| {c} | {W[c].median():.3f} | {WJ[c].median():.3f} | {W[c].notna().sum()} |")
    L.append("")

    def paired(a, b, frame):
        p = frame[[a, b]].dropna()
        x = (p[a] - p[b]).to_numpy()
        nz = x[np.abs(x) > 1e-12]
        pv = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
        return len(p), float(np.median(x)) if len(x) else np.nan, int((x > 1e-12).sum()), int((x < -1e-12).sum()), pv

    for frame, metric in ((W, "Nogueira"), (WJ, "Jaccard")):
        for a, b in [("shap_topk_fixk_own", "shap_topk"), ("cs_svf_global", "shap_topk"),
                     ("cs_svf_global", "shap_topk_fixk_own"), ("cs_svf_global", "shap_topk_fixk_cs"),
                     ("shap_topk_fixk_cs", "shap_topk@eq")]:
            if a in frame and b in frame:
                n, med, up, dn, pv = paired(a, b, frame)
                L.append(f"- {metric}, {a} minus {b}: n {n}; paired median {med:+.3f}; higher/lower {up}/{dn}; raw p {pv:.3g}")
    L.append("")
    both = W[["shap_topk_fixk_own", "shap_topk", "cs_svf_global"]].dropna()
    gain = float(np.median(both.shap_topk_fixk_own - both.shap_topk))
    gap = float(np.median(both.cs_svf_global - both.shap_topk))
    verdict = "SUPPORTED" if gap > 0 and gain >= 0.5 * gap else "NOT ESTABLISHED"
    L += [f"**Decision rule (n {len(both)} datasets):** fixing k raises SHAP top-k's Nogueira by a paired median "
          f"of {gain:+.3f}; the cs_svf_global minus own-size SHAP top-k gap on the same datasets is {gap:+.3f}. "
          f"Ratio {gain / gap if gap else float('nan'):.2f} (threshold 0.50): the k-variation mechanism is **{verdict}**.", "",
          "## Per-dataset Nogueira", "", md(W[order].round(3)), "",
          "## Fixed sizes", "", md(K, index=False)]
    (out / "fixedk_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "analyze"])
    ap.add_argument("root")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--datasets", type=int, nargs="*")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    setup(root)
    if a.cmd == "score":
        cmd_score(root, a.n_jobs, a.datasets)
    else:
        cmd_analyze(root, Path(a.out).resolve())
