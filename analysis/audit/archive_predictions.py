"""Audit item 7 (Nov 6, 2026): archive per-instance predictions and probabilities, evaluation only.

run.py scores every fold in memory and stores only the metrics. This script rebuilds each fold
exactly as run.py does (same split, cap, preprocessing, classifier, seed), reuses the subset
stored in each benchmark row (selected_union_json / selected_per_class_json; nothing is
re-selected), refits the classifier, and writes the test-row predictions and class
probabilities. It then recomputes the metrics with cssvf.metrics.evaluate and compares them with
the stored row, so the archive is checked against the published numbers. It also checks that the
row's subset equals the cached subset file (results_full/<id>/subsets/<label>_r<r>_f<f>.json).

cssvf/, run.py and results_full/ are only read.

Usage (repo root first):
    python analysis/audit/archive_predictions.py <repo> [--out results_audit/predictions]
           [--datasets 39 181] [--n-jobs 4]
Output (git-ignored results_audit/):
    predictions/<id>/r<r>_f<f>.parquet   one row per (test row, selector, classifier, mode):
        dataset_id, repeat, fold, selector, classifier, mode, row (index into the cleaned data),
        y_true, y_pred, p_0 .. p_{K-1} (float32)
    predictions/<id>/check_r<r>_f<f>.csv per benchmark row: max |recomputed - stored| over the
        metrics, subset_matches_cache, status
    predictions/<id>/provenance.json     hashes of the raw data, split file and code, versions
A finished dataset-fold file is skipped on a rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["macro_f1", "balanced_acc", "minority_recall", "mcc", "auc_ovo_macro",
           "auprc_ovr_macro", "log_loss", "ece"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--datasets", nargs="*", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--selectors", nargs="*", default=None,
                    help="redo only these selector labels inside existing fold files; their old rows and checks are replaced (Nov 16, 2026: E18 Powershap rows)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root))
    from cssvf.classifiers import fit_predict_mode_e, fit_predict_single
    from cssvf.datasets import BENCHMARK, cap_training_rows, clean, load_raw, make_preprocessor
    from cssvf.metrics import evaluate
    from cssvf.splits import N_FOLDS, N_REPEATS, load_split

    res = Path(args.results_dir) if args.results_dir else root / "results_full"
    out_root = Path(args.out) if args.out else root / "results_audit" / "predictions"
    specs = [s for s in BENCHMARK if args.datasets is None or s.openml_id in args.datasets]
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        head = "unknown"

    for spec in specs:
        did = spec.openml_id
        ddir = res / str(did)
        odir = out_root / str(did)
        odir.mkdir(parents=True, exist_ok=True)
        files = sorted(ddir.glob("*__*.csv"))
        R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        X_raw, y_raw, info = load_raw(did, str(root / "openml_cache"))
        X_df, y, report = clean(X_raw, y_raw, spec)
        K = report["K"]
        raw_dir = root / "openml_cache" / "org" / "openml" / "www" / "datasets" / str(did)
        prov = dict(dataset_id=did, name=spec.name, openml_version=info.get("version"),
                    raw_files={p.name: sha256(p) for p in sorted(raw_dir.glob("dataset_*.pq"))},
                    split_file_sha256=sha256(root / "splits" / f"{did}.json"),
                    cleaned_shape=list(X_df.shape), K=K, git_head=head,
                    code_sha256={p: sha256(root / p) for p in ["run.py", "cssvf/classifiers.py",
                                 "cssvf/datasets.py", "cssvf/metrics.py",
                                 "analysis/audit/archive_predictions.py"]},
                    python=platform.python_version(),
                    packages={m: __import__(m).__version__ for m in ["numpy", "pandas", "sklearn", "xgboost", "scipy"]},
                    result_files={f.name: sha256(f) for f in files})
        (odir / "provenance.json").write_text(json.dumps(prov, indent=1))
        for r in range(N_REPEATS):
            for f in range(N_FOLDS):
                pq = odir / f"r{r}_f{f}.parquet"
                if pq.exists() and not args.selectors:
                    continue
                t0 = time.perf_counter()
                split = load_split(did, r, f, str(root / "splits"))
                seed = split["seed"]
                tr, te = np.asarray(split["train"]), np.asarray(split["test"])
                if spec.capped:
                    tr = cap_training_rows(tr, y, seed)
                pre = make_preprocessor(X_df)
                X_tr = pre.fit_transform(X_df.iloc[tr]).astype(np.float32)
                X_te = pre.transform(X_df.iloc[te]).astype(np.float32)
                y_tr, y_te = y[tr], y[te]
                counts = np.bincount(y_tr, minlength=K)
                parts, checks = [], []
                rows = R[(R["repeat"] == r) & (R["fold"] == f)]
                if args.selectors:
                    rows = rows[rows.selector.isin(args.selectors)]
                for _, row in rows.iterrows():
                    rec = dict(dataset_id=did, repeat=r, fold=f, selector=row["selector"],
                               classifier=row["classifier"], mode=row["mode"], status=row["status"])
                    if row["status"] != "ok":
                        checks.append({**rec, "check": "skipped_not_ok"})
                        continue
                    union = json.loads(row["selected_union_json"])
                    pcj = row.get("selected_per_class_json")
                    per = ({int(k): v for k, v in json.loads(pcj).items()}
                           if isinstance(pcj, str) and pcj.strip() else None)
                    cache = ddir / "subsets" / f"{row['selector']}_r{r}_f{f}.json"
                    if cache.exists():
                        s = json.loads(cache.read_text())
                        cper = ({int(k): v for k, v in s["per_class"].items()} if s.get("per_class") else None)
                        rec["subset_matches_cache"] = bool(s["union"] == union and (per is None or cper == per))
                    else:
                        rec["subset_matches_cache"] = "no_cache_file"
                    if int(row["seed"]) != int(seed):
                        rec["seed_mismatch"] = True
                    if row["mode"] == "E":
                        proba, _, _ = fit_predict_mode_e(row["classifier"], X_tr, y_tr, X_te, per, K, seed, args.n_jobs)
                    else:
                        proba, _, _ = fit_predict_single(row["classifier"], X_tr, y_tr, X_te, union, K, seed, args.n_jobs)
                    m = evaluate(y_te, proba, counts)
                    diffs = {k: abs(m[k] - row[k]) for k in METRICS
                             if not (np.isnan(m[k]) and pd.isna(row[k]))}
                    rec["max_abs_diff"] = max(diffs.values()) if diffs else 0.0
                    rec["worst_metric"] = max(diffs, key=diffs.get) if diffs else ""
                    rec["macro_f1_recomputed"] = m["macro_f1"]
                    rec["macro_f1_stored"] = row["macro_f1"]
                    checks.append(rec)
                    P = pd.DataFrame(proba.astype(np.float32), columns=[f"p_{k}" for k in range(K)])
                    P.insert(0, "y_pred", proba.argmax(1).astype(np.int16))
                    P.insert(0, "y_true", y_te.astype(np.int16))
                    P.insert(0, "row", te.astype(np.int32))
                    for k, v in [("mode", row["mode"]), ("classifier", row["classifier"]),
                                 ("selector", row["selector"]), ("fold", f), ("repeat", r), ("dataset_id", did)]:
                        P.insert(0, k, v)
                    parts.append(P)
                C = pd.DataFrame(checks)
                ck = odir / f"check_r{r}_f{f}.csv"
                if args.selectors:
                    if pq.exists():
                        old = pd.read_parquet(pq)
                        parts = [old[~old.selector.isin(args.selectors)]] + parts
                    if ck.exists():
                        oc = pd.read_csv(ck)
                        C = pd.concat([oc[~oc.selector.isin(args.selectors)], C], ignore_index=True)
                if parts:
                    pd.concat(parts, ignore_index=True).to_parquet(pq, index=False)
                C.to_csv(ck, index=False)
                worst = C["max_abs_diff"].max() if "max_abs_diff" in C else float("nan")
                print(f"{spec.name} r{r} f{f}: {len(parts)} fits, max |diff| {worst:.2e}, "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        print(f"{spec.name} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
