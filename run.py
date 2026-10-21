"""Run one selector on one dataset over the fixed outer folds.

Usage:
    python run.py --dataset 181 --selector cs_svf
    python run.py --dataset 181 --selector cs_svf --classifiers xgb rf --folds 0:0 0:1

For every fold: cap (if the dataset is capped), fit preprocessing on the
training fold, fit the selector once, then train and score every classifier
in every mode the selector supports. Rows go to
results/{dataset_id}/{selector}__{classifier}.csv (one row per repeat, fold
and mode); selected subsets go to results/{dataset_id}/subsets/ and are
reused on a rerun so a subset is never recomputed for a different classifier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cssvf.classifiers import CLASSIFIERS, fit_predict_mode_e, fit_predict_single  # noqa: E402
from cssvf.datasets import BY_ID, cap_training_rows, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.metrics import evaluate  # noqa: E402
from cssvf.schema import COLUMNS  # noqa: E402
from cssvf.selectors.baselines import ClassRankingSelector  # noqa: E402
from cssvf.selectors.cs_svf import CSSVF  # noqa: E402
from cssvf.selectors.registry import CSSVFGlobal, make_selector  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402


def package_versions_hash() -> str:
    import importlib.metadata as md

    names = ["numpy", "scipy", "scikit-learn", "xgboost", "lightgbm", "shap", "openml", "pandas"]
    vers = []
    for n in names:
        try:
            vers.append(f"{n}=={md.version(n)}")
        except md.PackageNotFoundError:
            vers.append(f"{n}==missing")
    vers.append(f"python=={platform.python_version()}")
    return hashlib.sha256(";".join(vers).encode()).hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "nogit"


def result_modes(selector_name: str) -> list[str]:
    """Modes a successful fold writes. Error rows use the same ones, so a rerun
    replaces them under the (repeat, fold, mode) key."""
    sel = make_selector(selector_name, n_jobs=1)
    per_class = isinstance(sel, (CSSVF, ClassRankingSelector)) and not isinstance(sel, CSSVFGlobal)
    return ["U", "E"] if per_class else ["global"]


def selection(selector_name, X_tr, y_tr, seed, cache: Path, n_jobs, k_override=None):
    """Fit the selector, or reuse a stored subset for this fold."""
    if cache.exists():
        s = json.loads(cache.read_text())
        per = {int(k): v for k, v in s["per_class"].items()} if s["per_class"] is not None else None
        return s["union"], per, s["selection_time_s"]
    sel = make_selector(selector_name, n_jobs=n_jobs, k_override=k_override)
    t0 = time.perf_counter()
    sel.fit(X_tr, y_tr, seed=seed)
    secs = time.perf_counter() - t0
    union, per = sel.global_subset(), sel.class_subsets()
    record = {"union": union, "per_class": per, "selection_time_s": secs, "seed": seed}
    if hasattr(sel, "fallback_"):
        fb = sel.fallback_   # one flag per class (CS-SVF) or a single flag (Boruta)
        record["fallback"] = [bool(v) for v in fb] if np.iterable(fb) else bool(fb)
        record["log"] = getattr(sel, "log_", [])
    for attr in ("k_", "f_", "n_iter_"):
        if hasattr(sel, attr):
            v = getattr(sel, attr)
            record[attr.rstrip("_")] = None if v is None else float(v)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(record))
    return union, per, secs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=int, required=True)
    ap.add_argument("--selector", required=True)
    ap.add_argument("--classifiers", nargs="+", default=list(CLASSIFIERS))
    ap.add_argument("--folds", nargs="*", default=None, help="repeat:fold pairs; default all 10")
    ap.add_argument("--budget-hours", type=float, default=None,
                    help="selection longer than this is recorded as did_not_finish")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--k-from", default=None,
                    help="equal-size comparison: take k = |S*| of this selector in the same fold "
                         "(its subsets must already exist); results are labeled <selector>@eq")
    ap.add_argument("--cache-dir", default=str(ROOT / "openml_cache"))
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    spec = BY_ID[args.dataset]
    X_raw, y_raw, _ = load_raw(spec.openml_id, args.cache_dir)
    X_df, y, report = clean(X_raw, y_raw, spec)
    K = report["K"]
    folds = ([tuple(map(int, f.split(":"))) for f in args.folds] if args.folds
             else [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)])

    out_dir = Path(args.results_dir) / str(spec.openml_id)
    label = f"{args.selector}@eq" if args.k_from else args.selector
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(package_versions_hash=package_versions_hash(), git_commit=git_commit(),
                hostname=socket.gethostname())
    rows = {c: [] for c in args.classifiers}

    for rep, fold in folds:
        split = load_split(spec.openml_id, rep, fold, args.splits_dir)
        seed = split["seed"]
        tr, te = np.asarray(split["train"]), np.asarray(split["test"])
        if spec.capped:
            tr = cap_training_rows(tr, y, seed)
        pre = make_preprocessor(X_df)
        X_tr = pre.fit_transform(X_df.iloc[tr]).astype(np.float32)
        X_te = pre.transform(X_df.iloc[te]).astype(np.float32)
        y_tr, y_te = y[tr], y[te]
        train_counts = np.bincount(y_tr, minlength=K)
        base = dict(dataset_id=spec.openml_id, repeat=rep, fold=fold, seed=seed, selector=label,
                    n_train=len(tr), n_test=len(te), p=X_tr.shape[1], K_after_filter=K,
                    ir_after_filter=round(report["imbalance_ratio"], 4), **meta)
        cache = out_dir / "subsets" / f"{label}_r{rep}_f{fold}.json"
        k_override = None
        if args.k_from:
            ref = out_dir / "subsets" / f"{args.k_from}_r{rep}_f{fold}.json"
            k_override = len(json.loads(ref.read_text())["union"])
        try:
            union, per, sel_secs = selection(args.selector, X_tr, y_tr, seed, cache, args.n_jobs,
                                             k_override)
        except Exception:
            traceback.print_exc()
            for c in args.classifiers:
                for mode in result_modes(args.selector):
                    rows[c].append({**base, "classifier": c, "mode": mode, "status": "error"})
            continue
        sel_info = dict(
            n_selected_union=len(union),
            mean_n_selected_per_class=float(np.mean([len(v) for v in per.values()])) if per else np.nan,
            selection_time_s=sel_secs,
            selected_union_json=json.dumps(union),
            selected_per_class_json=json.dumps(per) if per else "",
        )
        dnf = args.budget_hours is not None and sel_secs > 3600 * args.budget_hours
        modes = ["U", "E"] if per else ["global"]
        for c in args.classifiers:
            for mode in modes:
                row = {**base, **sel_info, "classifier": c, "mode": mode}
                if dnf:
                    rows[c].append({**row, "status": "did_not_finish"})
                    continue
                try:
                    if mode == "E":
                        proba, t_fit, t_pred = fit_predict_mode_e(c, X_tr, y_tr, X_te, per, K, seed, args.n_jobs)
                    else:
                        proba, t_fit, t_pred = fit_predict_single(c, X_tr, y_tr, X_te, union, K, seed, args.n_jobs)
                    row.update(train_time_s=t_fit, predict_time_s=t_pred,
                               **evaluate(y_te, proba, train_counts), status="ok")
                except Exception:
                    traceback.print_exc()
                    row["status"] = "error"
                rows[c].append(row)
                print(f"{spec.name} r{rep} f{fold} {label} {c} {mode}: "
                      f"{row.get('status')} macroF1={row.get('macro_f1', float('nan')):.4f} "
                      f"|S*|={len(union)}", flush=True)

    for c, rs in rows.items():
        path = out_dir / f"{label}__{c}.csv"
        new = pd.DataFrame(rs).reindex(columns=COLUMNS)
        if path.exists():
            old = pd.read_csv(path)
            key = ["repeat", "fold", "mode"]
            old = old.merge(new[key], on=key, how="left", indicator=True)
            old = old[old["_merge"] == "left_only"].drop(columns="_merge")
            new = pd.concat([old, new], ignore_index=True)
        new.sort_values(["repeat", "fold", "mode"]).to_csv(path, index=False)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
