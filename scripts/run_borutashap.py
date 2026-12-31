"""BorutaShap comparison (added in December 2026; protocol fixed on 2026-12-26, before the run
started on 2026-12-28). Evaluation only: no change to CS-SVF or to any stored result.

Selection runs in the separate BorutaShap environment (borutashap_worker.py); splits, cap, preprocessing, seeds,
classifiers and the row schema are run.py's own, in the main environment.

  --part real       all 22 datasets, one arm (--arm borutashap | borutashap_rf)
  --part synthetic  the 360-cell main design, arm borutashap
  --part borutapy   agreement check: BorutaPy vs our stored Boruta subset, fold 0:0 of every dataset,
                    next to our Boruta rerun with another seed (the seed-to-seed noise level)

Budget: one hour per selection. A longer one is killed and recorded as did_not_finish; if folds 0:0 and 0:1 of a
dataset both run out, its other folds are recorded as did_not_finish without running (the Shap-select rule, D-016).
Everything goes to results_borutashap_2026_12_28/, so final_analysis_v2.py does not pick it up. Finished folds,
datasets and cells are skipped, so a stopped run resumes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run  # noqa: E402
from cssvf.selectors.base import Selector  # noqa: E402

WORKER = Path(__file__).resolve().parent / "borutashap_worker.py"
ARMS = ("borutashap", "borutashap_rf")
FINAL = ("ok", "did_not_finish")
# Small to large by clean n x encoded p, as in run_pooled_shadow_real.py.
DATASETS = [40682, 39, 181, 40691, 2, 35, 30, 40498, 1466, 5, 40707, 1475, 182, 40685, 6, 1515, 40670, 1476,
            1106, 40672, 1113, 1596]
OPT = {}      # python, budget_s


def worker(arm, X, y, seed, n_jobs) -> dict:
    """One selection in the BorutaShap environment; status ok, timeout or error."""
    with tempfile.TemporaryDirectory(prefix="bshap_") as t:
        src, dst = Path(t) / "in.npz", Path(t) / "out.json"
        np.savez(src, X=np.asarray(X, dtype=np.float32), y=np.asarray(y), seed=int(seed), n_jobs=int(n_jobs))
        t0 = time.perf_counter()
        try:
            p = subprocess.run([OPT["python"], "-W", "ignore", str(WORKER), str(src), str(dst), arm],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=OPT["budget_s"])
        except subprocess.TimeoutExpired:
            return dict(status="timeout", union=[0], selection_time_s=max(time.perf_counter() - t0, OPT["budget_s"] + 1))
        if not dst.exists():
            return dict(status="error", message=f"worker exit {p.returncode}: {p.stderr.decode(errors='replace')[-2000:]}")
        r = json.loads(dst.read_text())
        if r["status"] == "error":
            r["message"] += "\n" + p.stderr.decode(errors="replace")[-2000:]
        return r


class External(Selector):
    """Placeholder: run.py only asks it for the result modes ('global')."""

    def __init__(self, name):
        self.name = name


_orig_make_selector = run.make_selector


def make_selector(name, n_jobs=-1, k_override=None):
    return External(name) if name in ARMS else _orig_make_selector(name, n_jobs=n_jobs, k_override=k_override)


def _timed_out(cache: Path, arm: str) -> bool:
    fs = [cache.parent / f"{arm}_r0_f{f}.json" for f in (0, 1)]
    return all(f.exists() and json.loads(f.read_text()).get("status") == "timeout" for f in fs)


def selection(selector_name, X_tr, y_tr, seed, cache, n_jobs, k_override=None):
    if cache.exists():
        s = json.loads(cache.read_text())
        return s["union"], None, s["selection_time_s"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    if _timed_out(cache, selector_name):
        r = dict(status="not_run_after_budget", union=[0], selection_time_s=float("inf"))
    else:
        r = worker(selector_name, X_tr, y_tr, seed, n_jobs)
        if r["status"] == "error":
            raise RuntimeError(r["message"])
    print(f"  {selector_name} {cache.stem}: {r['status']} {r['selection_time_s']:.0f}s "
          f"|S|={len(r['union'])} of {X_tr.shape[1]} fallback={r.get('fallback')} tentative={r.get('n_tentative')}", flush=True)
    cache.write_text(json.dumps({**r, "per_class": None, "seed": seed}))
    return r["union"], None, r["selection_time_s"]


def complete(results_dir: Path, d: int, arm: str) -> bool:
    for c in run.CLASSIFIERS:
        f = results_dir / str(d) / f"{arm}__{c}.csv"
        if not f.exists():
            return False
        r = pd.read_csv(f)
        if r[r.status.isin(FINAL)][["repeat", "fold"]].drop_duplicates().shape[0] < run.N_FOLDS * run.N_REPEATS:
            return False
    return True


def part_real(args, out: Path) -> int:
    run.make_selector, run.selection = make_selector, selection
    failed = 0
    for d in args.datasets:
        if args.folds is None and complete(out, d, args.arm):
            print(f"skip {d} {args.arm} (complete)", flush=True)
            continue
        sys.argv = ["run.py", "--dataset", str(d), "--selector", args.arm, "--n-jobs", str(args.n_jobs),
                    "--results-dir", str(out), "--budget-hours", str(OPT["budget_s"] / 3600)]
        sys.argv += ["--folds", *args.folds] if args.folds else []
        t0 = time.perf_counter()
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] begin {d} {args.arm}", flush=True)
        try:
            rc = run.main()
        except Exception:      # keep going; the call can be rerun
            traceback.print_exc()
            rc = 1
        failed += bool(rc) or (args.folds is None and not complete(out, d, args.arm))
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] end {d} {args.arm} exit {rc} {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"real {args.arm}: {failed} dataset(s) with errors", flush=True)
    return int(failed > 0)


def part_synthetic(args, out: Path) -> int:
    from cssvf.synthetic import GRID_MIN_CLASS, grid_cells, make_class_specific
    from run_ablations import ABLATION_NOISE, block_scores
    from run_synthetic import KEY
    from synthetic_seeds import cell_seed
    path = out / "synthetic" / "borutashap_main.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = set(map(tuple, pd.read_csv(path)[KEY].drop_duplicates().itertuples(index=False)))
    cells = [c for c in grid_cells(False) if c["n_noise"] in ABLATION_NOISE and tuple(c[k] for k in KEY) not in done]
    cells = cells[: args.limit] if args.limit else cells
    print(f"{len(cells)} cells to run, {len(done)} already done", flush=True)
    failed = 0
    for c in cells:
        K = c["K"]
        seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"])
        X, y, truth = make_class_specific(K, c["ir"], c["n_noise"], delta=c["delta"], min_class=GRID_MIN_CLASS,
                                          sign_flip_class=None, seed=seed)
        r = worker("borutashap", X, y, seed, args.n_jobs)
        if r["status"] == "error":
            failed += 1
            print(f"{c} ERROR {r['message']}", flush=True)
            continue
        row = {**c, "design": "main", "seed": seed, "selector": "borutashap", "status": r["status"],
               "fit_time_s": round(r["selection_time_s"], 1), "fallback": r.get("fallback")}
        if r["status"] == "ok":
            row.update(selected_json=json.dumps(r["union"]), **block_scores(set(r["union"]), truth, K))
        rows = pd.DataFrame([row])
        if path.exists():
            rows = pd.concat([pd.read_csv(path), rows], ignore_index=True)
        tmp = path.with_suffix(".tmp")
        rows.to_csv(tmp, index=False)
        tmp.replace(path)
        print(f"{c} {r['status']} {r['selection_time_s']:.0f}s |S|={len(r['union'])}", flush=True)
    print(f"synthetic: {failed} cell(s) with errors", flush=True)
    return int(failed > 0)


def part_borutapy(args, out: Path) -> int:
    from cssvf.datasets import BY_ID, cap_training_rows, clean, load_raw, make_preprocessor
    from cssvf.selectors.baselines import Boruta
    from cssvf.splits import load_split
    failed = 0
    for d in args.datasets:
        dst = out / "borutapy_check" / f"{d}.json"
        if dst.exists():
            continue
        ref = Path(args.boruta_dir) / str(d) / "subsets" / "boruta_r0_f0.json"
        try:
            stored = json.loads(ref.read_text())["union"]
            spec = BY_ID[d]
            X_raw, y_raw, _ = load_raw(d, str(ROOT / "openml_cache"))
            X_df, y, _ = clean(X_raw, y_raw, spec)
            split = load_split(d, 0, 0, ROOT / "splits")
            tr = np.asarray(split["train"])
            tr = cap_training_rows(tr, y, split["seed"]) if spec.capped else tr
            X = make_preprocessor(X_df).fit_transform(X_df.iloc[tr]).astype(np.float32)
            r = worker("borutapy", X, y[tr], split["seed"], args.n_jobs)
            if r["status"] == "error":
                raise RuntimeError(r["message"])
            rec = dict(dataset_id=d, p=X.shape[1], stored=stored, borutapy=r)
            if r["status"] == "ok":
                b = Boruta(n_jobs=args.n_jobs).fit(X, y[tr], split["seed"] + 1)
                rec["ours_other_seed"] = sorted(int(j) for j in b.global_subset())
        except Exception:
            failed += 1
            print(f"borutapy {d} ERROR", flush=True)
            traceback.print_exc()
            continue
        jac = lambda a, b: len(set(a) & set(b)) / len(set(a) | set(b))     # noqa: E731
        if r["status"] == "ok":
            rec["jaccard_borutapy_vs_stored"] = jac(r["union"], stored)
            rec["jaccard_other_seed_vs_stored"] = jac(rec["ours_other_seed"], stored)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(rec))
        print(f"borutapy {d} {r['status']} {r['selection_time_s']:.0f}s vs stored "
              f"{rec.get('jaccard_borutapy_vs_stored')}, own other seed {rec.get('jaccard_other_seed_vs_stored')}", flush=True)
    return int(failed > 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("real", "synthetic", "borutapy"), required=True)
    ap.add_argument("--arm", choices=ARMS, default="borutashap")
    ap.add_argument("--python", required=True, help="python of the BorutaShap environment")
    ap.add_argument("--datasets", nargs="*", type=int, default=DATASETS)
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--budget-s", type=float, default=3600.0)
    ap.add_argument("--results-dir", default=str(ROOT / "results_borutashap_2026_12_28"))
    ap.add_argument("--boruta-dir", default=str(ROOT / "results_full"), help="stored Boruta subsets")
    args = ap.parse_args()
    OPT.update(python=args.python, budget_s=args.budget_s)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {"real": part_real, "synthetic": part_synthetic, "borutapy": part_borutapy}[args.part](args, out)


if __name__ == "__main__":
    sys.exit(main())
