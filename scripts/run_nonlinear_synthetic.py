"""Pre-registered non-linear synthetic design (C-029, D-013a; evaluation only).

A new generator lives in this script; cssvf/synthetic.py, the method and run.py are unchanged.

Grid: K in {3, 6, 10}, IR in {1, 10, 50, 200}, noise in {20, 200}, delta in {0.75, 1.0},
5 replicates = 240 cells; smallest class 20 samples, geometric priors (as the main design).
Seed: scripts/synthetic_seeds.cell_seed with generator "nonlinear" (audit fix, Nov 6, 2026;
before: the main-design rule plus 7,000,000).

Features. Per class k an own block of 4 features:
  L   linear:      N(0, 1), class-k rows shifted by +delta;
  Ia, Ib interaction pair: N(0, 1); for class-k rows with Ia * Ib < 0, Ib's sign is flipped,
      so sign(Ia * Ib) = +1 for class k (no marginal mean shift);
  V   variance:    N(0, 1), class-k rows scaled to SD 1 + delta (mean 0).
Shared block: 3 features, mutually correlated (rho 0.5), class mean shifts linspace(-delta, delta, K).
Decoys: per class one null feature 0.7 * z_L + sqrt(1 - 0.49) * e, with z_L that class's L
feature before its class shift. Decoys count as noise. Then n_noise N(0, 1) noise features.

Methods (all from fits on the same data):
  cs_svf_global, per_class_union          CS-SVF (contrast), q in {.01, .05, .20}
  raw_global, raw_per_class_union         the same with raw per-class TreeSHAP (C-023)
  <base>@q   anova, mrmr, shap_topk, gain, powershap, shap_select cut at |cs_svf_global(q)|
             (powershap ranked by impact, shap-select by t-value)
  <base> own boruta, powershap, shap_select, shap_topk (inner-CV size)
Every XGBoost model (CS-SVF surrogate, SHAP/gain baselines, Powershap, shap-select) uses the
device given by --device (D-015: cuda). The device is written to every row.

Pre-registered decision rule: claim an advantage over univariate filters only if CS-SVF's
smallest-class recall on I and on V exceeds ANOVA's at matched size by >= 0.05 in >= 2 of 3 q
values, with a paired Wilcoxon over cells at p < .05.

Usage:  python scripts/run_nonlinear_synthetic.py [--limit N] [--n-jobs 4] [--device cuda] [--out DIR]
Rows go to <out>/nonlinear_main.csv; finished cells are skipped.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cssvf.selectors.baselines as B  # noqa: E402
import cssvf.selectors.cs_svf as cs_svf_module  # noqa: E402
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig  # noqa: E402
from cssvf.selectors.registry import make_selector  # noqa: E402
from cssvf.synthetic import geometric_priors  # noqa: E402
from cssvf.thresholds import Q_GRID, global_subset, global_top, per_class_subsets  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402
from run_real_extra_baselines import PowerShapSelector, ShapSelectSelector, _frame  # noqa: E402

GRID = [dict(delta=d, K=K, ir=ir, n_noise=nn, rep=r) for d in (0.75, 1.0) for K in (3, 6, 10)
        for ir in (1, 10, 50, 200) for nn in (20, 200) for r in range(5)]
KEY = ["delta", "K", "ir", "n_noise", "rep"]
MIN_CLASS = 20


@dataclass
class Truth:
    L: dict
    I: dict
    V: dict
    shared: list
    decoys: list
    noise: list          # pure noise plus decoys


def make_nonlinear(K, ir, n_noise, delta, min_class=MIN_CLASS, seed=0):
    rng = np.random.default_rng(seed)
    pi = geometric_priors(K, ir)
    n = int(np.ceil(min_class / pi.min()))
    counts = np.maximum(np.round(pi * n).astype(int), min_class)
    y = np.repeat(np.arange(K), counts)
    n = len(y)
    cols, L, I, V = [], {}, {}, {}
    for k in range(K):
        base = len(cols)
        L[k], I[k], V[k] = base, [base + 1, base + 2], base + 3
        cols += [None] * 4
    shared = list(range(len(cols), len(cols) + 3))
    cols += [None] * 3
    decoys = list(range(len(cols), len(cols) + K))
    cols += [None] * K
    noise_idx = list(range(len(cols), len(cols) + n_noise))
    p = len(cols) + n_noise
    X = np.empty((n, p), dtype=np.float64)
    for k in range(K):
        rows = y == k
        zL = rng.standard_normal(n)
        X[:, decoys[k]] = 0.7 * zL + np.sqrt(1 - 0.49) * rng.standard_normal(n)
        X[:, L[k]] = zL + delta * rows
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        fix = rows & (a * b < 0)
        b[fix] = -b[fix]
        X[:, I[k][0]], X[:, I[k][1]] = a, b
        v = rng.standard_normal(n)
        v[rows] *= 1 + delta
        X[:, V[k]] = v
    C = np.full((3, 3), 0.5) + 0.5 * np.eye(3)
    X[:, shared] = rng.standard_normal((n, 3)) @ np.linalg.cholesky(C).T + np.linspace(-delta, delta, K)[y][:, None]
    X[:, noise_idx] = rng.standard_normal((n, n_noise))
    perm = rng.permutation(n)
    return X[perm].astype(np.float32), y[perm], Truth(L, I, V, shared, decoys, decoys + noise_idx)


def score(S: set, t: Truth, K: int) -> dict:
    s = K - 1                                            # smallest class
    own = {k: [t.L[k], *t.I[k], t.V[k]] for k in range(K)}
    return dict(
        min_L=float(t.L[s] in S), min_I=len(S & set(t.I[s])) / 2, min_V=float(t.V[s] in S),
        min_own=len(S & set(own[s])) / 4,
        mean_own=float(np.mean([len(S & set(own[k])) / 4 for k in range(K)])),
        shared_recall=len(S & set(t.shared)) / 3,
        n_noise_selected=len(S & set(t.noise)), n_decoys_selected=len(S & set(t.decoys)),
        n_selected=len(S))


def raw_attributions(phi):
    return np.transpose(phi, (0, 2, 1))


def patch_device(device):
    """Route the baselines' XGBoost surrogate through the requested device (this process only)."""
    def _surrogate(X, y, seed, n_jobs):
        helper = CSSVF(CSSVFConfig(n_jobs=n_jobs, gbdt_extra={"device": device}))
        helper.log_ = []
        return helper._fit_surrogate(X, y, int(y.max()) + 1, seed)
    B._surrogate = _surrogate


class DevicePowerShap(PowerShapSelector):
    def __init__(self, n_jobs, device):
        super().__init__(n_jobs)
        self.device = device

    def fit(self, X, y, seed):
        from powershap import PowerShap
        from xgboost import XGBClassifier
        cfg = CSSVFConfig(n_jobs=self.n_jobs)
        model = XGBClassifier(objective="multi:softprob", max_depth=cfg.max_depth, n_estimators=cfg.n_estimators,
                              learning_rate=cfg.learning_rate, tree_method="hist", n_jobs=self.n_jobs,
                              random_state=int(seed), early_stopping_rounds=cfg.early_stopping_rounds,
                              device=self.device)
        Xd = _frame(X)
        ps = PowerShap(model=model, stratify=True, show_progress=False, verbose=False)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ps.fit(Xd, np.asarray(y), verbose=False)
        mask = np.asarray(ps._get_support_mask(), dtype=bool)
        impact = ps._processed_shaps_df["impact"].reindex(Xd.columns).fillna(-np.inf).to_numpy()
        self.ranking_ = np.argsort(-impact, kind="stable")
        sel = np.flatnonzero(mask)
        self.selected_ = sorted(int(j) for j in sel) if sel.size else [int(self.ranking_[0])]
        return self


class DeviceShapSelect(ShapSelectSelector):
    def __init__(self, n_jobs, device):
        super().__init__(n_jobs)
        self.device = device

    def fit(self, X, y, seed):
        from shap_select import shap_select
        from sklearn.model_selection import train_test_split
        from xgboost import XGBClassifier
        from cssvf.selectors.cs_svf import balanced_weights
        y = np.asarray(y)
        K = len(np.unique(y))
        cfg = CSSVFConfig(n_jobs=self.n_jobs, gbdt_extra={"device": self.device})
        Xd = _frame(X)
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=int(seed) % (2**32 - 1))
        helper = CSSVF(cfg)
        helper.log_ = []
        _, n_trees = helper._fit_surrogate(Xd.iloc[tr].to_numpy(), y[tr], K, int(seed))
        model = XGBClassifier(objective="multi:softprob", max_depth=cfg.max_depth, n_estimators=n_trees,
                              learning_rate=cfg.learning_rate, tree_method="hist", n_jobs=self.n_jobs,
                              random_state=int(seed), device=self.device)
        model.fit(Xd.iloc[tr], y[tr], sample_weight=balanced_weights(y[tr], K), verbose=False)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            out = shap_select(model, Xd.iloc[va], pd.Series(y[va], index=Xd.index[va]),
                              feature_names=list(Xd.columns), task="multiclass", threshold=0.05)
        pos = {c: j for j, c in enumerate(Xd.columns)}
        self.ranking_ = np.array([pos[c] for c in out.sort_values("t-value", ascending=False)["feature name"]])
        sel = [pos[c] for c in out.loc[out["selected"] == 1, "feature name"]]
        self.selected_ = sorted(sel) if sel else [int(self.ranking_[0])]
        return self


# D-016 applied to C-029: shap-select runs in a child process with a 1 h budget per cell and is
# written as did_not_finish if it runs out. Two-strike stop per (K, n_noise) configuration: once
# shap-select has hit the budget on 2 cells of a configuration, its remaining cells there are
# written as did_not_finish without running (time = inf marks "not run").
BUDGET_S = 3600.0
STRIKES = 2


def _child_shap_select(X, y, seed, n_jobs, device, conn):
    try:
        sel = DeviceShapSelect(n_jobs, device).fit(X, y, seed)
        conn.send(("ok", sel.global_subset(), sel.ranking_.tolist()))
    except Exception as e:
        conn.send(("error", f"{type(e).__name__}: {e}", None))
    conn.close()


def budgeted_shap_select(X, y, seed, n_jobs, device):
    """Returns (status, selected, ranking, seconds); status in ok / did_not_finish."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    t0 = time.perf_counter()
    proc = ctx.Process(target=_child_shap_select, args=(X, y, seed, n_jobs, device, child), daemon=True)
    proc.start()
    child.close()
    if not parent.poll(BUDGET_S):
        proc.kill()
        proc.join()
        return "did_not_finish", None, None, time.perf_counter() - t0
    status, sel, ranking = parent.recv()
    proc.join()
    if status != "ok":
        raise RuntimeError(sel)
    return "ok", sel, np.asarray(ranking), time.perf_counter() - t0


def strikes_so_far(out: Path) -> dict:
    """{(K, n_noise): number of cells where shap-select hit the budget}, from rows already written."""
    if not out.exists():
        return {}
    r = pd.read_csv(out)
    if "status" not in r.columns:
        return {}
    hit = r[(r.method == "shap_select") & (r.size_rule == "own") & (r.status == "did_not_finish")
            & np.isfinite(r.get("time_shap_select_s", pd.Series(np.nan, index=r.index)))]
    return hit.drop_duplicates(KEY).groupby(["K", "n_noise"]).size().to_dict()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cells", nargs="*", type=int, default=None, help="indices into the grid (smoke tests)")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    ap.add_argument("--budget-s", type=float, default=BUDGET_S, help="shap-select budget per cell (3600)")
    args = ap.parse_args()
    globals()["BUDGET_S"] = args.budget_s
    out = Path(args.out) / "nonlinear_main.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].drop_duplicates().itertuples(index=False)))
    cells = [GRID[i] for i in args.cells] if args.cells is not None else GRID
    cells = [c for c in cells if tuple(c[k] for k in KEY) not in done]
    if args.limit:
        cells = cells[: args.limit]
    patch_device(args.device)
    print(f"{len(cells)} cells to run, {len(done)} already done; device {args.device}", flush=True)
    orig_contrast = cs_svf_module.contrast_attributions
    for c in cells:
        K = c["K"]
        seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"], generator="nonlinear")
        X, y, t = make_nonlinear(K, c["ir"], c["n_noise"], c["delta"], seed=seed)
        w = np.full(K, 1.0 / K)
        rows, timing = [], {}
        base = {**c, "design": "nonlinear", "seed": seed, "n": len(y), "p": X.shape[1], "device": args.device}

        def add(method, size_rule, q, S, status="ok"):
            vals = score(set(S), t, K) if status == "ok" else {}
            rows.append({**base, "method": method, "size_rule": size_rule, "q": q, "status": status, **vals})

        fits = {}
        for transform, fn in (("contrast", orig_contrast), ("raw", raw_attributions)):
            cs_svf_module.contrast_attributions = fn
            t0 = time.perf_counter()
            fits[transform] = CSSVF(CSSVFConfig(n_jobs=args.n_jobs, gbdt_extra={"device": args.device})).fit(X, y, seed=seed)
            timing[f"cs_svf_{transform}"] = time.perf_counter() - t0
        cs_svf_module.contrast_attributions = orig_contrast
        sizes = {}
        for q in Q_GRID:
            for transform, prefix in (("contrast", "cs_svf"), ("raw", "raw")):
                f = fits[transform]
                G = global_subset(f, w, q)
                U = set().union(*map(set, per_class_subsets(f, q).values()))
                add(f"{prefix}_global", "own", q, G)
                add(f"{prefix}_per_class_union", "own", q, U)
                if transform == "contrast":
                    sizes[q] = len(G)
                    add("cs_svf_global_matched_U", "@U", q, global_top(f, w, len(U)))
        for name in ("anova", "mrmr", "shap_topk", "gain"):
            t0 = time.perf_counter()
            sel = make_selector(name, n_jobs=args.n_jobs).fit(X, y, seed=seed)
            timing[name] = time.perf_counter() - t0
            for q in Q_GRID:
                add(name, "@global", q, sel.subset_for_k(sizes[q]))
            if name == "shap_topk":
                add(name, "own", np.nan, sel.global_subset())
        t0 = time.perf_counter()
        sel = DevicePowerShap(args.n_jobs, args.device).fit(X, y, seed)
        timing["powershap"] = time.perf_counter() - t0
        add("powershap", "own", np.nan, sel.global_subset())
        for q in Q_GRID:
            add("powershap", "@global", q, sel.ranking_[: sizes[q]].tolist())
        if strikes_so_far(out).get((K, c["n_noise"]), 0) >= STRIKES:
            status, chosen, ranking, secs = "did_not_finish", None, None, float("inf")
        else:
            status, chosen, ranking, secs = budgeted_shap_select(X, y, seed, args.n_jobs, args.device)
        timing["shap_select"] = secs
        add("shap_select", "own", np.nan, chosen or [], status)
        for q in Q_GRID:
            add("shap_select", "@global", q, ranking[: sizes[q]].tolist() if status == "ok" else [], status)
        t0 = time.perf_counter()
        sel = make_selector("boruta", n_jobs=args.n_jobs).fit(X, y, seed=seed)
        timing["boruta"] = time.perf_counter() - t0
        add("boruta", "own", np.nan, sel.global_subset())
        df = pd.DataFrame(rows)
        for k, v in timing.items():
            df[f"time_{k}_s"] = round(v, 2)
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{c} " + " ".join(f"{k}={v:.0f}s" for k, v in timing.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
