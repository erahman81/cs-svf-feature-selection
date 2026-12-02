"""Pre-registered ablations A3, A4, A5, A7 and A8 (D-013; evaluation only).

The method code is not changed: AblationCSSVF below is a copy of CSSVF.fit with switches
that are all off by default, and with every switch off it reproduces CSSVF exactly
(checked by --check, against results/synthetic/ablation_main.csv).

  A3  fixed percentile cutoff instead of the shadow test: keep features whose equal-weight
      global relevance (signed mean contrast) is above the 75th percentile of the real
      features' scores (top 25%); 90th as a sensitivity. The rebuild plan defines no
      percentile for this ablation (the old cutoff percentile cp was dropped, K12), so 75
      and 90 follow the D-013 instruction.
  A4  attributions explained in-sample (on the half the surrogate was fitted on) instead of
      cross-fitted.
  A5  surrogate fitted without class-balancing weights.
  A7  one-at-a-time sensitivity: B in {5, 20}, N_E in {200, 1000}, alpha in {0.01, 0.10}.
  A8  random-forest surrogate (200 trees, class_weight balanced, as the benchmark's inner
      evaluator), TreeSHAP in probability space. Restricted by D-017 to the 115 delta .5 cells
      run before Oct 28, 2026 (see D017_A8_RESTRICTED).

Parts:
  --part synthetic-cpu   A3, A4, A5 on the main design (360 cells, ablation seeds), CPU
  --part synthetic-gpu   A7, A8 and a default reference arm on the main design; XGBoost on
                         --device (D-015 cuda; the RF surrogate stays on the CPU)
  --part pilot           A3 (75, 90), A4, A5 on the 5 pilot datasets through run.py's fold loop
                         (labels cs_svf_global_pct75, _pct90, _insample, _unbalanced), CPU
The synthetic parts score the cs_svf_global analogue (global equal-weight test at each q;
A3 has no q) and also the per-class union where the variant has one.

Usage:  python scripts/run_d013_ablations.py --part synthetic-cpu|synthetic-gpu|pilot [--limit N]
        python scripts/run_d013_ablations.py --check     (reproduction check on 2 cells)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binom, false_discovery_control
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import cssvf.selectors.cs_svf as M  # noqa: E402
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig, n_shadows, threshold_rank  # noqa: E402
from cssvf.selectors.registry import CSSVFGlobal  # noqa: E402
from cssvf.synthetic import GRID_MIN_CLASS, grid_cells, make_class_specific  # noqa: E402
from cssvf.thresholds import Q_GRID, global_subset, per_class_subsets  # noqa: E402
from synthetic_seeds import cell_seed  # noqa: E402
from run_ablations import ABLATION_NOISE, block_scores  # noqa: E402
from run_synthetic import KEY  # noqa: E402

PILOT = [35, 181, 30, 40707, 1106]


class AblationCSSVF(CSSVF):
    """CSSVF.fit with ablation switches (all off = the frozen method)."""

    def __init__(self, config=None, in_sample=False, balanced=True, surrogate="xgb"):
        super().__init__(config)
        self.in_sample, self.balanced, self.surrogate = in_sample, balanced, surrogate

    def _weights(self, y, K):
        return M.balanced_weights(y, K) if self.balanced else np.ones(len(y))

    def _fit_surrogate(self, X, y, K, seed):
        if self.surrogate == "rf":
            from sklearn.ensemble import RandomForestClassifier
            rf = RandomForestClassifier(n_estimators=200, class_weight="balanced" if self.balanced else None,
                                        random_state=seed % (2**32 - 1), n_jobs=self.config.n_jobs)
            return rf.fit(X, y), None
        if self.balanced:
            return super()._fit_surrogate(X, y, K, seed)
        orig = M.balanced_weights
        M.balanced_weights = lambda y_, K_: np.ones(len(y_))      # this call only
        try:
            return super()._fit_surrogate(X, y, K, seed)
        finally:
            M.balanced_weights = orig

    def _contribs(self, model, n_trees, Xe, K):
        if self.surrogate == "rf":
            import shap
            sv = np.asarray(shap.TreeExplainer(model).shap_values(Xe))      # (n, p, K)
            if sv.ndim == 3 and sv.shape[0] == K and sv.shape[1] == len(Xe):  # list-style (K, n, p)
                sv = np.transpose(sv, (1, 0, 2))
            else:
                sv = np.transpose(sv, (0, 2, 1))
            return sv                                                          # (n, K, p)
        phi = model.get_booster().predict(xgb.DMatrix(Xe), pred_contribs=True, iteration_range=(0, n_trees))
        return self._as_class_contribs(phi, K)[:, :, :-1]

    def fit(self, X, y, seed):
        # A line-for-line copy of CSSVF.fit, with the three switches marked "ABLATION".
        cfg = self.config
        t0 = time.perf_counter()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        classes, y_enc = np.unique(y, return_inverse=True)
        K = len(classes)
        n, p = X.shape
        rng = np.random.default_rng(seed)
        n_s = n_shadows(p, cfg)
        r = threshold_rank(n_s, cfg.alpha)
        p0 = r / (n_s + 1)
        B = cfg.n_resamples
        R_real = np.zeros((B, p, K)); R_shadow = np.zeros((B, n_s, K))
        R_real_alt = np.zeros((B, p, K)); R_shadow_alt = np.zeros((B, n_s, K))
        hits = np.zeros((p, K), dtype=int)
        self.log_ = []
        for b in range(B):
            seed_b = int(rng.integers(0, 2**31 - 1))
            rng_b = np.random.default_rng(seed_b)
            if p < cfg.min_shadows:
                src = rng_b.choice(p, size=n_s, replace=True)
            elif p <= cfg.max_shadows:
                src = np.arange(p)
            else:
                src = rng_b.choice(p, size=n_s, replace=False)
            shadows = np.empty((n, n_s), dtype=np.float32)
            for s, j in enumerate(src):
                shadows[:, s] = X[rng_b.permutation(n), j]
            Xb = np.hstack([X, shadows])
            idx1, idx2 = train_test_split(np.arange(n), test_size=0.5, stratify=y_enc, random_state=seed_b)
            R_halves = []
            for fit_idx, exp_idx in ((idx1, idx2), (idx2, idx1)):
                model, n_trees = self._fit_surrogate(Xb[fit_idx], y_enc[fit_idx], K, seed_b)   # ABLATION A5/A8
                pool = fit_idx if self.in_sample else exp_idx                                   # ABLATION A4
                e_local = M._stratified_explanation_set(y_enc[pool], cfg.n_explain_per_class, rng_b)
                e_idx = pool[e_local]
                phi = self._contribs(model, n_trees, Xb[e_idx], K)                              # ABLATION A8
                c = M.contrast_attributions(phi)
                ye = y_enc[e_idx]
                Rh = np.zeros((2, p + n_s, K))
                for k in range(K):
                    mask = ye == k
                    if mask.any():
                        Rh[0, :, k] = c[mask, :, k].mean(axis=0)
                        Rh[1, :, k] = np.abs(c[mask, :, k]).mean(axis=0)
                R_halves.append(Rh)
            Rboth = 0.5 * (R_halves[0] + R_halves[1])
            Rb, Ralt = (Rboth[1], Rboth[0]) if cfg.relevance == "absolute" else (Rboth[0], Rboth[1])
            R_real[b], R_shadow[b] = Rb[:p], Rb[p:]
            R_real_alt[b], R_shadow_alt[b] = Ralt[:p], Ralt[p:]
            thr = -np.sort(-R_shadow[b], axis=0)[r - 1]
            hits += (R_real[b] > thr[None, :]).astype(int)
        pvals = binom.sf(hits - 1, B, p0)
        subsets, fallback = {}, np.zeros(K, dtype=bool)
        meanR = R_real.mean(axis=0)
        for k in range(K):
            adj = false_discovery_control(pvals[:, k], method="bh")
            sel = np.flatnonzero(adj <= cfg.fdr_q)
            if sel.size == 0:
                sel = np.array([int(np.argmax(meanR[:, k]))]); fallback[k] = True
            subsets[k] = sorted(int(j) for j in sel)
        self.classes_, self.n_shadows_, self.threshold_rank_, self.p0_ = classes, n_s, r, p0
        self.hits_, self.selection_frequency_, self.pvalues_ = hits, hits / B, pvals
        self.relevance_, self.relevance_resamples_, self.shadow_relevance_resamples_ = meanR, R_real, R_shadow
        self.alt_relevance_resamples_, self.alt_shadow_relevance_resamples_ = R_real_alt, R_shadow_alt
        self.fallback_, self.subsets_ = fallback, subsets
        self.union_ = sorted(set().union(*subsets.values()))
        self.fit_time_s_ = time.perf_counter() - t0
        return self


def percentile_subset(sel, pct):
    """A3: features above the pct-th percentile of the equal-weight global relevance."""
    g = sel.relevance_ @ np.full(sel.relevance_.shape[1], 1.0 / sel.relevance_.shape[1])
    keep = np.flatnonzero(g > np.percentile(g, pct))
    return sorted(int(j) for j in keep) if keep.size else [int(np.argmax(g))]


# ------------------------------------------------------------------ synthetic parts
def cell_data(c):
    K = c["K"]
    seed = cell_seed(c["delta"], K, c["ir"], c["n_noise"], c["rep"])
    X, y, truth = make_class_specific(K, c["ir"], c["n_noise"], delta=c["delta"], min_class=GRID_MIN_CLASS,
                                      sign_flip_class=None, seed=seed)
    return X, y, truth, seed


def variants(part, device, cell=None):
    cpu = CSSVFConfig
    if part == "synthetic-cpu":
        return {"default_cpu": lambda nj: AblationCSSVF(cpu(n_jobs=nj)),
                "A4_insample": lambda nj: AblationCSSVF(cpu(n_jobs=nj), in_sample=True),
                "A5_unbalanced": lambda nj: AblationCSSVF(cpu(n_jobs=nj), balanced=False)}
    g = {"device": device}
    return {"reference_gpu": lambda nj: AblationCSSVF(cpu(n_jobs=nj, gbdt_extra=g)),
            "A7_B5": lambda nj: AblationCSSVF(cpu(n_jobs=nj, gbdt_extra=g, n_resamples=5)),
            "A7_B20": lambda nj: AblationCSSVF(cpu(n_jobs=nj, gbdt_extra=g, n_resamples=20)),
            "A7_NE200": lambda nj: AblationCSSVF(cpu(n_jobs=nj, gbdt_extra=g, n_explain_per_class=200)),
            "A7_NE1000": lambda nj: AblationCSSVF(cpu(n_jobs=nj, gbdt_extra=g, n_explain_per_class=1000)),
            "A7_alpha01": lambda nj: AblationCSSVF(cpu(n_jobs=nj, gbdt_extra=g, alpha=0.01)),
            "A7_alpha10": lambda nj: AblationCSSVF(cpu(n_jobs=nj, gbdt_extra=g, alpha=0.10)),
            **({"A8_rf": lambda nj: AblationCSSVF(cpu(n_jobs=nj), surrogate="rf")} if a8_cell(cell) else {})}


# D-017 (Oct 28, 2026): the RF surrogate took up to 2 h per cell, so A8 is kept only on the 115 delta .5
# cells finished before the decision (every delta .5 cell except K10 / n_noise 200). Every cell run
# after it, including the 5 remaining delta .5 cells, runs without A8.
D017_A8_RESTRICTED = True


def a8_cell(c) -> bool:
    """The D-017 A8 cell set as a rule, for the collision-free-seed rerun (audit item 1, Nov 6, 2026):
    the 115 delta .5 cells of the original run, i.e. every delta .5 cell except K10 / IR200 / noise 200.
    Before the rerun, D017_A8_RESTRICTED switched A8 off for every remaining cell instead."""
    if c is None:
        return False
    return c["delta"] == 0.5 and not (c["K"] == 10 and c["ir"] == 200 and c["n_noise"] == 200)


def run_synthetic(part, args):
    out = Path(args.out) / f"d013_ablations_{part.replace('-', '_')}.csv"
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[KEY].drop_duplicates().itertuples(index=False)))
    cells = [c for c in grid_cells(False) if c["n_noise"] in ABLATION_NOISE and tuple(c[k] for k in KEY) not in done]
    if args.limit:
        cells = cells[: args.limit]
    print(f"{part}: {len(cells)} cells to run, {len(done)} already done", flush=True)
    if part == "synthetic-gpu" and D017_A8_RESTRICTED:
        print("D-017: A8_rf runs only on the 115 delta .5 cells (all but K10/IR200/noise200)", flush=True)
    for c in cells:
        X, y, truth, seed = cell_data(c)
        K = c["K"]
        w = np.full(K, 1.0 / K)
        rows, times = [], {}
        for name, make in variants(part, args.device, c).items():
            t0 = time.perf_counter()
            sel = make(args.n_jobs).fit(X, y, seed=seed)
            times[name] = time.perf_counter() - t0
            dev = "cpu" if (part == "synthetic-cpu" or name == "A8_rf") else args.device
            base = {**c, "design": "main", "seed": seed, "variant": name, "device": dev,
                    "fit_time_s": round(times[name], 1), "fallback_classes": int(sel.fallback_.sum())}
            for q in Q_GRID:
                rows.append({**base, "method": "global", "q": q, **block_scores(set(global_subset(sel, w, q)), truth, K)})
                U = set().union(*map(set, per_class_subsets(sel, q).values()))
                rows.append({**base, "method": "per_class_union", "q": q, **block_scores(U, truth, K)})
            if name == "default_cpu":
                for pct in (75, 90):
                    rows.append({**base, "variant": f"A3_pct{pct}", "method": "global", "q": np.nan,
                                 **block_scores(set(percentile_subset(sel, pct)), truth, K)})
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{c} " + " ".join(f"{k}={v:.0f}s" for k, v in times.items()), flush=True)


def check(args):
    """Every switch off must reproduce the frozen CSSVF exactly (vs ablation_main.csv)."""
    a = pd.read_csv(ROOT / "results" / "synthetic" / "ablation_main.csv")
    a = a[(a.relevance == "signed") & (a.method == "global_equal")]
    for c in [g for g in grid_cells(False) if g["n_noise"] in ABLATION_NOISE][:2]:
        X, y, truth, seed = cell_data(c)
        w = np.full(c["K"], 1.0 / c["K"])
        mine = AblationCSSVF(CSSVFConfig(n_jobs=args.n_jobs)).fit(X, y, seed=seed)
        ref = CSSVF(CSSVFConfig(n_jobs=args.n_jobs)).fit(X, y, seed=seed)
        same = np.array_equal(mine.relevance_resamples_, ref.relevance_resamples_) and mine.union_ == ref.union_
        sub = a[np.logical_and.reduce([a[k] == c[k] for k in KEY[:5]])]
        file_match = all(len(global_subset(mine, w, q)) == int(sub[sub.q == q].n_selected.iloc[0]) for q in Q_GRID)
        print(f"{c}: identical to CSSVF {same}; global sizes match ablation_main.csv {file_match}", flush=True)


# ------------------------------------------------------------------ pilot part
_memo = {}


class PilotAblation(CSSVFGlobal):
    """cs_svf_global analogues for the pilot run; A3 reuses one default fit for both percentiles."""

    def __init__(self, label, n_jobs):
        super().__init__(CSSVFConfig(n_jobs=n_jobs))
        self.label = label
        self.name = label

    def fit(self, X, y, seed):
        cfg = self.config
        if self.label in ("cs_svf_global_pct75", "cs_svf_global_pct90"):
            key = (X.shape, float(np.asarray(X).sum()), seed)
            if key not in _memo:
                _memo.clear()
                _memo[key] = AblationCSSVF(cfg).fit(X, y, seed=seed)
            sel = _memo[key]
            self.global_selected_ = percentile_subset(sel, 75 if self.label.endswith("75") else 90)
        else:
            sel = AblationCSSVF(cfg, in_sample=self.label.endswith("insample"),
                                balanced=not self.label.endswith("unbalanced")).fit(X, y, seed=seed)
            K = sel.relevance_resamples_.shape[2]
            self.global_selected_ = global_subset(sel, np.full(K, 1.0 / K), cfg.fdr_q)
        self.fallback_ = False
        return self


PILOT_LABELS = ["cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample", "cs_svf_global_unbalanced"]


def run_pilot(args):
    import run
    orig = run.make_selector

    def make_selector(name, n_jobs=-1, k_override=None):
        if name in PILOT_LABELS:
            return PilotAblation(name, 4 if n_jobs in (None, -1) else n_jobs)
        return orig(name, n_jobs=n_jobs, k_override=k_override)

    run.make_selector = make_selector
    for d in args.datasets or PILOT:
        for label in PILOT_LABELS:
            sys.argv = ["run.py", "--dataset", str(d), "--selector", label, "--n-jobs", str(args.n_jobs),
                        "--results-dir", args.results_dir] + (["--folds", *args.folds] if args.folds else [])
            print(f"begin {d} {label}", flush=True)
            try:
                rc = run.main()
            except Exception as e:
                print(f"end {d} {label} exit 1 ({type(e).__name__}: {e})", flush=True)
                continue
            print(f"end {d} {label} exit {rc}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["synthetic-cpu", "synthetic-gpu", "pilot"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(ROOT / "results" / "synthetic"))
    ap.add_argument("--results-dir", default=str(ROOT / "results_full"))
    ap.add_argument("--datasets", nargs="*", type=int, default=None)
    ap.add_argument("--folds", nargs="*", default=None)
    args = ap.parse_args()
    if args.check:
        check(args)
    elif args.part == "pilot":
        run_pilot(args)
    else:
        run_synthetic(args.part, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
