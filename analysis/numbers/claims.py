"""Prose claims for the manuscript number gate: each result number in the text, captions and supplement,
with the tracked file and row it comes from (source specs: see resolve.py). Follows manuscript v13 (Nov 19, 2026).

How to read an entry:
    L("6.3", "anchor text on one line", ("printed", "source spec", {options}), ...)
The anchor must occur on one manuscript line in a section whose heading starts with the first argument.
Numbers are matched inside the anchor in the order given; options: cmp (eq, approx, lt, le, gt, ge), scale,
absval, tol. After a rerun, an entry fails as MISMATCH when its source changed, and as STALE when the
manuscript sentence changed: then update the manuscript or the anchor, never the source.
"""
from dataclasses import dataclass, field


@dataclass
class Claim:
    where: str
    anchor: str
    printed: str
    source: str
    cmp: str = "eq"
    scale: float = 1.0
    absval: bool = False
    tol: float = 0.05
    occ: int = 1
    note: str = ""
    all_lines: bool = False
    id: str = field(default="")


CLAIMS, PY = [], {}

# ---------------------------------------------------------------- source shorthands
F = "analysis_final_v2/"
DT = "data_meta/dataset_table.csv"
RS = F + "results_summary.md"
S6MD = F + "section6_numbers.md"
FK = "analysis/stability_fixedk/outputs/"
CS = "code:cssvf/selectors/cs_svf.py#"
BL = "code:cssvf/selectors/baselines.py#"
CLF = "code:cssvf/classifiers.py#"
SYN = "code:cssvf/synthetic.py#"
NL = "code:scripts/run_nonlinear_synthetic.py#"
XB = "code:scripts/run_real_extra_baselines.py#"
DS = "code:cssvf/datasets.py#"
SP = "code:cssvf/splits.py#"
FA = "code:analysis/final_v2/final_analysis_v2.py#"
REQ = "code:requirements.txt#"
D13 = "code:scripts/run_d013_ablations.py#"
W = F + "wilcoxon_holm_full_family.csv"
BAY = F + "bayes_signed_rank.csv"
WTL = F + "wins_ties_losses.csv"
STB = F + "stability_per_dataset.csv"


def L(where, anchor, *items, note=""):
    """Register the numbers of one anchor, in printed order."""
    seen = {}
    for it in items:
        printed, src = it[0], it[1]
        opts = dict(it[2]) if len(it) > 2 else {}
        key = printed.lstrip("+−-±")
        seen[key] = seen.get(key, 0) + 1
        occ = opts.pop("occ", seen[key])        # explicit occurrence when an earlier token has the same text
        CLAIMS.append(Claim(where, anchor, printed, src, occ=occ, note=opts.pop("note", note),
                            id=f"{where}:{anchor[:40]}:{printed}#{seen[key]}", **opts))


def py(name):
    def deco(f):
        PY[name] = f
        return f
    return deco


def wf(fam, m, c, vs, col):
    return f"csv:{W}?family={fam}&metric={m}&classifier={c}&vs={vs}#{col}"


def bay(vs, c, m, col, rope=0.01):
    return f"csv:{BAY}?vs={vs}&classifier={c}&metric={m}&rope={rope}#{col}"


def s6(sec, tab, row, col):
    return f"s6:{sec}|{tab}|{row}|{col}"


# ---------------------------------------------------------------- derived values
@py("n_datasets")
def _n(R):
    return len(R.csv(DT)), DT


@py("holm_matched_members")
def _hm(R):
    d = R.csv(W); return d[d.family == "matched size"].vs.nunique(), W


@py("holm_own_members")
def _ho(R):
    d = R.csv(W); return d[d.family == "own size"].vs.nunique(), W


@py("shap_select_complete")
def _ssc(R):
    d = R.csv(W); return d[d.vs == "shap_select"].n.iloc[0], W + " (n of vs=shap_select)"


@py("shap_select_excluded")
def _sse(R):
    d = R.csv(W); return len(R.csv(DT)) - d[d.vs == "shap_select"].n.iloc[0], W + " and " + DT


@py("pilot_n")
def _pn(R):
    t = R.txt(RS); import re
    return int(re.search(r"## 5\. Pilot \((\d+)\)", t).group(1)), RS + " §5 heading"


@py("nonpilot_n")
def _npn(R):
    t = R.txt(RS); import re
    return int(re.search(r"## 5\. Pilot \(\d+\) vs non-pilot \((\d+)\)", t).group(1)), RS + " §5 heading"


@py("wide_n")
def _wn(R):
    d = R.csv(DT); return int((d.p_encoded >= 300).sum()), DT + " (p_encoded >= 300)"


@py("other_n")
def _on(R):
    d = R.csv(DT); return int((d.p_encoded < 300).sum()), DT + " (p_encoded < 300)"


@py("ir_gt3_n")
def _ir3(R):
    d = R.csv(DT); return int((d.imbalance_ratio > 3).sum()), DT + " (imbalance_ratio > 3)"


@py("synthetic_main_cells")
def _smc(R):
    import re
    t = R.txt("cssvf/synthetic.py")
    g = [len(re.search(rf"{k} = \(([^)]*)\)", t).group(1).split(",")) for k in ("GRID_DELTA", "GRID_K", "GRID_IR", "GRID_NOISE")]
    reps = int(re.search(r"GRID_REPLICATES = (\d+)", t).group(1))
    return g[0] * g[1] * g[2] * g[3] * reps, "cssvf/synthetic.py grid sizes"


@py("synthetic_ablation_cells")
def _sac(R):
    return R.get(f"csv:{F}ablations_synthetic.csv?variant=A3_pct75#cells")[0], F + "ablations_synthetic.csv cells"


@py("nonlinear_cells")
def _nlc(R):
    import re
    t = R.txt("analysis_final_v2/results_summary.md")
    return int(re.search(r"## 10\. C-029 non-linear synthetic design \((\d+) cells", t).group(1)), RS + " §10"


@py("ctg_p_before")
def _ctgb(R):
    import re
    t = R.txt(RS)
    return int(re.search(r"k 14\.5 of (\d+) -> 0\.88, k 22 of (\d+)", t).group(1)), RS + " §4 (cardiotocography p before rule 5)"


@py("ctg_p_after")
def _ctga(R):
    return R.get(f"csv:{DT}?name=cardiotocography#p_encoded")[0], DT + " cardiotocography p_encoded"


@py("ctg_removed_cols")
def _ctgr(R):
    return _ctgb(R)[0] - _ctga(R)[0], "p before minus p after (cardiotocography)"


@py("loss_gt01")
def _lg(R):
    d = R.csv(F + "loss_vs_all.csv"); return None, None


def _count_loss(R, c, thr):
    d = R.csv(F + "loss_vs_all.csv"); return int((d[c] < -thr).sum())


for _c in ("xgb", "rf", "lr"):
    for _t in (0.01, 0.05):
        PY[f"loss_{_c}_{_t}"] = (lambda c, t: (lambda R: (_count_loss(R, c, t), F + f"loss_vs_all.csv ({c} < -{t})")))(_c, _t)


@py("ss_val50_n")
def _v50(R):
    d = R.csv(F + "section6_val50.csv"); return d.dataset.nunique(), F + "section6_val50.csv"


@py("retime_same")
def _rts(R):
    d = R.csv("analysis/retiming/retiming_summary.csv"); d = d[d.method == "cs_svf_global"]
    return int(d.same_subset.sum()), "analysis/retiming/retiming_summary.csv (cs_svf_global same_subset)"


@py("retime_compared")
def _rtc(R):
    d = R.csv("analysis/retiming/retiming_summary.csv"); d = d[d.method == "cs_svf_global"]
    return int(d.folds_compared.sum()), "analysis/retiming/retiming_summary.csv (cs_svf_global folds_compared)"


@py("losses_total")
def _lt(R):
    return len(R.csv(F + "section6_losses.csv")), F + "section6_losses.csv rows"


def _loss_ds(ds):
    return lambda R: (int((R.csv(F + "section6_losses.csv").dataset == ds).sum()), F + f"section6_losses.csv (dataset {ds})")


for _d in ("GCM", "allbp", "wine-quality-red", "arrhythmia"):
    PY[f"losses_{_d}"] = _loss_ds(_d)


def _loss_vs(vs_list, ds=None):
    def f(R):
        d = R.csv(F + "section6_losses.csv"); d = d[d.vs.isin(vs_list)]
        if ds:
            d = d[d.dataset == ds]
        return len(d), F + f"section6_losses.csv (vs in {vs_list}{', ' + ds if ds else ''})"
    return f


PY["losses_own_shap"] = _loss_vs(["shap_topk"])
PY["losses_own_shap_GCM"] = _loss_vs(["shap_topk"], "GCM")
PY["losses_nonshap"] = _loss_vs(["l1_lr", "anova"])
PY["losses_nonshap_GCM"] = _loss_vs(["l1_lr", "anova"], "GCM")
PY["losses_nonshap_arr"] = _loss_vs(["l1_lr", "anova"], "arrhythmia")


def _maxloss_cell(vs):
    def f(R):
        d = R.csv(F + "section6_losses.csv"); d = d[d.vs == vs]
        return int(d.groupby(["classifier", "metric"]).size().max()), F + f"section6_losses.csv (max per cell, vs {vs})"
    return f


PY["maxloss_eq"] = _maxloss_cell("shap_topk@eq")
PY["maxloss_ps"] = _maxloss_cell("powershap")


def _wtl(vs, col, agg):
    def f(R):
        d = R.csv(WTL); d = d[d.vs.isin(vs)]
        return getattr(d[col], agg)(), WTL + f" ({agg} {col}, vs {vs})"
    return f


for _n_, _v in (("own", ["shap_topk"]), ("eq", ["shap_topk@eq"]), ("ps", ["powershap"])):
    for _col in ("wins", "ties", "losses"):
        for _a in ("min", "max"):
            PY[f"wtl_{_n_}_{_col}_{_a}"] = _wtl(_v, _col, _a)


@py("paired_eq_jacc_p")
def _pej(R):
    from scipy import stats
    import numpy as np
    d = R.csv(STB).pivot(index="ds", columns="sel", values="jaccard")
    x = (d["cs_svf_global"] - d["shap_topk@eq"]).dropna().to_numpy(); x = x[np.abs(x) > 1e-12]
    return stats.wilcoxon(x).pvalue, STB + " (Jaccard, cs_svf_global minus shap_topk@eq)"


def _paired(a, b, col, what):
    def f(R):
        from scipy import stats
        import numpy as np
        d = R.csv(STB).pivot(index="ds", columns="sel", values=col)
        x = (d[a] - d[b]).dropna().to_numpy()
        nz = x[np.abs(x) > 1e-12]
        v = {"median": np.median(x), "higher": (x > 1e-12).sum(), "lower": (x < -1e-12).sum(), "n": len(x),
             "p": stats.wilcoxon(nz).pvalue if len(nz) else 1.0}[what]
        return v, STB + f" ({col}, {a} minus {b}, {what})"
    return f


for _b in ("shap_topk", "shap_topk@eq", "boruta", "powershap", "mrmr@eq", "anova@eq"):
    for _col in ("nogueira", "jaccard"):
        for _w in ("median", "higher", "lower", "n", "p"):
            PY[f"st_{_b}_{_col}_{_w}"] = _paired("cs_svf_global", _b, _col, _w)


@py("perclass_median")
def _pcm(R):
    d = R.csv(F + "stability_per_class_cs_svf.csv")
    return d.groupby("ds").nogueira.median().median(), F + "stability_per_class_cs_svf.csv (median over datasets of per-class median)"


@py("perclass_smallest")
def _pcs(R):
    d = R.csv(F + "stability_per_class_cs_svf.csv")
    sm = d.loc[d.groupby("ds").n_class.idxmin()]
    return sm.nogueira.median(), F + "stability_per_class_cs_svf.csv (median over datasets of the smallest class's index)"


@py("perclass_gcm")
def _pcg(R):
    d = R.csv(F + "stability_per_class_cs_svf.csv")
    return d[d.ds == "GCM"].nogueira.median(), F + "stability_per_class_cs_svf.csv (GCM per-class median)"


def _rf(sel_filter, what):
    def f(R):
        import numpy as np
        d = R.csv(F + "retained_fraction.csv")
        dt = R.csv(DT).set_index("name")
        if sel_filter == "wide":
            d = d[d.p >= 300]
        elif sel_filter == "other":
            d = d[d.p < 300]
        v = {"median": d.frac.median(), "q25": np.quantile(d.frac, .25), "q75": np.quantile(d.frac, .75),
             "allkept": int(d.all_kept_median_fold.sum())}[what]
        return v, F + f"retained_fraction.csv ({sel_filter}, {what})"
    return f


for _s in ("all", "wide", "other"):
    for _w in ("median", "q25", "q75", "allkept"):
        PY[f"rf_{_s}_{_w}"] = _rf(_s, _w)


@py("loss_all_nonpilot_min")
def _lanp(R):
    d = R.csv(F + "loss_vs_all.csv").set_index("ds")
    pil = ["allbp", "dermatology", "yeast", "page-blocks", "GCM"]
    return d.drop(pil).mean().min(), F + "loss_vs_all.csv (mean over the 17 non-pilot datasets, lowest classifier)"


@py("loss_all_nonpilot_max")
def _lanx(R):
    d = R.csv(F + "loss_vs_all.csv").set_index("ds")
    pil = ["allbp", "dermatology", "yeast", "page-blocks", "GCM"]
    return d.drop(pil).mean().max(), F + "loss_vs_all.csv (mean over the 17 non-pilot datasets, highest classifier)"


@py("loss_all_nonpilot_worst")
def _lanw(R):
    d = R.csv(F + "loss_vs_all.csv").set_index("ds")
    pil = ["allbp", "dermatology", "yeast", "page-blocks", "GCM"]
    return d.drop(pil).min().min(), F + "loss_vs_all.csv (worst single non-pilot dataset, any classifier)"


@py("fdr_exceed_200")
def _fe200(R):
    return R.get(s6("D", "check", "q .05, noise 200: configurations above q + 2 SE", "regenerated"))[0], "s6 D"


# ---------------------------------------------------------------- more derived values
@py("es_skipped")
def _ess(R):
    return R.get(f"csv:{F}raw_counts.csv?item=early_stopping_skipped#value")[0], F + "raw_counts.csv"


@py("es_share")
def _essh(R):
    a = R.get(f"csv:{F}raw_counts.csv?item=early_stopping_skipped#value")[0]
    b = R.get(f"csv:{F}raw_counts.csv?item=surrogate_fits#value")[0]
    return a / b, F + "raw_counts.csv (skipped / fits)"


@py("r_ns100")
def _r100(R):
    import math
    a = R.get(CS + r"alpha: float = ([\d.]+)")[0]; ns = R.get(CS + r"max_shadows: int = (\d+)")[0]
    return max(1, math.floor(a * (ns + 1))), "cssvf/selectors/cs_svf.py (r = max(1, floor(alpha (n_s + 1))), n_s = 100)"


def _gcm(R):
    d = R.csv(DT).set_index("name").loc["GCM"]
    return int(d.n), int(d.p_encoded), int(d.K)


@py("gcm_train")
def _gt(R):
    n, p, K = _gcm(R); return n * 4 // 5, DT + " GCM n x 4/5 (5-fold outer CV)"


@py("gcm_half")
def _gh(R):
    n, p, K = _gcm(R); return (n * 4 // 5) // 2, DT + " GCM training fold / 2"


@py("gcm_values_m")
def _gv(R):
    n, p, K = _gcm(R); return (n * 4 // 5) // 2 * (p + 100 + 1) * K / 1e6, DT + " GCM: 76 x (p + 100 + 1) x K / 1e6"


@py("gcm_mb")
def _gmb(R):
    return _gv(R)[0] * 4, "values x 4 bytes / 1e6"


@py("gcm_mib")
def _gmib(R):
    return _gv(R)[0] * 4e6 / 2 ** 20, "values x 4 bytes / 2^20"


def _rng(col, f):
    return lambda R: (getattr(R.csv(DT)[col], f)(), DT + f" ({f} {col})")


for _col in ("K", "n", "p_encoded", "imbalance_ratio"):
    for _f in ("min", "max"):
        PY[f"dt_{_col}_{_f}"] = _rng(_col, _f)


@py("rf_sig_both")
def _rfsb(R):
    d = R.csv(W); d = d[(d.family == "matched size") & (d.classifier == "rf") & (d.p_holm < .05)]
    return int((d.groupby("vs").size() == 2).sum()), W + " (matched size, rf, Holm p < .05 on both endpoints)"


def _rfsb_p(f):
    def g(R):
        d = R.csv(W); d = d[(d.family == "matched size") & (d.classifier == "rf") & (d.p_holm < .05)]
        both = d.groupby("vs").size(); both = both[both == 2].index
        d = d[d.vs.isin(both) & ~d.vs.isin(["random@eq", "perclass_shap_topk@eq E", "pineda_mi@eq E"])]
        return getattr(d.p_holm, f)(), W + f" ({f} Holm p, rf, matched, excluding random and Mode E)"
    return g


PY["rf_sig_pmin"], PY["rf_sig_pmax"] = _rfsb_p("min"), _rfsb_p("max")


def _sig_cells(vs, what):
    def g(R):
        d = R.csv(W); d = d[(d.family == "own size") & (d.vs == vs)]
        s = d[d.p_holm < .05]
        v = {"n": len(s), "max": s.p_holm.max(), "min": s.p_holm.min()}[what]
        return v, W + f" (own size, {vs}, Holm p < .05: {what})"
    return g


for _v in ("powershap", "shap_select"):
    for _w in ("n", "max", "min"):
        PY[f"sig_{_v}_{_w}"] = _sig_cells(_v, _w)


def _bmin(vs, m, col, f):
    def g(R):
        d = R.csv(BAY); d = d[(d.vs == vs) & (d.rope == .01)]
        if m:
            d = d[d.metric == m]
        return getattr(d[col], f)(), BAY + f" ({f} {col}, {vs}, {m or 'both endpoints'}, ROPE .01)"
    return g


PY["bay_ps_mf_min"] = _bmin("powershap", "macro_f1", "P_cs_svf_better", "min")
PY["bay_ps_ba_min"] = _bmin("powershap", "balanced_acc", "P_cs_svf_better", "min")
PY["bay_ps_ba_max"] = _bmin("powershap", "balanced_acc", "P_cs_svf_better", "max")
PY["bay_own_min"] = _bmin("shap_topk", None, "P_rope", "min")
PY["bay_eq_min"] = _bmin("shap_topk@eq", None, "P_rope", "min")


@py("friedman_pmax")
def _fpm(R):
    return R.csv(F + "friedman.csv").p.max(), F + "friedman.csv (largest p)"


@py("ss_excluded")
def _sse2(R):
    return _sse(R)


def _v50(key, which):
    import re

    def g(R):
        t = R.txt(RS)
        vals = [float(x) for x in re.findall(key, t)]
        return {"median": sorted(vals)[len(vals) // 2], "min": min(vals), "max": max(vals)}[which], RS + f" §9 val50 bullets ({which})"
    return g


PY["val50_gain_med"] = _v50(r"val50 minus default \+([\d.]+)", "median")


def _pil(c, which):
    def g(R):
        d = R.csv(F + "ablations_pilot.csv")
        base = d[d.lab == "cs_svf_global"] if "cs_svf_global" in set(d.lab) else None
        return None, None
    return g


def _rs_pilot(var, which, metric_col=0):
    import re

    def g(R):
        t = R.txt(RS)
        vals = [float(m.group(1 + metric_col).replace("+", "")) for m in
                re.finditer(rf"^\| {var} \| (?:xgb|rf|lr) \| ([+-][\d.]+) \| ([+-][\d.]+) \|", t, re.M)]
        f = {"min": min, "max": max, "absmax": lambda v: max(abs(x) for x in v)}[which]
        return f(vals), RS + f" §11b {var} ({which}, macro-F1)"
    return g


for _var in ("pct75", "pct90", "insample", "unbalanced"):
    for _w in ("min", "max", "absmax"):
        PY[f"pil_{_var}_{_w}"] = _rs_pilot(_var, _w)


def _abl(v, col, f="abs"):
    return f"csv:{F}ablations_synthetic.csv?variant={v}#{col}"


@py("ne_absmax")
def _nea(R):
    d = R.csv(F + "ablations_synthetic.csv"); d = d[d.variant.isin(["A7_NE200", "A7_NE1000"])]
    return d[["min_class_own_recall_delta", "signal_recall_delta"]].abs().max().max(), F + "ablations_synthetic.csv (A7_NE*, largest |Δ| in recall)"


def _rt(ds, me, col="sel_median_s"):
    return f"csv:analysis/retiming/retiming_summary.csv?dataset={ds}&method={me}#{col}"


@py("minority_n")
def _mn(R):
    import re
    return int(re.search(r"xgb: [\d.]+ vs [\d.]+ \(n = (\d+)\)", R.txt(RS)).group(1)), RS + " §6"


def _fk(rx):
    return "md:" + FK + "fixedk_summary.md#" + rx


def _fks(ds, col):
    return f"csv:{FK}fixedk_sizes.csv?dataset={ds}#{col}"


# ================================================================ CLAIMS
_ABS = ("Abstract", "8. Conclusion")
N22 = "py:n_datasets"

# ---- Abstract, Introduction, Conclusion, Discussion (repeated headline numbers)
L("Abstract", "In a retrospective, exploratory benchmark on 22 OpenML datasets", ("22", N22))
L("Abstract", "from .505 to .283", (".505", s6("E", "check", "global q 0.05 contrast", "regenerated")),
  (".283", s6("E", "check", "global q 0.05 raw", "regenerated")))
L("8. Conclusion", "On 22 OpenML multi-class datasets", ("22", N22))
L("8. Conclusion", "Powershap in 5 of 6 classifier-by-endpoint cells and higher than Shap-select in all 6, on the 13 datasets",
  ("5", "py:sig_powershap_n"), ("6", f"count(csv:{W}?family=own size&vs=powershap#p)"),
  ("6", "py:sig_shap_select_n"), ("13", "py:shap_select_complete"))
L("8. Conclusion", "from .505 to .283", (".505", s6("E", "check", "global q 0.05 contrast", "regenerated")),
  (".283", s6("E", "check", "global q 0.05 raw", "regenerated")))
L("1. Introduction", "We evaluate CS-SVF on 22 public multi-class datasets from OpenML, with 3 to 26 classes and majority-to-minority ratios up to about 8,800, against 14 comparators at CS-SVF's subset size and 22 at their own sizes",
  ("22", N22), ("3", "py:dt_K_min"), ("26", "py:dt_K_max"), ("8,800", "py:dt_imbalance_ratio_max", {"cmp": "approx", "tol": .01}),
  ("14", "py:holm_matched_members"), ("22", "py:holm_own_members"))
L("1. Introduction", "Powershap in 5 of 6 classifier-by-endpoint cells and higher than Shap-select in all 6, on the 13 datasets",
  ("5", "py:sig_powershap_n"), ("6", f"count(csv:{W}?family=own size&vs=powershap#p)"),
  ("6", "py:sig_shap_select_n"), ("13", "py:shap_select_complete"))
L("1. Introduction", "(median Nogueira index .801 against .321)",
  (".801", f"median(csv:{STB}?sel=cs_svf_global&nogueira>-9#nogueira)"), (".321", f"median(csv:{STB}?sel=shap_topk&nogueira>-9#nogueira)"))
L("1. Introduction", "We compare CS-SVF with 14 matched-size and 22 own-size comparators", ("14", "py:holm_matched_members"),
  ("22", "py:holm_own_members"))
L("1. Introduction", "on 22 imbalanced multi-class datasets", ("22", N22))
L("1. Introduction", "from .505 to .283 at q = .05", (".505", s6("E", "check", "global q 0.05 contrast", "regenerated")),
  (".283", s6("E", "check", "global q 0.05 raw", "regenerated")), (".05", CS + r"fdr_q: float = ([\d.]+)"))
L("1. Introduction", "it loses more than .05 macro-F1 on two development datasets", (".05", "md:" + RS + r"#\.\.\.more than (\.05)", {"scale": 1, "note": "threshold"}))
L("7.1", "Powershap in 5 of 6 classifier-endpoint cells and than Shap-select in all 6, on the 13 datasets",
  ("5", "py:sig_powershap_n"), ("6", f"count(csv:{W}?family=own size&vs=powershap#p)"),
  ("6", "py:sig_shap_select_n"), ("13", "py:shap_select_complete"))
L("7.1", "(median retained fraction .28 against .63)", (".28", s6("H", "check", "powershap retained fraction", "regenerated")),
  (".63", s6("H", "check", "cs_svf_global retained fraction", "regenerated")))
L("7.1", "from .505 to .283 at q = .05", (".505", s6("E", "check", "global q 0.05 contrast", "regenerated")),
  (".283", s6("E", "check", "global q 0.05 raw", "regenerated")), (".05", CS + r"fdr_q: float = ([\d.]+)"))
L("7.1", "On the 17 real datasets with a raw-attribution arm", ("17", f"count(csv:{F}section6_real_contrast_vs_raw.csv?#dataset)"))
L("7.1", "(median Jaccard .87)", (".87", s6("F", "check", "median Jaccard", "regenerated")))
L("7.1", "(smallest-class median Nogueira .714; .473 on GCM)", (".714", "py:perclass_smallest"), (".473", "py:perclass_gcm"))
L("7.2", "On GCM (16,063 features, 190 instances), CS-SVF kept about 33 features and lost .043, .042 and .141",
  ("16,063", f"csv:{DT}?name=GCM#p_encoded"), ("190", f"csv:{DT}?name=GCM#n"),
  ("33", s6("I", "t1", "cs_svf_global", "median_k"), {"cmp": "approx"}),
  (".043", s6("I", "t1", "cs_svf_global", "xgb"), {"absval": True}), (".042", s6("I", "t1", "cs_svf_global", "rf"), {"absval": True}),
  (".141", s6("I", "t1", "cs_svf_global", "lr"), {"absval": True}))
L("7.2", "kept about 800 features", ("800", s6("I", "t1", "shap_topk", "median_k"), {"cmp": "approx"}))
L("7.2", "two datasets lost more than .05 macro-F1", (".05", "md:" + RS + r"#\.\.\.more than (\.05)", {"note": "threshold"}))
L("7.2", "on the 17 others", ("17", "py:nonpilot_n"))
L("7.3", "(mean .176 at q = .05)", (".176", s6("D", "check", "q .05, noise 200: mean FDP", "regenerated")), (".05", CS + r"fdr_q: float = ([\d.]+)"))
L("7.3", "exceeded the nominal BH level q with 200 noise features", ("200", SYN + r"GRID_NOISE = \(\d+, (\d+),"))
L("7.3", "The 22 OpenML datasets include only four wide ones, and three large datasets were subsampled to 50,000 training instances",
  ("22", N22), ("50,000", DS + r"TRAIN_CAP = ([\d_]+)"))
L("7.3", "Shap-select is compared on 13 datasets", ("13", "py:shap_select_complete"))

# ---- Section 4: method constants (cssvf/selectors/cs_svf.py)
NS_MIN, NS_MAX = CS + r"min_shadows: int = (\d+)", CS + r"max_shadows: int = (\d+)"
L("4.1", "appends n_s = min(max(p, 20), 100) shadow features", ("20", NS_MIN), ("100", NS_MAX))
L("4.1", "If 20 ≤ p ≤ 100, all p features", ("20", NS_MIN), ("100", NS_MAX))
L("4.1", "If p > 100, 100 source features", ("100", NS_MAX), ("100", NS_MAX))
L("4.1", "If p < 20, 20 source features", ("20", NS_MIN), ("20", NS_MIN))
L("4.1", "The floor of 20 keeps", ("20", NS_MIN))
L("4.2", "maximum depth 6", ("6", CS + r"max_depth: int = (\d+)"))
L("4.2", "up to 300 rounds", ("300", CS + r"n_estimators: int = (\d+)"))
L("4.2", "learning rate 0.05", ("0.05", CS + r"learning_rate: float = ([\d.]+)"))
L("4.2", "early stopping after 30 rounds", ("30", CS + r"early_stopping_rounds: int = (\d+)"))
L("4.2", "max(⌈0.1 n_h⌉, K) samples", ("0.1", CS + r"early_stopping_fraction: float = ([\d.]+)"))
L("4.2", "for all 300 rounds", ("300", CS + r"n_estimators: int = (\d+)"))
L("4.2", "N_E = 500", ("500", CS + r"n_explain_per_class: int = (\d+)"))
L("4.4", "α = 0.05.  (4)", ("0.05", CS + r"alpha: float = ([\d.]+)"))
L("4.4", "For example, p₀ = 5/101 when n_s = 100, and 1/21 when n_s = 20", ("5", "py:r_ns100"), ("100", NS_MAX), ("20", NS_MIN))
L("4.4", "over B = 10 resamples", ("10", CS + r"n_resamples: int = (\d+)"))
L("4.4", "We use q = 0.05 throughout", ("0.05", CS + r"fdr_q: float = ([\d.]+)"))
L("4.7", "In our widest case, GCM (n = 190, p = 16,063, K = 14), an outer training fold holds 152 samples under 5-fold outer cross-validation, so a held-out half holds about 76",
  ("190", f"csv:{DT}?name=GCM#n"), ("16,063", f"csv:{DT}?name=GCM#p_encoded"), ("14", f"csv:{DT}?name=GCM#K"),
  ("152", "py:gcm_train"), ("5", SP + r"N_FOLDS = (\d+)"), ("76", "py:gcm_half"))
L("4.7", "The contribution array then holds 76 × (16,063 + 100 + 1) × 14 ≈ 17.2 million values, about 69 MB (66 MiB)",
  ("76", "py:gcm_half"), ("16,063", f"csv:{DT}?name=GCM#p_encoded"), ("100", NS_MAX), ("14", f"csv:{DT}?name=GCM#K"),
  ("17.2", "py:gcm_values_m"), ("69", "py:gcm_mb"), ("66", "py:gcm_mib"))

# ---- Section 5: protocol constants and dataset facts
L("5.1", "We use 22 public multi-class datasets", ("22", N22))
L("5.1", "3 to 26 classes, 190 to 581,012 instances, 5 to 16,063 encoded features",
  ("3", "py:dt_K_min"), ("26", "py:dt_K_max"), ("190", "py:dt_n_min"), ("581,012", "py:dt_n_max"),
  ("5", "py:dt_p_encoded_min"), ("16,063", "py:dt_p_encoded_max"))
L("5.1", "from 1.1 to about 8,800", ("1.1", "py:dt_imbalance_ratio_min"), ("8,800", "py:dt_imbalance_ratio_max", {"cmp": "approx", "tol": .01}))
L("5.1", "four have p ≥ 300", ("300", "md:" + RS + r"#Wide datasets \(p ≥ (\d+), 4\)"))
L("5.1", "Classes with fewer than 10 instances", ("10", DS + r"MIN_CLASS_SIZE = (\d+)"))
L("5.1", "capped at 50,000 instances", ("50,000", DS + r"TRAIN_CAP = ([\d_]+)"))
SCTG = F + "superseded_ctg_macro_f1.csv"
L("5.1", "every selector at its own size reached a median macro-F1 of 1.000 on cardiotocography",
  ("1.000", f"min(csv:{SCTG}?matched_size=False#median)", {"note": "pre-rule-5 results (results_full/_superseded_leak/1466); matched-size runs were lower, .82 to 1.000"}))
L("5.1", "columns V26–V35 encode its 10-class label. Rule 5 removes them (p 35 → 25)",
  ("10", f"csv:{DT}?name=cardiotocography#K"), ("35", "py:ctg_p_before"), ("25", "py:ctg_p_after"))
L("5.2", "Each class owns a block of 3 features", ("3", SYN + r"block: int = (\d+)"))
L("5.2", "A shared block of 3 features", ("3", SYN + r"block: int = (\d+)", {"note": "shared = list(range(K * block, K * block + block))"}))
L("5.2", "and 20 instances in the smallest class", ("20", SYN + r"GRID_MIN_CLASS = (\d+)"))
L("5.2", "δ ∈ {0.5, 0.75, 1}, K ∈ {3, 6, 10}, IR ∈ {1, 10, 50, 200}, noise features ∈ {20, 200, 2,000}, 5 replicates: 540 cells. The ablations and baselines use the noise ∈ {20, 200} part: 360 cells",
  ("0.5", SYN + r"GRID_DELTA = \(([\d.]+),"), ("0.75", SYN + r"GRID_DELTA = \([\d.]+, ([\d.]+),"), ("1", SYN + r"GRID_DELTA = \([\d.]+, [\d.]+, ([\d.]+)\)"),
  ("3", SYN + r"GRID_K = \((\d+),"), ("6", SYN + r"GRID_K = \(\d+, (\d+),"), ("10", SYN + r"GRID_K = \(\d+, \d+, (\d+)\)"),
  ("1", SYN + r"GRID_IR = \((\d+),"), ("10", SYN + r"GRID_IR = \(\d+, (\d+),"), ("50", SYN + r"GRID_IR = \(\d+, \d+, (\d+),"),
  ("200", SYN + r"GRID_IR = \(\d+, \d+, \d+, (\d+)\)"),
  ("20", SYN + r"GRID_NOISE = \((\d+),"), ("200", SYN + r"GRID_NOISE = \(\d+, (\d+),"), ("2,000", SYN + r"GRID_NOISE = \(\d+, \d+, (\d+)\)"),
  ("5", SYN + r"GRID_REPLICATES = (\d+)"), ("540", "py:synthetic_main_cells"),
  ("20", "code:scripts/run_ablations.py#ABLATION_NOISE = \\((\\d+),"), ("200", "code:scripts/run_ablations.py#ABLATION_NOISE = \\(\\d+, (\\d+)\\)"),
  ("360", "py:synthetic_ablation_cells"))
L("5.2", "This grid replaced the Oct 18 design (δ = 1, 50 instances in the smallest class)", ("1", SYN + r"delta: float = ([\d.]+),", {"note": "the generator's defaults are the Oct 18 design"}), ("50", SYN + r"min_class: int = (\d+),"))
L("5.2", "K ∈ {3, 6, 10}, IR ∈ {1, 10, 50, 200}, noise ∈ {20, 200}, δ ∈ {0.75, 1}, 5 replicates: 240 cells",
  ("3", NL + r"for K in \((\d+),"), ("6", NL + r"for K in \(\d+, (\d+),"), ("10", NL + r"for K in \(\d+, \d+, (\d+)\)"),
  ("1", NL + r"for ir in \((\d+),"), ("10", NL + r"for ir in \(\d+, (\d+),"), ("50", NL + r"for ir in \(\d+, \d+, (\d+),"),
  ("200", NL + r"for ir in \(\d+, \d+, \d+, (\d+)\)"), ("20", NL + r"for nn in \((\d+),"), ("200", NL + r"for nn in \(\d+, (\d+)\)"),
  ("0.75", NL + r"for d in \(([\d.]+),"), ("1", NL + r"for d in \([\d.]+, ([\d.]+)\)"), ("5", NL + r"for r in range\((\d+)\)"),
  ("240", "py:nonlinear_cells"))
L("5.2", "correlated shared block (ρ = 0.5) and, per class, one null decoy correlated (ρ = 0.7)",
  ("0.5", NL + r"mutually correlated \(rho ([\d.]+)\)"), ("0.7", NL + r"X\[:, decoys\[k\]\] = ([\d.]+) \* zL"))
L("5.2", "by at least 0.05, in at least 2 of the 3 values q ∈ {0.01, 0.05, 0.20}. Each comparison also needs a paired Wilcoxon test over the 240 cells at p < .05",
  ("0.05", "md:" + RS + r"#by at least ([\d.]+) in at least"), ("2", "md:" + RS + r"#in at least (\d+) of 3 q values"),
  ("3", "md:" + RS + r"#in at least \d+ of (\d+) q values"),
  ("0.01", "code:cssvf/thresholds.py#Q_GRID = \\(([\\d.]+),"), ("0.05", "code:cssvf/thresholds.py#Q_GRID = \\([\\d.]+, ([\\d.]+),"),
  ("0.20", "code:cssvf/thresholds.py#Q_GRID = \\([\\d.]+, [\\d.]+, ([\\d.]+)\\)"),
  ("240", "py:nonlinear_cells"), (".05", "md:" + RS + r"#Wilcoxon over cells at p < (\.\d+)"))
L("5.3", "chosen by inner 3-fold cross-validation on macro-F1 from {0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0}",
  ("3", BL + r"INNER_CV = (\d+)"), ("0.05", BL + r"F_GRID = \(([\d.]+),"), ("0.10", BL + r"F_GRID = \([\d.]+, ([\d.]+),"),
  ("0.20", BL + r"F_GRID = \((?:[\d.]+, ){2}([\d.]+),"), ("0.35", BL + r"F_GRID = \((?:[\d.]+, ){3}([\d.]+),"),
  ("0.50", BL + r"F_GRID = \((?:[\d.]+, ){4}([\d.]+),"), ("0.75", BL + r"F_GRID = \((?:[\d.]+, ){5}([\d.]+),"),
  ("1.0", BL + r"F_GRID = \((?:[\d.]+, ){6}([\d.]+)\)"))
L("5.3", "automatic mode, power α = 0.01, a 20% stratified validation split", ("0.01", XB + r"power_alpha ([\d.]+)"),
  ("20", "code:scripts/run_real_extra_baselines.py#20% of the training fold|test on (20)%"))
L("5.3", "runs in multiclass mode at threshold 0.05. It uses a class-balanced surrogate fitted on a stratified 80% of the training fold, and Shap-select itself runs on the other 20%. A 50% validation share",
  ("0.05", XB + r"threshold ([\d.]+), default alpha"), ("80", XB + r"stratified (\d+)% of the training fold"),
  ("20", XB + r"runs on the other (\d+)%"), ("50", XB + r"validation share (\d+)% instead"))
L("5.3", "Each fold's selection is stopped after 1 hour", ("1", XB + r"BUDGET_S = ([\d.]+)", {"scale": 1 / 3600}))
L("5.4", "XGBoost: 300 rounds, depth 6, learning rate 0.1", ("300", CLF + r"n_estimators=(\d+),\s*max_depth"),
  ("6", CLF + r"max_depth=(\d+)"), ("0.1", CLF + r"learning_rate=([\d.]+)"))
L("5.4", "Random forest: 500 trees", ("500", CLF + r"n_estimators=(\d+), class_weight"))
L("5.4", "C = 1, `class_weight = \"balanced\"`, up to 5,000 iterations", ("1", CLF + r"LogisticRegression\(C=([\d.]+)"),
  ("5,000", CLF + r"max_iter=(\d+)"))
L("5.4", "Repeated stratified 5-fold cross-validation with two repeats gives 10 outer folds", ("5", SP + r"N_FOLDS = (\d+)"),
  ("10", "py:outer_folds"))
L("5.4", "only if all 10 outer folds finished", ("10", "py:outer_folds"))
L("5.5", "a minority class has π_k < 1/(2K). Minority recall is the mean recall over minority classes, reported for the 17 datasets",
  ("1", "code:cssvf/metrics.py#pi < (1)\\.0 / \\(2 \\* K\\)"), ("17", "py:minority_n"))
L("5.5", "per-dataset median over the 10 outer folds", ("10", "py:outer_folds"))
L("5.6", "14 ranking methods at k = |S|", ("14", "py:holm_matched_members"))
L("5.6", "22 methods at their own size", ("22", "py:holm_own_members"))
L("5.6", "completed all 10 folds on 13 datasets. Its comparison therefore uses n = 13, and it remains one member of the 22-method own-size family",
  ("10", "py:outer_folds"), ("13", "py:shap_select_complete"), ("13", "py:shap_select_complete"), ("22", "py:holm_own_members"))
L("5.6", "The 9 excluded datasets", ("9", "py:shap_select_excluded"))
L("5.6", "strength s = 0.5 placed on a pseudo-observation at zero, 50,000 posterior draws, ROPE 0.01 in the endpoint. ROPEs of 0.005 and 0.02",
  ("0.5", FA + r"def bsr\(x, rope, s=([\d.]+)"), ("50,000", FA + r"def bsr\(x, rope, s=[\d.]+, n=(\d+)"),
  ("0.01", FA + r"for rope in \(([\d.]+),"), ("0.005", FA + r"for rope in \([\d.]+, ([\d.]+),"), ("0.02", FA + r"for rope in \([\d.]+, [\d.]+, ([\d.]+)\)"))
L("5.6", "with a tie at |difference| ≤ 0.005", ("0.005", FA + r"TIE = ([\d.]+)"))
L("5.6", "separately for the 5 pilot datasets and the 17 others", ("5", "py:pilot_n"), ("17", "py:nonpilot_n"))
L("5.7", "B ∈ {5, 20}; N_E ∈ {200, 1000}; α ∈ {0.01, 0.10}", ("5", D13 + r"n_resamples=(\d+)\)\)"),
  ("20", D13 + r"A7_B20.*n_resamples=(\d+)"), ("200", D13 + r"A7_NE200.*n_explain_per_class=(\d+)"),
  ("1000", D13 + r"A7_NE1000.*n_explain_per_class=(\d+)"), ("0.01", D13 + r"A7_alpha01.*alpha=([\d.]+)"),
  ("0.10", D13 + r"A7_alpha10.*alpha=([\d.]+)"))
L("5.7", "Synthetic main, δ = 0.5, 115 of its 120 cells", ("0.5", "md:" + RS + r"#covers only the \d+ δ (\.\d+) cells"), ("115", _abl("A8_rf", "cells")), ("120", "py:delta05_cells"))
L("5.7", "It was stopped during the first cell of the slowest δ = 0.5 configuration (K = 10, IR = 200, 200 noise features). It therefore has 115 of the 120 δ = 0.5 cells, and the 5 replicates",
  ("0.5", "md:" + RS + r"#covers only the \d+ δ (\.\d+) cells"), ("10", "md:" + RS + r"#replicates of K = (\d+), IR"), ("200", "md:" + RS + r"#IR = (\d+), noise = \d+\)"),
  ("200", "md:" + RS + r"#IR = \d+, noise = (\d+)\)"), ("115", _abl("A8_rf", "cells")), ("120", "py:delta05_cells"), ("0.5", "md:" + RS + r"#covers only the \d+ δ (\.\d+) cells"),
  ("5", SYN + r"GRID_REPLICATES = (\d+)"))
L("5.7", "Stability across the 10 outer folds", ("10", "py:outer_folds"))
L("5.7", "Folds: repeat 0, folds 0–4", ("0", "md:analysis/retiming/PLAN.md#\\| Folds \\| Repeat (\\d+), folds"),
  ("0", "md:analysis/retiming/PLAN.md#\\| Folds \\| Repeat \\d+, folds (\\d+)–"), ("4", "md:analysis/retiming/PLAN.md#\\| Folds \\| Repeat \\d+, folds \\d+–(\\d+)"))
L("5.7", "8 threads for every method", ("8", "md:analysis/retiming/PLAN.md#\\| Threads \\| (\\d+) for every method"))
L("5.8", "Python 3.11, scikit-learn 1.9.1 [Pedregosa et al. 2011], XGBoost 3.2.0, SHAP 0.51.0 and statsmodels 0.15.0 [Seabold & Perktold 2010] ran on one laptop with an Intel Core i7-11800H (8 cores). The benchmark ran on the CPU with 4 threads per process. The nonlinear design and A7 ran XGBoost and TreeSHAP on the laptop's NVIDIA RTX 3070 GPU",
  ("3.11", "md:ENVIRONMENT.md#Python ([\\d.]+);"), ("1.9.1", REQ + r"scikit-learn==([\d.]+)"), ("3.2.0", REQ + r"xgboost==([\d.]+)"),
  ("0.51.0", REQ + r"shap==([\d.]+)"), ("0.15.0", "code:analysis/audit/lock/cs-svf_pip_freeze.txt#^statsmodels==([\d.]+)"), ("8", "md:analysis/retiming/PLAN.md#i7-11800H, (\\d+) cores"),
  ("4", "md:scripts/queues/queue_full.ps1#--n-jobs (\\d+)"), ("3070", "md:ENVIRONMENT.md#RTX (\\d+)"))


@py("outer_folds")
def _of(R):
    a = R.get(SP + r"N_FOLDS = (\d+)")[0]; b = R.get(SP + r"N_REPEATS = (\d+)")[0]
    return a * b, "cssvf/splits.py N_FOLDS x N_REPEATS"


@py("delta05_cells")
def _d05(R):
    return _smc(R)[0] / 3 * 2 / 3, "main grid cells / 3 deltas x 2/3 (noise 20 and 200 only)"

# ---- Section 6.1
Q01, Q05, Q20 = ("code:cssvf/thresholds.py#Q_GRID = \\(([\\d.]+),", "code:cssvf/thresholds.py#Q_GRID = \\([\\d.]+, ([\\d.]+),",
                 "code:cssvf/thresholds.py#Q_GRID = \\([\\d.]+, [\\d.]+, ([\\d.]+)\\)")
TIE = FA + r"TIE = ([\d.]+)"
L("6.1", "(Friedman, all p < 1e-7;", ("1e-7", "py:friedman_pmax", {"cmp": "lt"}))
L("6.1", "14 in the matched-size family and 22 in the own-size family", ("14", "py:holm_matched_members"), ("22", "py:holm_own_members"))
L("6.1", "it scored higher than 11 of the 14 matched-size comparators on both endpoints", ("11", "py:rf_sig_both"), ("14", "py:holm_matched_members"))
L("6.1", "(Holm p .000–.034)", (".000", "py:rf_sig_all_pmin"), (".034", "py:rf_sig_all_pmax"))
L("6.1", "higher than Powershap in 5 of 6 classifier-endpoint cells (Holm p ≤ .005)", ("5", "py:ps045_sig_n"),
  ("6", "count(csv:analysis/audit/powershap_shap045_compare.csv?#metric)"), (".005", "py:ps045_sig_max", {"cmp": "le"}))
L("6.1", "higher than Shap-select in all 6 cells (Holm p .005–.044)", ("6", "py:sig_shap_select_n"),
  (".005", "py:sig_shap_select_min"), (".044", "py:sig_shap_select_max"))
L("6.1", "uses the 13 datasets on which Shap-select completed all 10 folds (Section 5.6) and is one of the 22 comparators",
  ("13", "py:shap_select_complete"), ("10", "py:outer_folds"), ("22", "py:holm_own_members"))
L("6.1", "P(CS-SVF better) was ≥ .975 for macro-F1 but .744–.845 for balanced accuracy", (".975", "py:bay_ps_mf_min", {"cmp": "ge"}),
  (".744", "py:bay_ps_ba_min"), (".845", "py:bay_ps_ba_max"))
L("6.1", "(median retained fraction .28 against .63; Supplement S4)", (".28", s6("H", "check", "powershap retained fraction", "regenerated")),
  (".63", s6("H", "check", "cs_svf_global retained fraction", "regenerated")))
L("6.1", "Shap-select did not complete on 9 of 22 datasets", ("9", "py:shap_select_excluded"), ("22", N22))
L("6.1", "A sensitivity arm with a 50% validation share, on 8 of the datasets where it completed, improved Shap-select by a median of about .055",
  ("50", XB + r"validation share (\d+)% instead"), ("8", "py:ss_val50_n"), (".055", "py:val50_gain_med", {"cmp": "approx"}))
L("6.1", "With a ROPE of .01 (Figure 2)", (".01", FA + r"for rope in \(([\d.]+),"))
L("6.1", "P(ROPE) was ≥ .970 against own-size SHAP top-k and ≥ .994 against matched-size", (".970", "py:bay_own_min", {"cmp": "ge"}),
  (".994", "py:bay_eq_min", {"cmp": "ge"}))
L("6.1", "P(ROPE) was .978 and .997 with XGBoost (macro-F1, balanced accuracy) and .999 and .998 with random forest",
  (".978", bay("all", "xgb", "macro_f1", "P_rope")), (".997", bay("all", "xgb", "balanced_acc", "P_rope")),
  (".999", bay("all", "rf", "macro_f1", "P_rope")), (".998", bay("all", "rf", "balanced_acc", "P_rope")))
L("6.1", "With logistic regression it was .894 and .916, below 0.95. At ROPE .02 it rose to .989 and .994; at .005 it fell to .778 and .756",
  (".894", bay("all", "lr", "macro_f1", "P_rope")), (".916", bay("all", "lr", "balanced_acc", "P_rope")),
  (".02", FA + r"for rope in \([\d.]+, [\d.]+, ([\d.]+)\)"),
  (".989", bay("all", "lr", "macro_f1", "P_rope", .02)), (".994", bay("all", "lr", "balanced_acc", "P_rope", .02)),
  (".005", FA + r"for rope in \([\d.]+, ([\d.]+),"),
  (".778", bay("all", "lr", "macro_f1", "P_rope", .005)), (".756", bay("all", "lr", "balanced_acc", "P_rope", .005)))
L("6.1", "(|difference| ≤ .005 is a tie; Table 8)", (".005", TIE))
L("6.1", "most datasets were ties (9–18 and 17–20 of 22)", ("9", "py:wtl_own_ties_min"), ("18", "py:wtl_own_ties_max"),
  ("17", "py:wtl_eq_ties_min"), ("20", "py:wtl_eq_ties_max"), ("22", N22))
L("6.1", "CS-SVF won 11–16 datasets and lost 0–3", ("11", "py:wtl_ps_wins_min"), ("16", "py:wtl_ps_wins_max"),
  ("0", "py:wtl_ps_losses_min"), ("3", "py:wtl_ps_losses_max"))
L("6.1", "(for example 3 wins, 15 ties and 4 losses for XGBoost macro-F1)", ("3", f"csv:{WTL}?vs=l1_lr&classifier=xgb&metric=macro_f1#wins"),
  ("15", f"csv:{WTL}?vs=l1_lr&classifier=xgb&metric=macro_f1#ties"), ("4", f"csv:{WTL}?vs=l1_lr&classifier=xgb&metric=macro_f1#losses"))
L("6.1", "Table 8 lists every loss below −.005 (Supplement S6). GCM accounts for the most (12 of 61), followed by wine-quality-red (9) and allbp (8)",
  ("−.005", TIE, {"absval": True}), ("12", "py:losses_GCM"), ("61", "py:losses_total"),
  ("9", "py:losses_wine-quality-red"), ("8", "py:losses_allbp", {"occ": 2}))
L("6.1", "On the 17 other datasets the mean differences from all features were near zero (−.001 to +.002), although individual datasets lost up to .026",
  ("17", "py:nonpilot_n"), ("−.001", "py:loss_all_nonpilot_min"), ("+.002", "py:loss_all_nonpilot_max"),
  (".026", "py:loss_all_nonpilot_worst", {"absval": True}))
L("6.1", "On the 17 datasets with an imbalance ratio above 3, where minority recall is recorded, CS-SVF and all features differed by a median of 0 with XGBoost and logistic regression and +.003 with random forest (raw p .013)",
  ("17", "py:minority_n"), ("3", "md:" + RS + r"#the \d+ with IR ≤ (\d+) have none"),
  ("0", "md:" + RS + r"#- xgb: [\d.]+ vs [\d.]+ \(n = \d+\); median difference \+?(-?[\d.]+)"),
  ("+.003", "md:" + RS + r"#- rf: [\d.]+ vs [\d.]+ \(n = \d+\); median difference \+?(-?[\d.]+)"),
  (".013", "md:" + RS + r"#- rf: .*raw Wilcoxon p ([\d.]+)"))

# ---- 6.2
L("6.2", "was .630 (IQR .311–.948). It was .207 on the four wide datasets (p ≥ 300) and .826 on the other 18",
  (".630", "md:" + RS + r"#median over folds:\*\* median ([\d.]+)"), (".311", "md:" + RS + r"#IQR ([\d.]+)–[\d.]+\.\n"),
  (".948", "md:" + RS + r"#IQR [\d.]+–([\d.]+)\.\n"), (".207", "py:rf_wide_median"),
  ("300", "md:" + RS + r"#Wide datasets \(p ≥ (\d+), 4\)"), (".826", "py:rf_other_median"), ("18", "py:other_n"))
L("6.2", "+.000, +.001 and −.000 macro-F1 for XGBoost, random forest and logistic regression",
  ("+.000", "md:" + RS + r"#^\| xgb \| ([+-][\d.]+) \|"), ("+.001", "md:" + RS + r"#^\| rf \| ([+-][\d.]+) \|"),
  ("−.000", "md:" + RS + r"#^\| lr \| ([+-][\d.]+) \|"))
L("6.2", "Three, one and four datasets lost more than .01", (".01", "md:" + RS + r"#Datasets losing more than (\.01)"))
L("6.2", "The worst case was GCM (16,063 features, 190 instances), where CS-SVF kept about 33 features and lost .043, .042 and .141",
  ("16,063", f"csv:{DT}?name=GCM#p_encoded"), ("190", f"csv:{DT}?name=GCM#n"),
  ("33", s6("I", "t1", "cs_svf_global", "median_k"), {"cmp": "approx"}),
  (".043", s6("I", "t1", "cs_svf_global", "xgb"), {"absval": True}), (".042", s6("I", "t1", "cs_svf_global", "rf"), {"absval": True}),
  (".141", s6("I", "t1", "cs_svf_global", "lr"), {"absval": True}))
L("6.2", "two datasets lost more than .05: GCM and allbp", (".05", "md:" + RS + r"#\.\.\.more than (\.05)"))
L("6.2", "kept 804 features and lost little with XGBoost and random forest (+.001 and +.008), though it lost .048",
  ("804", s6("I", "t1", "shap_topk", "median_k")), ("+.001", s6("I", "t1", "shap_topk", "xgb")), ("+.008", s6("I", "t1", "shap_topk", "rf")),
  (".048", s6("I", "t1", "shap_topk", "lr"), {"absval": True}))
L("6.2", "At CS-SVF's size of 33 features it lost more than CS-SVF (−.075, −.086, −.159)", ("33", s6("I", "t1", "shap_topk@eq", "median_k")),
  ("−.075", s6("I", "t1", "shap_topk@eq", "xgb")), ("−.086", s6("I", "t1", "shap_topk@eq", "rf")), ("−.159", s6("I", "t1", "shap_topk@eq", "lr")))

# ---- 6.3
L("6.3", "Table 9 gives the Nogueira index across the 10 outer folds", ("10", "py:outer_folds"))
L("6.3", "**Table 9.** Selection stability across the 10 outer folds", ("10", "py:outer_folds"))
L("6.3", "a paired median difference of +.472 Nogueira, higher on 17 of 18 datasets (raw p < .001), and +.244 Jaccard (21 of 22)",
  ("+.472", "py:st_shap_topk_nogueira_median"), ("17", "py:st_shap_topk_nogueira_higher"), ("18", "py:st_shap_topk_nogueira_n"),
  (".001", "py:st_shap_topk_nogueira_p", {"cmp": "lt"}), ("+.244", "py:st_shap_topk_jaccard_median"),
  ("21", "py:st_shap_topk_jaccard_higher"), ("22", "py:st_shap_topk_jaccard_n"))
L("6.3", "(median k 27.5 for CS-SVF against 23 for SHAP top-k; retained fraction .630 against .555)",
  ("27.5", s6("J", "t1", "overall", "k_cs_svf_global")), ("23", s6("J", "t1", "overall", "k_shap_topk")),
  (".630", s6("J", "t1", "overall", "frac_cs_svf_global")), (".555", s6("J", "t1", "overall", "frac_shap_topk")))
L("6.3", "On the four wide datasets SHAP top-k kept about twice as many (median k 166 against 73)",
  ("166", s6("J", "t1", "wide", "k_shap_topk")), ("73", s6("J", "t1", "wide", "k_cs_svf_global")))
L("6.3", "for example 26 to 98 features on dermatology and 3 to 54 on allbp", ("26", _fks("dermatology", "k_own_min")),
  ("98", _fks("dermatology", "k_own_max")), ("3", _fks("allbp", "k_own_min")), ("54", _fks("allbp", "k_own_max")))
L("6.3", "(reproducing all 440 stored subsets exactly)", ("440", _fk(r"Reproducibility: (\d+) of \d+ stored")))
L("6.3", "raised its Nogueira index by a paired median of +.351, which is 0.76 of CS-SVF's gap on the same 17 datasets (rule: at least 0.50)",
  ("+.351", _fk(r"paired median of \+([\d.]+); the cs_svf_global")), ("0.76", _fk(r"Ratio ([\d.]+) \(threshold")),
  ("17", _fk(r"\*\*Decision rule \(n (\d+) datasets\)")), ("0.50", _fk(r"\(threshold ([\d.]+)\)")))
L("6.3", "+.081 against SHAP top-k at its median own size (12 higher, 4 lower, raw p .13) and +.015 at CS-SVF's median size (10 higher, 5 lower, raw p .048)",
  ("+.081", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_own: n \d+; paired median \+([\d.]+)")),
  ("12", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_own: .*higher/lower (\d+)/")),
  ("4", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_own: .*higher/lower \d+/(\d+)")),
  (".13", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_own: .*raw p ([\d.e-]+)")),
  ("+.015", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_cs: n \d+; paired median \+([\d.]+)")),
  ("10", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_cs: .*higher/lower (\d+)/")),
  ("5", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_cs: .*higher/lower \d+/(\d+)")),
  (".048", _fk(r"Nogueira, cs_svf_global minus shap_topk_fixk_cs: .*raw p ([\d.e-]+)")))
L("6.3", "a paired median of +.017 Nogueira (13 higher, 2 lower, raw p .008) and +.012 Jaccard (raw p .012), with medians of .801 and .792",
  ("+.017", "py:st_shap_topk@eq_nogueira_median"), ("13", "py:st_shap_topk@eq_nogueira_higher"), ("2", "py:st_shap_topk@eq_nogueira_lower"),
  (".008", "py:st_shap_topk@eq_nogueira_p"), ("+.012", "py:st_shap_topk@eq_jaccard_median"), (".012", "py:st_shap_topk@eq_jaccard_p"),
  (".801", f"median(csv:{STB}?sel=cs_svf_global&nogueira>-9#nogueira)"), (".792", f"median(csv:{STB}?sel=shap_topk@eq&nogueira>-9#nogueira)"))
L("6.3", "Boruta (paired median −.064 Nogueira, 3 higher and 12 lower)", ("−.064", "py:st_boruta_nogueira_median"),
  ("3", "py:st_boruta_nogueira_higher"), ("12", "py:st_boruta_nogueira_lower"))
L("6.3", "(paired median .000, 8 higher and 9 lower, raw p .85) and was ahead on Jaccard (+.055, 12 higher and 7 lower, raw p .040)",
  (".000", "py:st_powershap_nogueira_median"), ("8", "py:st_powershap_nogueira_higher"), ("9", "py:st_powershap_nogueira_lower"),
  (".85", "py:st_powershap_nogueira_p"), ("+.055", "py:st_powershap_jaccard_median"), ("12", "py:st_powershap_jaccard_higher"),
  ("7", "py:st_powershap_jaccard_lower"), (".040", "py:st_powershap_jaccard_p"))
L("6.3", "per-class median Nogueira index was .763, and of the smallest class's index .714. On GCM (190 instances, 14 classes) the per-class median was .473",
  (".763", "py:perclass_median"), (".714", "py:perclass_smallest"), ("190", f"csv:{DT}?name=GCM#n"), ("14", f"csv:{DT}?name=GCM#K"),
  (".473", "py:perclass_gcm"))


def _rfa(f):
    def g(R):
        d = R.csv(W); d = d[(d.family == "matched size") & (d.classifier == "rf") & (d.p_holm < .05)]
        both = d.groupby("vs").size(); d = d[d.vs.isin(both[both == 2].index)]
        return getattr(d.p_holm, f)(), W + f" ({f} Holm p over the rf matched-size comparators significant on both endpoints)"
    return g


PY["rf_sig_all_pmin"], PY["rf_sig_all_pmax"] = _rfa("min"), _rfa("max")

# ---- 6.4 synthetic
def g6(row, col):
    return s6("G", "t1", row, col)


def e6(item):
    return s6("E", "check", item, "regenerated")


L("Comparison with baselines", "At matched size and q = .05 (mean 18.8 features, 360 cells), CS-SVF recovered .505 of the smallest class's own block, with 1.81 noise features selected. SHAP top-k recovered .409 (2.99 noise), gain .444 (6.91) and mRMR .301 (4.13); CS-SVF scored higher than SHAP top-k in 119 cells and lower in 38. ANOVA recovered .509 (1.58 noise), slightly ahead of CS-SVF (52 cells higher, 60 lower)",
  (".05", Q05), ("18.8", g6("cs_svf_global", "size")), ("360", "py:synthetic_ablation_cells"),
  (".505", g6("cs_svf_global", "smallest")), ("1.81", g6("cs_svf_global", "noise")), (".409", g6("shap_topk", "smallest")),
  ("2.99", g6("shap_topk", "noise")), (".444", g6("gain", "smallest")), ("6.91", g6("gain", "noise")), (".301", g6("mrmr", "smallest")),
  ("4.13", g6("mrmr", "noise")), ("119", g6("shap_topk", "cs_higher")), ("38", g6("shap_topk", "cs_lower")),
  (".509", g6("anova", "smallest")), ("1.58", g6("anova", "noise")), ("52", g6("anova", "cs_higher")), ("60", g6("anova", "cs_lower")))
L("Class contrast against", "lowered recovery of the smallest class's own block in the global subset from .461 to .244, from .505 to .283 and from .608 to .393 at q = .01, .05 and .20 (Figure 5). The contrast was higher in 179 to 188 of the 360 cells and lower in 6 to 16. In the per-class union, recovery was .498 against .319, .581 against .378 and .704 against .492. The contrast selected 0.9 to 1.6 more noise features",
  (".461", e6("global q 0.01 contrast")), (".244", e6("global q 0.01 raw")), (".505", e6("global q 0.05 contrast")),
  (".283", e6("global q 0.05 raw")), (".608", e6("global q 0.2 contrast")), (".393", e6("global q 0.2 raw")),
  (".01", Q01), (".05", Q05), (".20", Q20), ("179", e6("global, contrast higher: lowest over q")),
  ("188", e6("global, contrast higher: highest over q")), ("360", "py:synthetic_ablation_cells"),
  ("6", e6("global, contrast lower: lowest over q")), ("16", e6("global, contrast lower: highest over q")),
  (".498", e6("per-class q 0.01 contrast")), (".319", e6("per-class q 0.01 raw")), (".581", e6("per-class q 0.05 contrast")),
  (".378", e6("per-class q 0.05 raw")), (".704", e6("per-class q 0.2 contrast")), (".492", e6("per-class q 0.2 raw")),
  ("0.9", e6("global noise difference: lowest")), ("1.6", e6("global noise difference: highest")))
L("Class contrast against", "the contrast's gain was +.17, +.19 and +.25 over all points, and +.16, +.19 and +.22 on interpolated points only, that is, within the raw arm's observed noise range. At matched size (top |U| features) it was .58 against .37 at q = .05. Without the contrast, the per-class fallback fired in at least one class in 25% of cells",
  ("+.17", e6("global q 0.01 matched-noise gain")), ("+.19", e6("global q 0.05 matched-noise gain")), ("+.25", e6("global q 0.2 matched-noise gain")),
  ("+.16", e6("global q 0.01 matched-noise gain, interpolated only")), ("+.19", e6("global q 0.05 matched-noise gain, interpolated only")),
  ("+.22", e6("global q 0.2 matched-noise gain, interpolated only")), (".58", e6("matched size q .05 contrast")),
  (".37", e6("matched size q .05 raw")), (".05", Q05), ("25", e6("raw fallback rate"), {"scale": 100}))
L("Class contrast against", "the contrast was neutral for accuracy (median macro-F1 difference 0 for every classifier) and gave similar global subsets (median Jaccard .87). It helped only on GCM. Without the contrast, the fallback fired in 79 of 1,380 class-folds",
  ("0", "py:real_raw_median_maxabs"),
  (".87", s6("F", "check", "median Jaccard", "regenerated")), ("79", s6("F", "check", "raw fallback, class-folds", "regenerated")),
  ("1,380", s6("F", "check", "raw fallback, denominator", "regenerated")))
L("Signed against absolute", "lowered smallest-class own-block recovery by .054 on the main design and by .004 on the sign-flip design, and added .59 and .61 noise features (paired within cell, method and q; 360 cells each)",
  (".054", s6("C", "check", "main, all methods: smallest", "regenerated"), {"absval": True}),
  (".004", s6("C", "check", "sign-flip, all methods: smallest", "regenerated"), {"absval": True}),
  (".59", s6("C", "check", "main, all methods: noise", "regenerated")), (".61", s6("C", "check", "sign-flip, all methods: noise", "regenerated")),
  ("360", "py:synthetic_ablation_cells"))
L("Sign-flip stress test", "fell from .43–.62 on matching cells without the flip to .04–.19, while overall signal recall fell only by .06–.07",
  (".43", s6("B", "t2", "0.01", "min_class_own_recall_noflip")), (".62", s6("B", "t2", "0.2", "min_class_own_recall_noflip")),
  (".04", s6("B", "t2", "0.01", "min_class_own_recall_flip")), (".19", s6("B", "t2", "0.2", "min_class_own_recall_flip")),
  (".06", s6("B", "check", "signal drop, lowest over q", "regenerated")), (".07", s6("B", "check", "signal drop, highest over q", "regenerated")))
L("Class weighting", "recovered less of the smallest class than equal weights at q ≤ .05 when IR ≥ 50, for example .41 against .44 at IR = 200 and q = .05",
  (".05", Q05), ("50", SYN + r"GRID_IR = \(\d+, \d+, (\d+),"), (".41", s6("A", "check", "IR 200 q.05 prior smallest", "regenerated")),
  (".44", s6("A", "check", "IR 200 q.05 equal smallest", "regenerated")), ("200", SYN + r"GRID_IR = \(\d+, \d+, \d+, (\d+)\)"), (".05", Q05))
L("Class weighting", "Removing them raised smallest-class own-block recovery by .082 and signal recall by .024 (p < 1e-9), with 0.9 more noise features and slightly larger subsets. On the five pilot datasets the change was within ±.006 macro-F1",
  (".082", _abl("A5_unbalanced", "min_class_own_recall_delta")), (".024", _abl("A5_unbalanced", "signal_recall_delta")),
  ("1e-9", f"max(csv:{F}ablations_synthetic.csv?variant=A5_unbalanced#min_class_own_recall_p)", {"cmp": "lt"}),
  ("0.9", _abl("A5_unbalanced", "n_noise_selected_delta")), ("±.006", "py:pil_unbalanced_absmax"))
L("Per-class against global", "+.010, +.004 and +.014 at q = .01, .05 and .20), with most cells tied", ("+.010", s6("C", "t3", "main / 0.01", "mean_diff")),
  ("+.004", s6("C", "t3", "main / 0.05", "mean_diff")), ("+.014", s6("C", "t3", "main / 0.2", "mean_diff")), (".01", Q01), (".05", Q05), (".20", Q20))
L("Per-class against global", "On the sign-flip design the two were tied for K ≥ 6 at q = .20 (+.00)", ("6", SYN + r"GRID_K = \(\d+, (\d+),"),
  (".20", Q20), ("+.00", s6("C", "check", "sign-flip q .20 K 6 mean difference", "regenerated")))
L("Per-class against global", "never beat the global ranking cut at the same size by .01 macro-F1", (".01", f"max(csv:{F}pilot_rules.csv?item=rule_b_max_U_minus_rank_eq#value)", {"cmp": "lt", "note": "largest Mode U minus cs_svf_rank@eq difference on the pilot is below .01"}))
L("False selections", "At the nominal BH level q = .05, the mean empirical FDP over the cells of each setting was .037 with 20 noise features and .176 with 200. With 200 noise features it exceeded q by more than two standard errors in 28 of 36 configurations; with 20 noise features, in 0 of 36",
  (".05", Q05), (".037", s6("D", "t1", "0.05 / 20", "mean_fdp")), ("20", SYN + r"GRID_NOISE = \((\d+),"), (".176", s6("D", "t1", "0.05 / 200", "mean_fdp")),
  ("200", SYN + r"GRID_NOISE = \(\d+, (\d+),"), ("200", SYN + r"GRID_NOISE = \(\d+, (\d+),"), ("28", s6("D", "t1", "0.05 / 200", "above_q_2se")),
  ("36", s6("D", "t1", "0.05 / 200", "configs")), ("20", SYN + r"GRID_NOISE = \((\d+),"), ("0", s6("D", "t1", "0.05 / 20", "above_q_2se")),
  ("36", s6("D", "t1", "0.05 / 20", "configs")))


def nl(block, q, col):
    return f"csv:{F}c029_decision_rule.csv?block=min_{block}&q={q}#{col}"


L("Nonlinear design", "On the nonlinear design (240 cells, 5 replicates per configuration; Section 5.2)", ("240", "py:nonlinear_cells"),
  ("5", NL + r"for r in range\((\d+)\)"))
L("Nonlinear design", "higher on variance-shift features (+.071, +.125 and +.154 at q = .01, .05 and .20; p .024, < .001 and < .001) but lower on interaction features (−.060, −.077 and −.077) and on linear mean shifts (−.200, −.167 and −.142)",
  ("+.071", nl("V", .01, "delta")), ("+.125", nl("V", .05, "delta")), ("+.154", nl("V", .2, "delta")), (".01", Q01), (".05", Q05), (".20", Q20),
  (".024", nl("V", .01, "p")), (".001", nl("V", .05, "p"), {"cmp": "lt"}), (".001", nl("V", .2, "p"), {"cmp": "lt"}),
  ("−.060", nl("I", .01, "delta")), ("−.077", nl("I", .05, "delta")), ("−.077", nl("I", .2, "delta")),
  ("−.200", nl("L", .01, "delta")), ("−.167", nl("L", .05, "delta")), ("−.142", nl("L", .2, "delta")))
L("Nonlinear design", "Boruta found more variance-shift features (.450 against .292 at q = .05)",
  (".450", "md:" + RS + r"#^\| boruta \| own \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|"),
  (".292", "md:" + RS + r"#^\| cs_svf_global \| own \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|"), (".05", Q05))

# ---- 6.5
L("6.5", "(360 cells, q = .05, raw paired Wilcoxon, descriptive)", ("360", "py:synthetic_ablation_cells"), (".05", Q05))
L("6.5", "lowered smallest-class own-block recovery by .075 and .256. The 75th percentile also added 16 noise features. On the pilot datasets, macro-F1 fell by .016 to .042 (75th) and .124 to .174 (90th)",
  (".075", _abl("A3_pct75", "min_class_own_recall_delta"), {"absval": True}), (".256", _abl("A3_pct90", "min_class_own_recall_delta"), {"absval": True}),
  ("16", _abl("A3_pct75", "n_noise_selected_delta")), (".016", "py:pil_pct75_max", {"absval": True}), (".042", "py:pil_pct75_min", {"absval": True}),
  (".124", "py:pil_pct90_max", {"absval": True}), (".174", "py:pil_pct90_min", {"absval": True}))
L("6.5", "Without cross-fitting, recovery fell by .044 (p .001). On the pilot datasets macro-F1 changed by −.005 to +.006",
  (".044", _abl("A4_insample", "min_class_own_recall_delta"), {"absval": True}), (".001", _abl("A4_insample", "min_class_own_recall_p")),
  ("−.005", "py:pil_insample_min"), ("+.006", "py:pil_insample_max"))
L("6.5", "B = 5 lowered recovery by .075. B = 20 raised it by .096, with 2.0 more noise features", ("5", D13 + r"n_resamples=(\d+)\)\)"),
  (".075", _abl("A7_B5", "min_class_own_recall_delta"), {"absval": True}), ("20", D13 + r"A7_B20.*n_resamples=(\d+)"),
  (".096", _abl("A7_B20", "min_class_own_recall_delta")), ("2.0", _abl("A7_B20", "n_noise_selected_delta")))
L("6.5", "N_E = 200 or 1,000 changed nothing (|Δ| ≤ .004)", ("200", D13 + r"A7_NE200.*n_explain_per_class=(\d+)"),
  ("1,000", D13 + r"A7_NE1000.*n_explain_per_class=(\d+)"), (".004", "py:ne_absmax", {"cmp": "le"}))
L("6.5", "α = .01 changed recovery by −.024 (p .01) and α = .10 by +.030, with 0.4 more noise features",
  (".01", D13 + r"A7_alpha01.*alpha=([\d.]+)"), ("−.024", _abl("A7_alpha01", "min_class_own_recall_delta")),
  (".01", _abl("A7_alpha01", "min_class_own_recall_p")), (".10", D13 + r"A7_alpha10.*alpha=([\d.]+)"),
  ("+.030", _abl("A7_alpha10", "min_class_own_recall_delta")), ("0.4", _abl("A7_alpha10", "n_noise_selected_delta")))
L("6.5", "On 115 of the 120 cells with δ = .5, recovery rose by .162 and signal recall by .074, with 3.3 more noise features. A8 covers only δ = .5",
  ("115", _abl("A8_rf", "cells")), ("120", "py:delta05_cells"), (".5", "md:" + RS + r"#covers only the \d+ δ (\.\d+) cells"),
  (".162", _abl("A8_rf", "min_class_own_recall_delta")), (".074", _abl("A8_rf", "signal_recall_delta")),
  ("3.3", _abl("A8_rf", "n_noise_selected_delta")), (".5", "md:" + RS + r"#covers only the \d+ δ (\.\d+) cells"))

# ---- 6.6, 6.7
L("6.6", "class-folds (184 classes over the 22 datasets, 10 folds each)", ("184", f"sum(csv:{DT}?#K)"), ("22", "py:n_datasets"), ("10", "py:outer_folds"))
L("6.6", "in the per-class layer and 0 of 220 folds in the global subset. Early stopping of the surrogate was skipped in 100 of the 4,400 surrogate fits (2.3%)",
  ("0", "md:" + RS + r"#could apply\): (\d+) of"), ("220", "md:" + RS + r"#could apply\): \d+ of (\d+)\."),
  ("100", f"csv:{F}raw_counts.csv?item=early_stopping_skipped#value"), ("4,400", f"csv:{F}raw_counts.csv?item=surrogate_fits#value"),
  ("2.3", "py:es_share", {"scale": 100}))
L("6.7", "its median selection time on letter was 618 seconds, compared with 80 seconds for SHAP top-k, 177 for Powershap and 8 to 10 for Boruta and mRMR (Table 11). On GCM it took 281 seconds, against 1,316 for Powershap",
  ("618", _rt("letter", "cs_svf_global")), ("80", _rt("letter", "shap_topk")), ("177", _rt("letter", "powershap")),
  ("8", _rt("letter", "boruta")), ("10", _rt("letter", "mrmr")), ("281", _rt("GCM", "cs_svf_global")), ("1,316", _rt("GCM", "powershap")))
L("6.7", "reproduced its benchmark subset in 24 of 25 folds", ("24", "py:retime_same"), ("25", "py:retime_compared"))


@py("real_raw_median_maxabs")
def _rrm(R):
    v = [abs(R.get(s6("F", "check", f"{c} median", "regenerated"))[0]) for c in ("xgb", "rf", "lr")]
    return max(v), "section6_values.csv F check (largest |median| over classifiers)"

# ---- table captions (inside "# Tables") and figure captions
L("Tables", "**Table 2.** The 22 OpenML datasets after cleaning", ("22", N22))
L("Tables", "counts classes with fewer than 10 instances removed", ("10", DS + r"MIN_CLASS_SIZE = (\d+)"))
L("Tables", "(a) Matched size, k = |S|, 22 datasets. (b) Own size, 22 datasets except Shap-select (13).",
  ("22", f"max(csv:{W}?family=matched size#n)"), ("22", f"max(csv:{W}?family=own size#n)"), ("13", "py:shap_select_complete"))
L("Tables", "ROPE ±.01, 22 datasets.", ("±.01", FA + r"for rope in \(([\d.]+),"), ("22", f"max(csv:{BAY}?rope=0.01#n)"))
L("Tables", "Sensitivity results at ROPE .005 and .02", (".005", FA + r"for rope in \([\d.]+, ([\d.]+),"),
  (".02", FA + r"for rope in \([\d.]+, [\d.]+, ([\d.]+)\)"))
L("Tables", "**Table 8.** Wins, ties and losses of CS-SVF on 22 datasets (Section 6.1), with a tie at |difference| ≤ .005.",
  ("22", N22), (".005", TIE))
L("Tables", "(b) Every loss below −.005, as dataset and difference (CS-SVF minus comparator); 61 in total.",
  ("−.005", TIE, {"absval": True}), ("61", "py:losses_total"))
L("Tables", "(b) Losses below −.005", ("−.005", TIE, {"absval": True}))
L("Tables", "on the synthetic main design (Section 6.5), q = .05.", (".05", Q05))
L("Tables", "over folds 0–4 of repeat 0, one process at a time on an otherwise idle laptop with 8 threads per method",
  ("0", "md:analysis/retiming/PLAN.md#\\| Folds \\| Repeat \\d+, folds (\\d+)–"), ("4", "md:analysis/retiming/PLAN.md#\\| Folds \\| Repeat \\d+, folds \\d+–(\\d+)"),
  ("0", "md:analysis/retiming/PLAN.md#\\| Folds \\| Repeat (\\d+), folds"), ("8", "md:analysis/retiming/PLAN.md#\\| Threads \\| (\\d+) for every method"))
L("Figure captions", "In each of B = 10 resamples", ("10", CS + r"n_resamples: int = (\d+)"))
L("Figure captions", "**Figure 2. Bayesian analysis with a post hoc ROPE on 22 datasets", ("22", N22))
L("Figure captions", "lies within a ROPE of ±.01", ("±.01", FA + r"for rope in \(([\d.]+),"))
L("Figure captions", "The horizontal axis is truncated at .87", (".87", "code:figures/make_figures.py#ax\\.set_xlim\\((\\.\\d+), 1\\.003\\)"))
L("Figure captions", "the four wide datasets (p ≥ 300)", ("300", "md:" + RS + r"#Wide datasets \(p ≥ (\d+), 4\)"))
L("Figure captions", "The shaded band denotes the ±.01 ROPE", ("±.01", FA + r"for rope in \(([\d.]+),"))
L("Figure captions", "**Figure 4. Stability across the 10 outer folds", ("10", "py:outer_folds"))
L("Figure captions", "raised its index by a paired median of +.351, accounting for 0.76 of CS-SVF's advantage over own-size SHAP top-k on the same 17 datasets (pre-specified rule: at least 0.50)",
  ("+.351", _fk(r"paired median of \+([\d.]+); the cs_svf_global")), ("0.76", _fk(r"Ratio ([\d.]+) \(threshold")),
  ("17", _fk(r"\*\*Decision rule \(n (\d+) datasets\)")), ("0.50", _fk(r"\(threshold ([\d.]+)\)")))
L("Figure captions", "Means over 360 cells.", ("360", "py:synthetic_ablation_cells"))
L("Figure captions", "the contrast selected 0.9 to 1.6 more", ("0.9", e6("global noise difference: lowest")), ("1.6", e6("global noise difference: highest")))
L("Figure captions", "the contrast's recovery gain in the global subset at q = .01, .05 and .20 was +.17, +.19 and +.25 over all points, and +.16, +.19 and +.22 on interpolated points only",
  (".01", Q01), (".05", Q05), (".20", Q20), ("+.17", e6("global q 0.01 matched-noise gain")), ("+.19", e6("global q 0.05 matched-noise gain")), ("+.25", e6("global q 0.2 matched-noise gain")),
  ("+.16", e6("global q 0.01 matched-noise gain, interpolated only")), ("+.19", e6("global q 0.05 matched-noise gain, interpolated only")), ("+.22", e6("global q 0.2 matched-noise gain, interpolated only")))

# ---- Supplement
L("S1.", "(δ ∈ {0.5, 0.75, 1}, 20 instances in the smallest class)", ("0.5", SYN + r"GRID_DELTA = \(([\d.]+),"),
  ("0.75", SYN + r"GRID_DELTA = \([\d.]+, ([\d.]+),"), ("1", SYN + r"GRID_DELTA = \([\d.]+, [\d.]+, ([\d.]+)\)"), ("20", SYN + r"GRID_MIN_CLASS = (\d+)"))
L("S1.", "widened with 0.75 and 1.0", ("0.75", BL + r"F_GRID = \((?:[\d.]+, ){5}([\d.]+),"), ("1.0", BL + r"F_GRID = \((?:[\d.]+, ){6}([\d.]+)\)"))
L("S1.", "A8 restricted to the δ = 0.5 block", ("0.5", "md:" + RS + r"#covers only the \d+ δ (\.\d+) cells"))
L("S2.", "MID criterion [Peng et al. 2005] on features discretized into 10 bins, searched over the 500 features",
  ("10", BL + r"bins: int = (\d+)"), ("500", BL + r"MRMR_POOL = (\d+)"))
L("S2.", "10 neighbours, at most 1,000 sampled instances", ("10", BL + r"RELIEFF_NEIGHBORS = (\d+)"), ("1,000", BL + r"RELIEFF_MAX_SAMPLES = (\d+)"))
L("S2.", "class-balanced random forest with 200 trees and impurity importance, up to 100 iterations, and a two-sided binomial test at α = 0.01",
  ("200", BL + r"rf = RandomForestClassifier\(n_estimators=(\d+)"), ("100", BL + r"max_iter = (\d+)"), ("0.01", BL + r"alpha = ([\d.]+)"))
LK = "code:analysis/audit/lock/cs-svf_pip_freeze.txt#"
L("S2.", "Python 3.11, scikit-learn 1.9.1 [Pedregosa et al. 2011], XGBoost 3.2.0 [Chen & Guestrin 2016], SHAP 0.51.0 [Lundberg et al. 2020] and statsmodels 0.15.0 [Seabold & Perktold 2010]. Shap-select 0.1.2",
  ("3.11", "md:ENVIRONMENT.md#Python ([\\d.]+);"), ("1.9.1", LK + r"^scikit-learn==([\d.]+)"), ("3.2.0", LK + r"^xgboost==([\d.]+)"),
  ("0.51.0", LK + r"^shap==([\d.]+)"), ("0.15.0", LK + r"^statsmodels==([\d.]+)"), ("0.1.2", LK + r"^shap-select==([\d.]+)"))
L("S2.", "Intel Core i7-11800H (8 cores, 16 threads) and an NVIDIA RTX 3070 GPU. The benchmark ran on the CPU with 4 threads per process",
  ("8", "md:analysis/retiming/PLAN.md#i7-11800H, (\\d+) cores"), ("16", "md:analysis/retiming/PLAN.md#(\\d+) threads, CPU only"),
  ("3070", "md:ENVIRONMENT.md#RTX (\\d+)"), ("4", "md:scripts/queues/queue_full.ps1#--n-jobs (\\d+)"))
L("S2.", "The isolated re-timing used 8 threads per method", ("8", "md:analysis/retiming/PLAN.md#\\| Threads \\| (\\d+) for every method"))
L("5.3", "**Powershap** (package version 0.1.0.1", ("0.1.0.1", "md:ENVIRONMENT.md#Powershap ([\\d.]+) and"))
L("5.3", "**Shap-select** (package version 0.1.2", ("0.1.2", "md:ENVIRONMENT.md#shap-select ([\\d.]+) are installed"))
L("S4.", "for example a median of 9 against 47 features on dermatology and 3.5 against 50 on first-order-theorem-proving",
  ("9", f"csv:{F}section6_powershap_losses.csv?ds=dermatology#k_powershap"), ("47", f"csv:{F}section6_powershap_losses.csv?ds=dermatology#k_cs_svf_global"),
  ("3.5", f"csv:{F}section6_powershap_losses.csv?ds=first-order-theorem-proving#k_powershap"), ("50", f"csv:{F}section6_powershap_losses.csv?ds=first-order-theorem-proving#k_cs_svf_global"))
L("S5.", "we reran Shap-select with a 50% validation share instead of the default 20% on 8 of the datasets",
  ("50", XB + r"validation share (\d+)% instead"), ("20", XB + r"runs on the other (\d+)%"), ("8", "py:ss_val50_n"))
L("S5.", "The median macro-F1 gain over the default was .057, .054 and .060 (XGBoost, random forest, logistic regression); CS-SVF remained ahead by a median of .010, .015 and .009, and val50 beat it on at most 2 of the 8 datasets",
  (".057", "md:" + S6MD + r"#- xgb: median val50 minus default \+([\d.]+)"), (".054", "md:" + S6MD + r"#- rf: median val50 minus default \+([\d.]+)"),
  (".060", "md:" + S6MD + r"#- lr: median val50 minus default \+([\d.]+)"),
  (".010", "md:" + S6MD + r"#- xgb: .*val50 minus cs_svf_global -([\d.]+)"), (".015", "md:" + S6MD + r"#- rf: .*val50 minus cs_svf_global -([\d.]+)"),
  (".009", "md:" + S6MD + r"#- lr: .*val50 minus cs_svf_global -([\d.]+)"), ("2", "md:" + S6MD + r"#- xgb: .*beats cs_svf_global on (\d+) of"),
  ("8", "py:ss_val50_n"))
L("S5.", "The 8 datasets were described in the run log as the fastest; the stored default-arm times reproduce 6 of the 8",
  ("8", "py:ss_val50_n"), ("6", "md:" + S6MD + r"#; (\d+) of the 8 coincide"), ("8", "py:ss_val50_n"))
L("S6.", "(|difference| ≤ .005 is a tie; Table 8). Against own-size SHAP top-k, most datasets were ties (9 to 18 of 22",
  (".005", TIE), ("9", "py:wtl_own_ties_min"), ("18", "py:wtl_own_ties_max"), ("22", N22))
L("S6.", "more wins than losses for random forest (7 to 2 for macro-F1, 5 to 1 for balanced accuracy). Against matched-size SHAP top-k, 17 to 20 of 22 were ties. Against Powershap, CS-SVF won 11 to 16 datasets and lost 0 to 3",
  ("7", f"csv:{WTL}?vs=shap_topk&classifier=rf&metric=macro_f1#wins"), ("2", f"csv:{WTL}?vs=shap_topk&classifier=rf&metric=macro_f1#losses"),
  ("5", f"csv:{WTL}?vs=shap_topk&classifier=rf&metric=balanced_acc#wins"), ("1", f"csv:{WTL}?vs=shap_topk&classifier=rf&metric=balanced_acc#losses"),
  ("17", "py:wtl_eq_ties_min"), ("20", "py:wtl_eq_ties_max"), ("22", N22), ("11", "py:wtl_ps_wins_min"), ("16", "py:wtl_ps_wins_max"),
  ("0", "py:wtl_ps_losses_min"), ("3", "py:wtl_ps_losses_max"))
L("S6.", "for example 3 wins, 15 ties and 4 losses for XGBoost macro-F1, and 6 wins, 8 ties and 8 losses for logistic-regression balanced accuracy",
  ("3", f"csv:{WTL}?vs=l1_lr&classifier=xgb&metric=macro_f1#wins"), ("15", f"csv:{WTL}?vs=l1_lr&classifier=xgb&metric=macro_f1#ties"),
  ("4", f"csv:{WTL}?vs=l1_lr&classifier=xgb&metric=macro_f1#losses"), ("6", f"csv:{WTL}?vs=anova&classifier=lr&metric=balanced_acc#wins"),
  ("8", f"csv:{WTL}?vs=anova&classifier=lr&metric=balanced_acc#ties"), ("8", f"csv:{WTL}?vs=anova&classifier=lr&metric=balanced_acc#losses"))
L("S6.", "Nearly half of the 61 losses (difference below −.005) across these comparisons fall on three datasets: GCM 12, wine-quality-red 9 and allbp 8",
  ("61", "py:losses_total"), ("−.005", TIE, {"absval": True}), ("12", "py:losses_GCM"), ("9", "py:losses_wine-quality-red"), ("8", "py:losses_allbp"))
L("S6.", "GCM has the most against own-size SHAP top-k (6 of 20) and against the strongest non-Shapley method (6 of 30, with arrhythmia at 5)",
  ("6", "py:losses_own_shap_GCM"), ("20", "py:losses_own_shap"), ("6", "py:losses_nonshap_GCM"), ("30", "py:losses_nonshap"),
  ("5", "py:losses_nonshap_arr"))
L("S7.", "the raw arm gives one (noise, recall) point per q ∈ {.01, .05, .20}", (".01", Q01), (".05", Q05), (".20", Q20))
L("S7.", "this applied to 17%, 21% and 61% of global-subset points at q = .01, .05 and .20",
  ("17", s6("E", "t2", "global_equal / 0.01", "share_outside_range"), {"scale": 100}),
  ("21", s6("E", "t2", "global_equal / 0.05", "share_outside_range"), {"scale": 100}),
  ("61", s6("E", "t2", "global_equal / 0.2", "share_outside_range"), {"scale": 100}), (".01", Q01), (".05", Q05), (".20", Q20))
L("S7.", "reported on all points (+.17, +.19 and +.25) and on interpolated points only (+.16, +.19 and +.22)",
  ("+.17", e6("global q 0.01 matched-noise gain")), ("+.19", e6("global q 0.05 matched-noise gain")), ("+.25", e6("global q 0.2 matched-noise gain")),
  ("+.16", e6("global q 0.01 matched-noise gain, interpolated only")), ("+.19", e6("global q 0.05 matched-noise gain, interpolated only")), ("+.22", e6("global q 0.2 matched-noise gain, interpolated only")))
L("S7.", "Going from 20 to 200 noise features, CS-SVF's recovery fell from .55 to .46, SHAP top-k's from .48 to .34 and gain's from .55 to .34. At their own size, Boruta was the most conservative (0.94 noise features, mean size 15.1) and the inner-CV ranking methods selected 6.9 to 22.0 noise features",
  ("20", SYN + r"GRID_NOISE = \((\d+),"), ("200", SYN + r"GRID_NOISE = \(\d+, (\d+),"),
  (".55", s6("G", "t2", "cs_svf_global", "20")), (".46", s6("G", "t2", "cs_svf_global", "200")), (".48", s6("G", "t2", "shap_topk", "20")),
  (".34", s6("G", "t2", "shap_topk", "200")), (".55", s6("G", "t2", "gain", "20")), (".34", s6("G", "t2", "gain", "200")),
  ("0.94", s6("G", "t3", "boruta", "n_noise_selected")), ("15.1", s6("G", "t3", "boruta", "n_selected")),
  ("6.9", s6("G", "check", "inner-CV rankers' noise: lowest", "regenerated")), ("22.0", s6("G", "check", "inner-CV rankers' noise: highest", "regenerated")))
L("S7.", "On the 17 real datasets with a raw-attribution arm (Section 5.7), the contrast was neutral for accuracy: the median macro-F1 difference (raw minus contrast) was 0 for every classifier (p .80, .54, .49). The two global subsets were similar (median Jaccard .87). The contrast was more stable on 11 datasets and less stable on 4 (median Nogueira difference .017, p .073). It was clearly better only on GCM (+.044, +.037, +.018). The raw variant fell back to a single feature in 79 of 1,380 class-folds",
  ("17", f"count(csv:{F}section6_real_contrast_vs_raw.csv?#dataset)"), ("0", "py:real_raw_median_maxabs"),
  (".80", s6("F", "check", "xgb Wilcoxon p", "regenerated")), (".54", s6("F", "check", "rf Wilcoxon p", "regenerated")),
  (".49", s6("F", "check", "lr Wilcoxon p", "regenerated")), (".87", s6("F", "check", "median Jaccard", "regenerated")),
  ("11", s6("F", "check", "contrast more stable, datasets", "regenerated")), ("4", s6("F", "check", "raw more stable, datasets", "regenerated")),
  (".017", s6("F", "check", "Nogueira raw minus contrast, median", "regenerated"), {"absval": True}),
  (".073", s6("F", "check", "Nogueira p", "regenerated")), ("+.044", s6("F", "check", "GCM contrast minus raw, xgb", "regenerated")),
  ("+.037", s6("F", "check", "GCM contrast minus raw, rf", "regenerated")), ("+.018", s6("F", "check", "GCM contrast minus raw, lr", "regenerated")),
  ("79", s6("F", "check", "raw fallback, class-folds", "regenerated")), ("1,380", s6("F", "check", "raw fallback, denominator", "regenerated")))
L("S8.", "Per-class recovery of that block fell from .43 to .62 on matching cells without the flip to .04 to .19. Overall signal recall fell only by .06 to .07",
  (".43", s6("B", "t2", "0.01", "min_class_own_recall_noflip")), (".62", s6("B", "t2", "0.2", "min_class_own_recall_noflip")),
  (".04", s6("B", "t2", "0.01", "min_class_own_recall_flip")), (".19", s6("B", "t2", "0.2", "min_class_own_recall_flip")),
  (".06", s6("B", "check", "signal drop, lowest over q", "regenerated")), (".07", s6("B", "check", "signal drop, highest over q", "regenerated")))
_S8 = {"note": "single-fit sign-flip diagnosis (C-014 follow-up); its output is not in a tracked file"}
SFD = "analysis/audit/signflip_diagnostic.csv"
SFDC = "code:analysis/audit/signflip_diagnostic.py#"
L("S8.", "In a diagnostic on single fits (δ = 1, 20 noise features, 3 seeds for each of the 12 combinations of K and IR), the surrogate still recognized the flipped class (out-of-fold one-vs-rest AUC .71 to .94) but through the shared block, and its attributions to the flipped block fell below those of the strongest noise feature in 35 of 36 data sets",
  ("1", SFDC + r"DELTA, NOISE, REPS, FOLDS = ([\d.]+),"), ("20", SFDC + r"DELTA, NOISE, REPS, FOLDS = [\d.]+, (\d+),"),
  ("3", SFDC + r"DELTA, NOISE, REPS, FOLDS = [\d.]+, \d+, (\d+),"), ("12", "py:sfd_cells"),
  (".71", f"min(csv:{SFD}?sign_flip=True#auc_ovr)"), (".94", f"max(csv:{SFD}?sign_flip=True#auc_ovr)"),
  ("35", "py:sfd_own_below_noise"), ("36", f"count(csv:{SFD}?sign_flip=True#auc_ovr)"))


@py("sfd_cells")
def _(r):
    return len(r.csv(SFD)[["K", "ir"]].drop_duplicates()), SFD + " (K x IR settings)"


@py("sfd_own_below_noise")
def _(r):
    d = r.csv(SFD)
    d = d[d.sign_flip.astype(str) == "True"]
    return int((d.own_abs < d.noise_abs_max).sum()), SFD + " (flipped data sets where own block |c| < strongest noise |c|)"

L("S9.", "On GCM, both cutoffs kept 1,109 features, because more than 90% of its features have zero relevance, while on small datasets they kept 1 to 3",
  ("1,109", "md:" + RS + r"#GCM \d+ / (\d+) / \d+ /"), ("90", "md:" + RS + r"#more than (\d+)% of its features"),
  ("1", "md:" + RS + r"#percentile cutoffs keep (\d+)–\d+ features"), ("3", "md:" + RS + r"#percentile cutoffs keep \d+–(\d+) features"))
L("S9.", "On the full benchmark it lost to CS-SVF in 5 of 6 own-size cells (Holm)", ("5", "py:sig_cs_svf E_n"),
  ("6", f"count(csv:{W}?family=own size&vs=cs_svf E#p)"))
L("S9.", "(it was at least as good for 1 of 3 classifiers on the pilot). It kept far more features on GCM (a mean of 884 against 32)",
  ("1", f"csv:{F}pilot_rules.csv?item=rule_c_classifiers_rank_ge_global#value"), ("3", f"csv:{F}pilot_rules.csv?item=rule_c_classifiers#value"),
  ("884", f"csv:{F}pilot_rules.csv?item=gcm_mean_k_cs_svf_rank#value"), ("32", f"csv:{F}pilot_rules.csv?item=gcm_mean_k_cs_svf_global#value"))
PY["sig_cs_svf E_n"] = _sig_cells("cs_svf E", "n")


# ---------------------------------------------------------------- v7 additions (Nov 6): rule-5 fold-wise check, S5 exclusions
R5 = "analysis/audit/rule5_foldwise_check.csv"
SSS = F + "shap_select_status.csv"


def _r5(r):
    d = r.csv(R5)
    return d, d.groupby("dataset_id").identical.all()


@py("r5_datasets")
def _(r):
    return r.csv(R5).dataset_id.nunique(), R5 + " (datasets)"


@py("r5_folds")
def _(r):
    return len(r.csv(R5)), R5 + " (dataset-folds)"


@py("r5_same_ds")
def _(r):
    return int(_r5(r)[1].sum()), R5 + " (datasets identical on every fold)"


@py("r5_kdd_diff")
def _(r):
    d = r.csv(R5)
    return int((~d[d.dataset_id == 1113].identical).sum()), R5 + " (KDDCup99 folds that differ)"


@py("r5_kdd_folds")
def _(r):
    d = r.csv(R5)
    return int((d.dataset_id == 1113).sum()), R5 + " (KDDCup99 folds)"


def _ss_range(kind, col, agg):
    def f(r):
        d = r.csv(SSS)
        d = d[d[kind] == d.folds]
        return getattr(d[col], agg)(), f"{SSS} ({agg} {col} over datasets with all folds {kind})"
    return f


for _k in ("did_not_finish",):
    for _c in ("n", "p_encoded"):
        for _a in ("min", "max"):
            PY[f"ss_{_k}_{_c}_{_a}"] = _ss_range(_k, _c, _a)

L("5.1", "A post-hoc fold-wise audit (all 22 datasets, 220 folds)", ("22", "py:r5_datasets"), ("220", "py:r5_folds"))
L("5.1", "would drop the same columns on 21 of 22 datasets. The one exception is KDDCup99, where in 5 of 10 folds",
  ("21", "py:r5_same_ds"), ("22", "py:r5_datasets"),
  ("5", "py:r5_kdd_diff"), ("10", "py:r5_kdd_folds"))
L("5.1", "The whole-data rule therefore kept a training-fold label function in 5 folds",
  ("5", "py:r5_kdd_diff"))
L("5.3", "a class-balanced random forest with 200 trees, with macro-F1 averaged", ("200", BL + r"RandomForestClassifier\(n_estimators=(\d+), class_weight=\"balanced\""))
L("S2.", "(22 datasets, 220 folds; evaluation only, no result changed). It drops the same columns on 21 of 22 datasets. On KDDCup99 it would additionally drop `land` in 5 of 10 folds",
  ("22", "py:r5_datasets"), ("220", "py:r5_folds"), ("21", "py:r5_same_ds"), ("22", "py:r5_datasets"),
  ("5", "py:r5_kdd_diff"), ("10", "py:r5_kdd_folds"))
L("S5.", "Shap-select is compared only on the 13 datasets where all 10 folds finished (Section 6.1)", ("13", "py:shap_select_complete"), ("10", "py:outer_folds"))
L("S5.", "(n before the 50,000-instance cap", ("50,000", DS + r"TRAIN_CAP = ([\d_]+)"))
L("S5.", "the over-budget datasets range from 429 to 13,910 instances and from 128 to 1,300 features",
  ("429", "py:ss_did_not_finish_n_min"), ("13,910", "py:ss_did_not_finish_n_max"),
  ("128", "py:ss_did_not_finish_p_encoded_min"), ("1,300", "py:ss_did_not_finish_p_encoded_max"))
L("S5.", "out of memory (an allocation of 88.5 GiB)", ("88.5", f"csv:{F}shap_select_errors.csv?openml_id=1106#gib"))
L("S5.", "**50% validation share.**", ("50", XB + r"validation share (\d+)% instead"))



# ---------------------------------------------------------------- v9 additions (Nov 12): forensic-audit text fixes
# Sources written by analysis/audit/v9_text_sources.py (evaluation only) and the Powershap shap 0.45.1 comparison (E18).
CAP = "analysis/audit/cap_class_counts.csv"
DUP = "analysis/audit/duplicate_rows.csv"
KA = "analysis/audit/own_size_keep_all.csv"
UX = "analysis/audit/matched_size_union_excess.csv"
FP = "analysis/audit/fold_p_range.csv"
ES = F + "effect_sizes.csv"
PS45 = "analysis/audit/powershap_shap045_compare.csv"
PS45MD = "md:analysis/audit/powershap_shap045_compare.md#"
LK45 = "code:analysis/audit/lock/ps045_pip_freeze.txt#"
REQ45 = "code:analysis/audit/lock/powershap-0.1.0.1-requires.txt#"
CI95 = (f"min(csv:{ES}?n=22#hl_cover)", {"scale": 100, "cmp": "approx", "tol": .01})


@py("ps045_sig_n")
def _ps45n(R):
    d = R.csv(PS45); return int((d.p_holm_shap045 < .05).sum()), PS45 + " (p_holm_shap045 < .05)"


@py("ps045_sig_max")
def _ps45m(R):
    d = R.csv(PS45); return float(d.p_holm_shap045[d.p_holm_shap045 < .05].max()), PS45 + " (largest significant p_holm_shap045)"


@py("ps051_sig_n")
def _ps51n(R):
    d = R.csv(PS45); return int((d.p_holm_shap051 < .05).sum()), PS45 + " (p_holm_shap051 < .05)"


@py("es_own_lo_ge_rope")
def _esown(R):
    d = R.csv(ES); return int((d[d.family == "own size"].hl_lo >= -.010).sum()), ES + " (own size, hl_lo >= -.010)"


@py("perm_fit_pct")
def _permfit(R):
    import re
    v = float(re.search(r"test_size=([\d.]+)", R.txt("cssvf/selectors/baselines.py")).group(1))
    return 100 * (1 - v), "cssvf/selectors/baselines.py (1 - test_size)"


def _cap(name, agg, col):
    return f"{agg}(csv:{CAP}?name={name}#{col})"


def _dup(name, col="test_in_train_pct"):
    return f"csv:{DUP}?name={name}#{col}"


L("5.1", "the smallest class keeps 236 of about 2,198 instances on covertype, 148 or 149 of about 240 on fars, and 3 of 8 on KDDCup99",
  ("236", _cap("covertype", "min", "smallest_class_capped")), ("2,198", _cap("covertype", "max", "smallest_class_uncapped")),
  ("148", _cap("fars", "min", "smallest_class_capped")), ("149", _cap("fars", "max", "smallest_class_capped")),
  ("240", _cap("fars", "max", "smallest_class_uncapped")), ("3", _cap("KDDCup99", "max", "smallest_class_capped")),
  ("8", _cap("KDDCup99", "min", "smallest_class_uncapped")))
L("5.1", "(mean over the 10 folds) was 29.1% on wine-quality-white, 23.9% on wine-quality-red, 15.0% on first-order-theorem-proving, 11.5% on fars, 9.5% on letter, 8.8% on dna, 3.0% on yeast, and between 0.9% and 2.3% on anneal",
  ("10", _dup("letter", "n_folds")), ("29.1", _dup("wine-quality-white")), ("23.9", _dup("wine-quality-red")),
  ("15.0", _dup("first-order-theorem-proving")), ("11.5", _dup("fars")), ("9.5", _dup("letter")), ("8.8", _dup("dna")),
  ("3.0", _dup("yeast")), ("0.9", f"min(csv:{DUP}?name~^(anneal|allbp|page-blocks|cardiotocography)$#test_in_train_pct)"),
  ("2.3", f"max(csv:{DUP}?name~^(anneal|allbp|page-blocks|cardiotocography)$#test_in_train_pct)"))
L("5.1", "(2,696 groups on fars and 118 on first-order-theorem-proving)", ("2,696", _dup("fars", "label_conflict_groups")),
  ("118", _dup("first-order-theorem-proving", "label_conflict_groups")))
L("5.3", "in 55 and 78 of the 220 folds, by at most 12 features", ("55", f"csv:{UX}?label=perclass_shap_topk@eq#folds_larger"),
  ("78", f"csv:{UX}?label=pineda_mi@eq#folds_larger"), ("220", f"csv:{UX}?label=pineda_mi@eq#folds"), ("12", f"max(csv:{UX}?#max_excess)"))
L("5.3", "It ran in a separate environment with SHAP 0.45.1", ("0.45.1", LK45 + r"^shap==([\d.]+)"))
L("5.6", "with its distribution-free 95% confidence interval", ("95", *CI95))
L("6.1", "gives the estimated difference and its 95% confidence interval for every cell of Table 6", ("95", *CI95))
L("6.1", "the lower confidence bound was never below −.003 (84 cells)", ("−.003", f"min(csv:{ES}?family=matched size#hl_lo)", {"cmp": "ge"}),
  ("84", f"count(csv:{ES}?family=matched size#hl)"))
L("6.1", "it was at or above −.010 in 131 of 132 cells", ("−.010", FA + r"for rope in \(([\d.]+),", {"absval": True, "note": "margin = primary ROPE"}),
  ("131", "py:es_own_lo_ge_rope"), ("132", f"count(csv:{ES}?family=own size#hl)"))
_ALLLR = f"csv:{ES}?family=own size&metric=macro_f1&classifier=lr&vs=all#"
L("6.1", "(estimate −.001, interval −.0104 to +.002)",      # v13 prints the lower bound to 4 dp
  ("−.001", _ALLLR + "hl"), ("−.0104", _ALLLR + "hl_lo"), ("+.002", _ALLLR + "hl_hi"))
L("6.1", "chose all features in 27% to 42% of the 220 folds for the ten global ranking methods and in 74.5% for the random subset; CS-SVF kept every feature in 17.7%",
  ("27", f"min(csv:{KA}?group=global ranking#keep_all_pct)"), ("42", f"max(csv:{KA}?group=global ranking#keep_all_pct)"),
  ("220", f"csv:{KA}?label=random#folds"), ("74.5", f"csv:{KA}?label=random#keep_all_pct"), ("17.7", f"csv:{KA}?label=cs_svf_global#keep_all_pct"))
L("6.1", "(Holm p .100 to 1.000; Table 6)", (".100", f"min(csv:{W}?family=own size&vs=random#p_holm)"), ("1.000", f"max(csv:{W}?family=own size&vs=random#p_holm)"))
L("6.1", "the random subset scored .060 to .083 lower than CS-SVF", (".060", f"min(csv:{ES}?family=matched size&vs=random@eq#hl)"),
  (".083", f"max(csv:{ES}?family=matched size&vs=random@eq#hl)"))
L("6.3", "The 10 training folds overlap", ("10", _dup("letter", "n_folds")))
L("7.3", "left the smallest KDDCup99 class with 3 training instances", ("3", _cap("KDDCup99", "max", "smallest_class_capped")))
L("8. Conclusion", "and the 95% confidence intervals of the differences excluded losses beyond about .01 in all but one own-size comparison",
  ("95", *CI95), (".01", f"min(csv:{ES}?family=own size#hl_lo)", {"absval": True, "cmp": "approx", "tol": .05}))
L("Tables", "for example 335 to 341 on arrhythmia and 117 to 120 on KDDCup99", ("335", f"csv:{FP}?name=arrhythmia#p_min"),
  ("341", f"csv:{FP}?name=arrhythmia#p_max"), ("117", f"csv:{FP}?name=KDDCup99#p_min"), ("120", f"csv:{FP}?name=KDDCup99#p_max"))
L("S1.", "Hodges–Lehmann estimate with 95% confidence interval", ("95", *CI95))
L("S1.", "with SHAP 0.45.1, the version range the package declares; it replaces the run under SHAP 0.51.0",
  ("0.45.1", LK45 + r"^shap==([\d.]+)"), ("0.51.0", LK + r"^shap==([\d.]+)"))
L("S2.", "C = 0.1, class-balanced, SAGA solver with up to 2,000 iterations", ("0.1", BL + r'penalty="l1", C=([\d.]+)'),
  ("2,000", BL + r"max_iter=(\d+), random_state=seed % \(2\*\*32 - 1\)\)\.fit\(Z, y\)"))
L("S2.", "stratified 70% of the training fold, and the score is the mean drop in macro-F1 over 5 permutations on the other 30%",
  ("70", "py:perm_fit_pct"), ("5", BL + r"n_repeats=(\d+)"), ("30", BL + r"test_size=([\d.]+)", {"scale": 100}))
L("S2.", "class-balanced random forest with 100 trees, 10% of the features removed per step, and stratified 3-fold",
  ("100", BL + r"est = RandomForestClassifier\(n_estimators=(\d+)"), ("10", BL + r"RFECV\(est, step=([\d.]+)", {"scale": 100}),
  ("3", BL + r"INNER_CV = (\d+)"))
L("S2.", "Powershap 0.1.0.1 [Verhaeghe et al. 2023; Verhaeghe & Van Der Donckt 2025] declares SHAP ≥ 0.45 and < 0.46 as a requirement, so it ran in a separate environment with SHAP 0.45.1, NumPy 1.26.4 and XGBoost 2.1.4",
  ("0.1.0.1", LK45 + r"^powershap==([\d.]+)"), ("0.45", REQ45 + r"^shap<[\d.]+,>=(\d+\.\d+)"), ("0.46", REQ45 + r"^shap<([\d.]+),"),
  ("0.45.1", LK45 + r"^shap==([\d.]+)"), ("1.26.4", LK45 + r"^numpy==([\d.]+)"), ("2.1.4", LK45 + r"^xgboost==([\d.]+)"))
L("S2.", "under SHAP 0.51.0, outside the declared range, gave the same pattern of significance (5 of 6 cells); the two runs selected identical subsets in 80 of 220 folds, with a median Jaccard similarity of .896",
  ("0.51.0", LK + r"^shap==([\d.]+)"), ("5", "py:ps051_sig_n"), ("6", f"count(csv:{PS45}?#metric)"),
  ("80", PS45MD + r"folds\): identical in (\d+);"), ("220", PS45MD + r"\(xgb rows, (\d+) folds\)"),
  (".896", PS45MD + r"median Jaccard ([\d.]+),"))
L("S2.", "comes from the SHAP 0.45.1 run", ("0.45.1", LK45 + r"^shap==([\d.]+)"))
L("S10.", "its distribution-free 95% confidence interval, and the matched-pairs rank-biserial correlation r", ("95", *CI95))


# ---------------------------------------------------------------- v10 additions (Nov 13): [author]'s revision instructions (D-044)
# Wording changes only; the new numbers are counts of the analysis families and a descriptive summary of the
# existing nonlinear results (analysis/audit/nonlinear_false_selections.py, evaluation only).
ROPE1 = FA + r"for rope in \(([\d.]+),"
FRI = F + "friedman.csv"
NLF = "analysis/audit/nonlinear_false_selections.csv"


@py("holm_own_members_22")
def _ho22(R):
    d = R.csv(W); d = d[d.family == "own size"]
    return d[d.n == len(R.csv(DT))].vs.nunique(), W + " (own-size comparators tested on all datasets)"


@py("holm_families")
def _hf(R):
    d = R.csv(W); return d.groupby(["family", "classifier", "metric"]).ngroups, W


@py("holm_tests")
def _ht(R):
    return len(R.csv(W)), W


def _fri(fam, col):
    return f"csv:{FRI}?family={fam}&metric=macro_f1&classifier=xgb#{col}"


def _nlf(method, rule, q, col):
    return f"csv:{NLF}?method={method}&size_rule={rule}&q={q}#{col}"


L("Highlights", "practically equivalent to SHAP top-k under a post hoc 0.01 ROPE", ("0.01", ROPE1))
L("Abstract", "negligible under a post hoc 0.01 margin", ("0.01", ROPE1))
L("1. Introduction", "region of practical equivalence (ROPE) of 0.01", ("0.01", ROPE1))
L("5.6", "15 methods, i.e. CS-SVF and the 14 matched-size comparators, on 22 datasets",
  ("15", _fri("matched size", "methods")), ("14", "py:holm_matched_members"), ("22", _fri("matched size", "n")))
L("5.6", "22 methods, i.e. CS-SVF and the 21 own-size comparators other than Shap-select, on 22 datasets",
  ("22", _fri("own size without shap_select", "methods")), ("21", "py:holm_own_members_22"),
  ("22", _fri("own size without shap_select", "n")))
L("5.6", "23 methods, i.e. CS-SVF, the same 21 comparators and Shap-select, on the 13 datasets where Shap-select completed all 10 folds",
  ("23", _fri("own size", "methods")), ("21", "py:holm_own_members_22"), ("13", _fri("own size", "n")),
  ("10", "py:outer_folds"))
L("5.6", "14 comparisons per classifier-endpoint combination, each on 22 datasets",
  ("14", "py:holm_matched_members"), ("22", f"min(csv:{W}?family=matched size#n)"))
L("5.6", "22 comparisons per classifier-endpoint combination: 21 on 22 datasets, and the comparison with Shap-select on the 13 datasets where Shap-select completed all 10 folds",
  ("22", "py:holm_own_members"), ("21", "py:holm_own_members_22"), ("22", N22), ("13", "py:shap_select_complete"),
  ("10", "py:outer_folds"))
L("5.6", "This gives 12 Holm families and 216 tests. There is no separate Holm family for the 13 datasets with Shap-select: the 23-method set",
  ("12", "py:holm_families"), ("216", "py:holm_tests"), ("13", "py:shap_select_complete"), ("23", _fri("own size", "methods")))
L("5.6", "the ROPE of 0.01 was set in the retrospective analysis plan", ("0.01", ROPE1))
L("6.1", "Using a post hoc ROPE of 0.01", ("0.01", ROPE1))
L("6.1", "not supported at the 0.01 margin", ("0.01", ROPE1))
L("7.1", "Under a post hoc ROPE of 0.01", ("0.01", ROPE1))
L("7.2", "was not supported at the 0.01 margin", ("0.01", ROPE1))
L("8. Conclusion", "Under a post hoc ROPE of 0.01", ("0.01", ROPE1))
L("Nonlinear design", "(descriptive; q = .05; decoys kept apart", (".05", Q05))
L("Nonlinear design", "The FDP over independent noise features was .113 for CS-SVF, .271 for ANOVA at matched size and .091 for Boruta",
  (".113", _nlf("cs_svf_global", "own", 0.05, "fdp_independent")), (".271", _nlf("anova", "@global", 0.05, "fdp_independent")),
  (".091", _nlf("boruta", "own", -1.0, "fdp_independent")))
L("Nonlinear design", "CS-SVF selected 27.3% of the correlated decoys, against 7.9% for ANOVA and 2.1% for Boruta",
  ("27.3", _nlf("cs_svf_global", "own", 0.05, "decoy_rate"), {"scale": 100}),
  ("7.9", _nlf("anova", "@global", 0.05, "decoy_rate"), {"scale": 100}),
  ("2.1", _nlf("boruta", "own", -1.0, "decoy_rate"), {"scale": 100}))
L("Nonlinear design", "by type was .646 (L), .027 (I) and .292 (V) for CS-SVF, and .812, .104 and .167 for ANOVA",
  (".646", _nlf("cs_svf_global", "own", 0.05, "min_L")), (".027", _nlf("cs_svf_global", "own", 0.05, "min_I")),
  (".292", _nlf("cs_svf_global", "own", 0.05, "min_V")), (".812", _nlf("anova", "@global", 0.05, "min_L")),
  (".104", _nlf("anova", "@global", 0.05, "min_I")), (".167", _nlf("anova", "@global", 0.05, "min_V")))
L("Nonlinear design", "recovered the shared block almost fully (.965 and .997)",
  (".965", _nlf("cs_svf_global", "own", 0.05, "shared_recall")), (".997", _nlf("anova", "@global", 0.05, "shared_recall")))


# ---------------------------------------------------------------- v11 additions (Nov 13): final revisions (D-045)
if False:   # retired for v13: the Abstract no longer has this Shap-select sentence (v13 change R26d)
 L("Abstract", "higher than Shap-select in all 6 classifier-by-endpoint cells on Shap-select's 13 completed datasets, and in 4 without duplicated test instances",
  ("6", "py:sig_shap_select_n"), ("13", "py:shap_select_complete"), ("4", "py:dup_sig_shap_select_n"))


# ---- Duplicate-row sensitivity analysis (E23, runbook D-046; Nov 17, 2026)
DW = "analysis/audit/duplicate_sensitivity_wilcoxon.csv"
DMD = "md:analysis/audit/duplicate_sensitivity_summary.md#"


def dw(m, c, vs, col):
    return f"csv:{DW}?family=own size&metric={m}&classifier={c}&vs={vs}#{col}"


def _dup_sig(vs):
    def f(R):
        D = R.csv(DW)
        x = D[(D.family == "own size") & (D.vs == vs) & (D.p_holm_unique < .05) & (D.mean_diff_unique > 0)]
        return float(len(x)), DW + f" own size, {vs}, p_holm_unique < .05 and mean_diff_unique > 0"
    return f


PY["dup_sig_shap_select_n"] = _dup_sig("shap_select")
PY["dup_sig_powershap_n"] = _dup_sig("powershap")


@py("dup_changed_n")
def _dup_changed(R):
    D = R.csv(DW)
    return float(((D.p_holm_unique < .05) != (D.p_holm_all < .05)).sum()), DW + " cells whose Holm significance changes"


@py("dup_cells_n")
def _dup_cells(R):
    return float(len(R.csv(DW))), DW + " rows"


SSX_MF, SSX_BA = ("macro_f1", "xgb", "shap_select"), ("balanced_acc", "xgb", "shap_select")
MI_BA = ("balanced_acc", "rf", "mi")
L("1. Introduction", "the Shap-select difference stayed positive in all 6 cells but was significant in 4",
  ("6", "py:sig_shap_select_n"), ("4", "py:dup_sig_shap_select_n"))
L("5.1", "This changed the Holm-corrected conclusion in 3 of 216 comparisons",
  ("3", "py:dup_changed_n"), ("216", "py:dup_cells_n"))
L("5.1", "its advantage over Powershap held in the same 5 of 6 cells. Against Shap-select it held in 4 of 6 cells",
  ("5", "py:dup_sig_powershap_n"), ("6", "py:sig_shap_select_n"), ("4", "py:dup_sig_shap_select_n"), ("6", "py:sig_shap_select_n"))
L("5.1", "stayed positive (+.129 and +.101) but were no longer significant (Holm p .062 and .083)",
  ("+.129", dw(*SSX_MF, "mean_diff_unique")), ("+.101", dw(*SSX_BA, "mean_diff_unique")),
  (".062", dw(*SSX_MF, "p_holm_unique")), (".083", dw(*SSX_BA, "p_holm_unique")))
L("5.1", "(Holm p .040, against .052 on all instances)", (".040", dw(*MI_BA, "p_holm_unique")), (".052", dw(*MI_BA, "p_holm_all")))
L("6.1", "(Holm p .062 for macro-F1 and .083 for balanced accuracy; mean differences +.129 and +.101)",
  (".062", dw(*SSX_MF, "p_holm_unique")), (".083", dw(*SSX_BA, "p_holm_unique")),
  ("+.129", dw(*SSX_MF, "mean_diff_unique")), ("+.101", dw(*SSX_BA, "mean_diff_unique")))
L("7.1", "the Shap-select advantage was significant in 4 of the 6 cells", ("4", "py:dup_sig_shap_select_n"), ("6", "py:sig_shap_select_n"))
L("8. Conclusion", "(4 of 6 when duplicated test instances were excluded and none on the 17 non-pilot datasets)", ("4", "py:dup_sig_shap_select_n"),
  ("6", "py:sig_shap_select_n"), ("17", "py:nonpilot_n"))
L("S11.", "(after the 50,000-row cap)", ("50,000", "code:cssvf/datasets.py#CAP\\w* = ([\\d_]+)"))
L("S11.", "holds if no cell has a Holm p below .05", (".05", "code:analysis/audit/duplicate_sensitivity.py#Holm p < (\\.\\d+)"))
L("S11.", "R2 held for Powershap (5 of 6 cells) and failed for Shap-select (4 of 6 cells, against 6 of 6 on all instances)",
  ("5", "py:dup_sig_powershap_n"), ("6", "py:sig_shap_select_n"), ("4", "py:dup_sig_shap_select_n"), ("6", "py:sig_shap_select_n"),
  ("6", "py:sig_shap_select_n"), ("6", "py:sig_shap_select_n"))
L("S11.", "R3: the significance changed in 3 of 216 cells", ("3", "py:dup_changed_n"), ("216", "py:dup_cells_n"))
L("S11.", "Cells whose significance at Holm p < .05 changed", (".05", "code:analysis/audit/duplicate_sensitivity.py#Holm p < (\\.\\d+)"))
L("S11.", "| Macro-F1 | XGBoost | Shap-select | .023 | .062 | +.129 |",
  (".023", dw(*SSX_MF, "p_holm_all")), (".062", dw(*SSX_MF, "p_holm_unique")), ("+.129", dw(*SSX_MF, "mean_diff_unique")))
L("S11.", "| Balanced accuracy | XGBoost | Shap-select | .044 | .083 | +.101 |",
  (".044", dw(*SSX_BA, "p_holm_all")), (".083", dw(*SSX_BA, "p_holm_unique")), ("+.101", dw(*SSX_BA, "mean_diff_unique")))
L("S11.", "| Balanced accuracy | Random forest | Mutual information | .052 | .040 | +.006 |",
  (".052", dw(*MI_BA, "p_holm_all")), (".040", dw(*MI_BA, "p_holm_unique")), ("+.006", dw(*MI_BA, "mean_diff_unique")))


# ---------------------------------------------------------------- v13 additions (Nov 19, 2026): review arm E26
# B1 (17 non-pilot datasets), B2 (synthetic configuration unit), B3 (Table 10 reference rows; table rules in tables.py),
# A9 = review arm B4 (shadow rule with sample-pooled mean |SHAP|). Sources: analysis/review_2026_11_18/out/.
REV = "analysis/review_2026_11_18/out/"
B1W = {22: REV + "b1_wilcoxon_holm_all_22.csv", 17: REV + "b1_wilcoxon_holm_non-pilot_17.csv"}
B2 = REV + "b2_synthetic_configuration_unit.csv"
B4S, B4A, B4R = REV + "b4_synthetic.csv", REV + "b4_real_accuracy.csv", REV + "b4_real_stability.csv"
B4MD = "md:" + REV + "b4_summary.md#"


def _b1(n, fam, metric=None, clf=None, vs=None, better=True):
    def f(R):
        d = R.csv(B1W[n])
        d = d[(d.family == fam) & (d.p_holm < .05) & ((d.mean_diff > 0) if better else (d.mean_diff < 0))]
        for col, v in (("metric", metric), ("classifier", clf), ("vs", vs)):
            if v is not None:
                d = d[d[col] == v]
        what = "higher" if better else "lower"
        return float(len(d)), f"{B1W[n]} {fam} {metric or 'all'} {clf or 'all'} {vs or 'all'}, p_holm < .05, CS-SVF {what}"
    return f


PY["b1np_rf_mf"] = _b1(17, "matched size", "macro_f1", "rf")
PY["b1np_rf_ba"] = _b1(17, "matched size", "balanced_acc", "rf")
PY["b1np_ps"] = _b1(17, "own size", vs="powershap")
PY["b1np_ss"] = _b1(17, "own size", vs="shap_select")


@py("b1_22_rf_both")
def _b1_22(R):
    a, s = _b1(22, "matched size", "macro_f1", "rf")(R)
    b, _ = _b1(22, "matched size", "balanced_acc", "rf")(R)
    return (a if a == b else float("nan")), s + " (equal for balanced accuracy)"


@py("b1np_cells")
def _b1c(R):
    d = R.csv(B1W[17])
    return float(len(d[(d.family == "own size") & (d.vs == "powershap")])), B1W[17] + " own size, powershap rows"


def b2(comp, metric, col, q=0.05):
    return f"csv:{B2}?comparison={comp}&metric={metric}&q={q}#{col}"


@py("b2_a2_pmax")
def _b2a2(R):
    d = R.csv(B2)
    d = d[d.comparison.str.startswith("A2:")]
    return float(d.p_configurations.max()), B2 + " A2 rows, max p_configurations"


@py("b2_nl_pmax")
def _b2nl(R):
    d = R.csv(B2)
    d = d[d.comparison.str.startswith("Nonlinear:")]
    return float(d.p_configurations.max()), B2 + " nonlinear rows, max p_configurations"


def b4(arm, q, col):
    return f"csv:{B4S}?arm={arm}&q={q}#{col}"


def b4a(m, c, col):
    return f"csv:{B4A}?metric={m}&classifier={c}#{col}"


A9NOG = f"median(csv:{B4R}?sel=pooled_shadow&nogueira>-9#nogueira)"
CSNOG = f"median(csv:{STB}?sel=cs_svf_global&nogueira>-9#nogueira)"
TKNOG = f"median(csv:{STB}?sel=shap_topk&nogueira>-9#nogueira)"

# Abstract, Introduction
L("Abstract", "(median Nogueira .801 against .321); the same stopping rule with pooled mean |SHAP| was nearly as stable (.779)",
  (".801", CSNOG), (".321", TKNOG), (".779", A9NOG))
L("1. Introduction", "On the 17 datasets not used to develop the method, CS-SVF again had no significant deficit, but its advantage over Powershap was significant in 4 of 6 cells",
  ("17", "py:nonpilot_n"), ("4", "py:b1np_ps"), ("6", "py:b1np_cells"))
L("1. Introduction", "scores features by sample-pooled mean |SHAP| was nearly as stable (.779)", (".779", A9NOG))
# 5.7 protocol (Table 4 and the A9 paragraph)
L("5.7", "(contrast vs raw, 17 datasets: all except the five", ("17", f"count(csv:{F}section6_real_contrast_vs_raw.csv?#dataset)"))
L("5.7", "held-out TreeSHAP, B = 10, r,", ("10", CS + r"n_resamples: int = (\d+)"))
# 6.1 non-pilot (B1)
L("6.1", "Repeating the Holm-corrected tests on the 17 non-pilot datasets", ("17", "py:nonpilot_n"))
L("6.1", "CS-SVF scored higher than 4 of the 14 comparators on macro-F1 and 7 on balanced accuracy, against 11 on all 22 datasets. At own size, it scored higher than Powershap in 4 of 6 cells",
  ("4", "py:b1np_rf_mf"), ("14", "py:holm_matched_members"), ("7", "py:b1np_rf_ba"), ("11", "py:b1_22_rf_both"),
  ("22", "py:n_datasets"), ("4", "py:b1np_ps"), ("6", "py:b1np_cells"))
L("6.1", "only ReliefF differed significantly, for random-forest balanced accuracy (Holm p .009)",
  (".009", wf("own size", "balanced_acc", "rf", "relieff", "p_holm")))
# 6.3 A9 paragraph (the paired statistics are printed only in b4_summary.md)
_NG = r"minus pooled_shadow, nogueira: n \d+, paired median \+?([-\d.]+), higher/lower (\d+)/(\d+), raw p ([\d.e-]+)"
_JC = r"minus pooled_shadow, jaccard: n \d+, paired median \+?([-\d.]+), higher/lower (\d+)/(\d+), raw p ([\d.e-]+)"
_TK = r"pooled minus SHAP top-k \(own size\), nogueira: n (\d+), paired median \+?([-\d.]+), higher/lower (\d+)/(\d+), raw p ([\d.e-]+)"


def _grp(rx, i):
    """Make capture group i the only capturing group of rx."""
    import re as _re
    parts, n, out = _re.split(r"((?<!\\)\((?!\?))", rx), 0, ""   # unescaped "(" only
    for p in parts:
        if p == "(":
            n += 1
            out += "(" if n == i else "(?:"
        else:
            out += p
    return out


L("6.3", "a paired median difference from CS-SVF of +.000 Nogueira (9 higher, 9 lower, raw p .80) and +.018 Jaccard (13 higher, 5 lower, raw p .20)",
  ("+.000", B4MD + _grp(_NG, 1)), ("9", B4MD + _grp(_NG, 2)), ("9", B4MD + _grp(_NG, 3)), (".80", B4MD + _grp(_NG, 4)),
  ("+.018", B4MD + _grp(_JC, 1)), ("13", B4MD + _grp(_JC, 2)), ("5", B4MD + _grp(_JC, 3)), (".20", B4MD + _grp(_JC, 4)))
L("6.3", "(paired median +.457 Nogueira, higher on 18 of 18 datasets, raw p < .001)",
  ("+.457", B4MD + _grp(_TK, 2)), ("18", B4MD + _grp(_TK, 3)), ("18", B4MD + _grp(_TK, 1)),
  (".001", B4MD + _grp(_TK, 5), {"cmp": "lt"}))
# 6.4 (raw-arm datasets)
L("Class contrast against", "On the 17 real datasets with a raw-attribution arm (Section 5.7; all except",
  ("17", f"count(csv:{F}section6_real_contrast_vs_raw.csv?#dataset)"))
L("Class contrast against", "median retained fraction at least .98)", (".98", "py:rawarm_excluded_min_frac", {"cmp": "ge"}))


@py("rawarm_excluded_min_frac")
def _raf(R):
    d = R.csv(F + "retained_fraction.csv")
    five = {"letter", "page-blocks", "satimage", "thyroid-new", "first-order-theorem-proving"}
    raw = set(R.csv(F + "section6_real_contrast_vs_raw.csv").dataset)
    assert set(d.ds) - raw == five, set(d.ds) - raw
    return float(d[d.ds.isin(five)].frac.min()), F + "retained_fraction.csv min frac over the five datasets without a raw arm"


# 6.5 configuration unit (B2)
_A3a, _A3b = "Table 10: A3_pct75 vs default_cpu", "Table 10: A3_pct90 vs default_cpu"
L("6.5", "With the configuration mean as the unit (72 configurations; 23 for A8)",
  ("72", b2(_A3a, "min_class_own_recall", "configurations")), ("23", b2("Table 10: A8_rf vs reference_gpu", "min_class_own_recall", "configurations")))
L("6.5", "with the 75th percentile cutoff, smallest-class recall (p .30) and signal recall (p .063); with the 90th percentile cutoff, noise features (p .87)",
  (".30", b2(_A3a, "min_class_own_recall", "p_configurations")), (".063", b2(_A3a, "signal_recall", "p_configurations")),
  (".87", b2(_A3b, "n_noise_selected", "p_configurations")))
L("6.5", "(A2; p < 1e-10 at every q)", ("1e-10", "py:b2_a2_pmax", {"cmp": "lt"}))
L("6.5", "(all nine type-by-q differences p ≤ .024)", (".024", "py:b2_nl_pmax", {"cmp": "le"}))


@py("b2_exceptions")
def _b2x(R):
    d = R.csv(B2)
    d = d[d.comparison.str.startswith("Table 10:")]
    return float(((d.p_cells < .05) & (d.p_configurations >= .05)).sum()), B2 + " Table 10 rows significant over cells, not over configurations"


# 6.5 A9 synthetic (B4)
L("6.5", "(.369, .423 and .531 against .461, .505 and .608 at q = .01, .05 and .20; at q = .05 CS-SVF was higher in 96 cells and lower in 20, raw p < 1e-9)",
  (".369", b4("pooled_prior", 0.01, "min_class_own_recall_pooled")), (".423", b4("pooled_prior", 0.05, "min_class_own_recall_pooled")),
  (".531", b4("pooled_prior", 0.2, "min_class_own_recall_pooled")), (".461", b4("pooled_prior", 0.01, "min_class_own_recall_cs_svf")),
  (".505", b4("pooled_prior", 0.05, "min_class_own_recall_cs_svf")), (".608", b4("pooled_prior", 0.2, "min_class_own_recall_cs_svf")),
  (".01", Q01), (".05", Q05), (".20", Q20), (".05", Q05),
  ("96", b4("pooled_prior", 0.05, "min_class_own_recall_cs_higher_cells")), ("20", b4("pooled_prior", 0.05, "min_class_own_recall_cs_lower_cells")),
  ("1e-9", b4("pooled_prior", 0.05, "min_class_own_recall_p_cells"), {"cmp": "lt"}))
L("6.5", "it kept about 2 fewer features and 0.6 to 1.0 fewer noise features",
  ("2", b4("pooled_prior", 0.05, "n_selected_diff"), {"cmp": "approx", "tol": 0.1}),
  ("0.6", f"min(csv:{B4S}?arm=pooled_prior#n_noise_selected_diff)"), ("1.0", f"max(csv:{B4S}?arm=pooled_prior#n_noise_selected_diff)"))
L("6.5", ".487 against .505 for the smallest class at q = .05 (46 cells higher, 30 lower; raw p .05 over cells and .09 over configurations), with signal recall .757 against .771 and 2.08 against 1.81 noise features (both p < 1e-5 over configurations)",
  (".487", b4("pooled_prior_matched", 0.05, "min_class_own_recall_pooled")), (".505", b4("pooled_prior_matched", 0.05, "min_class_own_recall_cs_svf")),
  (".05", Q05), ("46", b4("pooled_prior_matched", 0.05, "min_class_own_recall_cs_higher_cells")),
  ("30", b4("pooled_prior_matched", 0.05, "min_class_own_recall_cs_lower_cells")),
  (".05", b4("pooled_prior_matched", 0.05, "min_class_own_recall_p_cells")),
  (".09", b4("pooled_prior_matched", 0.05, "min_class_own_recall_p_configs")),
  (".757", b4("pooled_prior_matched", 0.05, "signal_recall_pooled")), (".771", b4("pooled_prior_matched", 0.05, "signal_recall_cs_svf")),
  ("2.08", b4("pooled_prior_matched", 0.05, "n_noise_selected_pooled")), ("1.81", b4("pooled_prior_matched", 0.05, "n_noise_selected_cs_svf")),
  ("1e-5", "py:a9_matched_pmax_sig_noise", {"cmp": "lt", "note": "both: signal recall and noise, over configurations"}))


@py("a9_matched_pmax_sig_noise")
def _a9m(R):
    d = R.csv(B4S)
    r = d[(d.arm == "pooled_prior_matched") & (d.q == 0.05)].iloc[0]
    return float(max(r.signal_recall_p_configs, r.n_noise_selected_p_configs)), B4S + " pooled_prior_matched q .05, max of signal/noise p_configs"


L("6.5", "changed A9 little (.419 at q = .05)", (".419", b4("pooled_equal", 0.05, "min_class_own_recall_pooled")), (".05", Q05))
L("6.5", "than SHAP top-k (.487 against .409)", (".487", b4("pooled_prior_matched", 0.05, "min_class_own_recall_pooled")),
  (".409", g6("shap_topk", "smallest")))
# 6.5 A9 real data (B4)
L("6.5", "On the 22 real datasets, A9 kept smaller subsets than CS-SVF on 15 datasets and larger ones on 1 (median retained fraction .561 against .630)",
  ("22", "py:n_datasets"), ("15", B4MD + r"pooled larger on \d+, smaller on (\d+) datasets"),
  ("1", B4MD + r"pooled larger on (\d+), smaller on"), (".561", B4MD + r"median retained fraction CS-SVF [\d.]+, pooled ([\d.]+)"),
  (".630", B4MD + r"median retained fraction CS-SVF ([\d.]+), pooled"))
L("6.5", "CS-SVF minus A9 averaged +.000 to +.007, with P(ROPE .01) ≥ .992 in every cell. Only the random-forest macro-F1 difference was significant (Holm p .028",
  ("+.000", f"min(csv:{B4A}?#mean_diff)"), ("+.007", f"max(csv:{B4A}?#mean_diff)"), (".01", ROPE1),
  (".992", f"min(csv:{B4A}?#P_rope)", {"cmp": "ge"}), (".028", b4a("macro_f1", "rf", "p_holm")))


@py("b4_sig_cells")
def _b4s(R):
    d = R.csv(B4A)
    return float((d.p_holm < .05).sum()), B4A + " p_holm < .05"


# 7.1, 7.2, 7.3, S1
L("7.1", "(A9) was nearly as stable as CS-SVF (median Nogueira .779 against .801)", (".779", A9NOG), (".801", CSNOG))
L("7.1", "On the 17 non-pilot datasets the Powershap advantage was significant in 4 of 6 cells",
  ("17", "py:nonpilot_n"), ("4", "py:b1np_ps"), ("6", "py:b1np_cells"))
L("7.1", "at equal size it recovered .505 against .487 of the smallest class's own block",
  (".505", b4("pooled_prior_matched", 0.05, "min_class_own_recall_cs_svf")), (".487", b4("pooled_prior_matched", 0.05, "min_class_own_recall_pooled")))
L("7.1", "the accuracy differences were within the 0.01 ROPE", ("0.01", ROPE1))
L("7.2", "although individual datasets lost up to .026", (".026", "py:loss_all_nonpilot_worst", {"absval": True}))
L("7.3", "on the 17 others no deficit appeared", ("17", "py:nonpilot_n"))
L("S1.", "tests on the 17 non-pilot datasets", ("17", "py:nonpilot_n"))
# 6.6 (anchor split around the v13 parenthesis)
L("6.6", "never fired: 0 of 1,840 class-folds (184",
  ("0", "md:" + RS + r"#fallback \(cs_svf, one flag per class per fold\): (\d+) of"),
  ("1,840", "md:" + RS + r"#one flag per class per fold\): \d+ of (\d+) class-folds"))
# Table captions
B3R = f"csv:{REV}b3_table10_reference_rows.csv?row="
L("Tables", "(smallest-class recall .505 on the CPU and .492 on the GPU)",
  (".505", B3R + "default_cpu (all cells)#min_class_own_recall"), (".492", B3R + "reference_gpu (all cells)#min_class_own_recall"))
L("Tables", "(for example A9: .423 − .505 shown as −.081)", (".423", b4("pooled_prior", 0.05, "min_class_own_recall_pooled")),
  (".505", b4("pooled_prior", 0.05, "min_class_own_recall_cs_svf")), ("−.081", b4("pooled_prior", 0.05, "min_class_own_recall_diff"), {"scale": -1}))
L("Tables", "so a loss shown as −.005 lies below −.005 (for example arrhythmia, −.0054)",
  ("−.005", TIE, {"absval": True}), ("−.005", TIE, {"absval": True}),
  ("−.0054", f"csv:{F}section6_losses.csv?vs=l1_lr&classifier=xgb&metric=balanced_acc&dataset=arrhythmia#difference"))
# 7.2 binomial passage (new in v13): constants from cs_svf.py, scores computed from them
L("7.2", "with B = 10 and p₀ = 5/101, a feature with 5 hits has a binomial score of about 6.1 × 10⁻⁵ and one with 4 hits about 9.9 × 10⁻⁴; with about 16,000 features, Benjamini–Hochberg at q = .05 accepts a 4-hit feature only if about 320 or more features pass",
  ("10", CS + r"n_resamples: int = (\d+)"), ("5", "py:r_at_100"),
  ("6.1", "py:binom5", {"scale": 1e5}), ("9.9", "py:binom4", {"scale": 1e4}),
  ("16,000", f"csv:{DT}?name=GCM#p_encoded", {"cmp": "approx", "tol": 0.01}), (".05", Q05),
  ("320", "py:bh_4hit_k", {"cmp": "approx", "tol": 0.02}))
L("7.2", "each cross-fitting half holds about 76 instances", ("76", "py:gcm_half"))
L("7.2", "(more than 90% on GCM; Supplement S9)", ("90", "md:" + RS + r"#more than (\d+)% of its features"))


def _cs_const(R, name):
    v, _, err = R.get(CS + name + r": \w+ = ([\d.]+)")
    assert err is None, err
    return v


def _binom_tail(R, h):
    import math
    from scipy.stats import binom
    B, a, ns = _cs_const(R, "n_resamples"), _cs_const(R, "alpha"), _cs_const(R, "max_shadows")
    r = max(1, math.floor(a * (ns + 1)))
    return float(binom.sf(h - 1, int(B), r / (ns + 1))), "cssvf/selectors/cs_svf.py n_resamples, alpha, max_shadows: P(Binom(B, r/(n_s+1)) >= h)"


PY["binom5"] = lambda R: _binom_tail(R, 5)
PY["binom4"] = lambda R: _binom_tail(R, 4)


@py("r_at_100")
def _r100(R):
    import math
    a, ns = _cs_const(R, "alpha"), _cs_const(R, "max_shadows")
    return float(max(1, math.floor(a * (ns + 1)))), "cs_svf.py r = max(1, floor(alpha (n_s + 1))) at n_s = max_shadows"


@py("bh_4hit_k")
def _bh4(R):
    s4, _ = _binom_tail(R, 4)
    q, _, _ = R.get(Q05)
    p, _, _ = R.get(f"csv:{DT}?name=GCM#p_encoded")
    return s4 * p / q, "BH: a 4-hit score passes when rank k >= score x p / q (GCM p_encoded, q = .05)"


# 5.2 and 5.3 (new v13 sentences)
L("5.2", "Class sizes are n_k = max(round(π_k n₀), 20)", ("20", SYN + r"GRID_MIN_CLASS = (\d+)"))
L("5.2", "The smallest class has 20 instances, as in the main design", ("20", NL + r"MIN_CLASS = (\d+)"))
L("5.3", "The grid's smallest fraction of 5% means that own-size ranking methods keep at least ⌈0.05p⌉ features, for example 804 on GCM and 65 on micro-mass",
  ("5", BL + r"F_GRID = \(([\d.]+),", {"scale": 100}), ("804", "py:ceil05_GCM"), ("65", "py:ceil05_micro-mass"))


def _ceil05(name):
    def f(R):
        import math
        f0, _, _ = R.get(BL + r"F_GRID = \(([\d.]+),")
        p, _, _ = R.get(f"csv:{DT}?name={name}#p_encoded")
        return float(math.ceil(f0 * p - 1e-9)), f"ceil(F_GRID[0] x p_encoded) for {name} ({DT})"
    return f


PY["ceil05_GCM"], PY["ceil05_micro-mass"] = _ceil05("GCM"), _ceil05("micro-mass")

# S2 generators (new in v13): design constants
L("S2.", "class k has n_k = max(round(π_k n₀), 20) instances", ("20", SYN + r"GRID_MIN_CLASS = (\d+)"))
L("S2.", "Class k owns features 3(k − 1) + 1 to 3k", ("3", SYN + r"block: int = (\d+)"))
L("S2.", "The shared block holds the next 3 features", ("3", SYN + r"block: int = (\d+)"))
L("S2.", "the share of the smallest class's 3 own features", ("3", SYN + r"block: int = (\d+)"))
L("S2.", "Priors and class sizes as above, with 20 instances in the smallest class", ("20", NL + r"MIN_CLASS = (\d+)"))
L("S2.", "The shared block holds 3 equicorrelated N(0, 1) features (ρ = 0.5)",
  ("3", NL + r"C = np.full\(\((\d+), \d+\)"), ("0.5", NL + r"mutually correlated \(rho ([\d.]+)\)"))
L("S2.", "one null decoy 0.7 z + √0.51 e", ("0.7", NL + r"X\[:, decoys\[k\]\] = ([\d.]+) \* zL"), ("0.51", "py:decoy_noise_var"))


@py("decoy_noise_var")
def _dnv(R):
    v, _, err = R.get(NL + r"np.sqrt\(1 - ([\d.]+)\)")
    assert err is None, err
    return 1 - v, "scripts/run_nonlinear_synthetic.py sqrt(1 - 0.49): decoy noise variance 1 - 0.49"


# v13 edits 8-9 (Nov 19): Powershap re-timing environment disclosed in Table 11 caption and S1.
# E15 re-timing ran Oct 28-29 in the main cs-svf environment (SHAP 0.51.0); the ps045 environment dates from Nov 7.
L("Tables", "Powershap was re-timed under SHAP 0.51.0, before its benchmark results were replaced by the SHAP 0.45.1 run",
  ("0.51.0", "code:analysis/audit/lock/cs-svf_pip_freeze.txt#^shap==([\d.]+)"), ("0.45.1", LK45 + r"^shap==([\d.]+)"))
L("S1.", "the isolated re-timing (Oct 28–29, Table 11) was not repeated and used SHAP 0.51.0",
  ("0.51.0", "code:analysis/audit/lock/cs-svf_pip_freeze.txt#^shap==([\d.]+)"))
