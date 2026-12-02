"""Reproducible numbers for Section 6 (consultant review items 2-6 and 9). EVALUATION ONLY.

Reads existing result files; no method code, no new runs. Writes <out>/section6_numbers.md,
<out>/section6_compare.csv (every regenerated value next to its reference value) and one CSV per
table that is too long for the summary.

The reference values were copied by hand from the concept log (copy of Oct 30,
paper-drafts/concept-log.md) and contributions v0.4. A difference is flagged when it exceeds .005
in absolute value, or for any count difference. Values printed in the log to 1 or 2 decimals are
compared as printed, so a flag can reflect rounding in the log: see the "ref" column.

Nov 6, 2026 (audit item 2): every printed table cell and every regenerated check value is also
written in long format to <out>/section6_values.csv (section, table, row, column, value), so the
manuscript number gate (analysis/numbers/number_gate.py) can trace each manuscript number to one
row. The "ref" column of section6_compare.csv holds old concept-log notes, NOT manuscript values.

Usage:  python analysis/section6/section6_numbers.py <repo root> <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from cssvf.datasets import BY_ID, cap_training_rows, clean, load_raw, make_preprocessor  # noqa: E402
from cssvf.splits import N_FOLDS, N_REPEATS, load_split  # noqa: E402

syn = root / "results" / "synthetic"
full = root / "results_full"
CELL = ["delta", "K", "ir", "n_noise", "rep"]
CL = ["xgb", "rf", "lr"]
QS = [0.01, 0.05, 0.2]
TIE = 0.005
FOLDS = [(r, f) for r in range(N_REPEATS) for f in range(N_FOLDS)]
ABLATION = ("cs_svf_global_raw", "cs_svf_global_pct75", "cs_svf_global_pct90", "cs_svf_global_insample",
            "cs_svf_global_unbalanced")
NON_SHAPLEY = {"random", "anova", "mi", "mrmr", "relieff", "l1_lr", "gain", "perm", "boruta", "rfecv", "pineda_mi"}
names = dict(pd.read_csv(root / "data_meta/dataset_table.csv")[["openml_id", "name"]].values)
ids = {v: k for k, v in names.items()}

L = ["# Section 6 numbers (review items 2-6, 9)", "",
     "*Evaluation only, regenerated from result files by `analysis/section6/section6_numbers.py`. Reference "
     "values come from the concept log (copy of Oct 30, `paper-drafts/concept-log.md`, since this laptop has no "
     "authoritative copy) and contributions v0.4. FLAG: absolute difference above .005, or any count difference. "
     "Log values are compared as printed, so a flag on a 1- or 2-decimal value may only be rounding. p-values are "
     "raw and descriptive.*", ""]
CMP = []
VALS = []                      # long-format copy of every table cell and check value (Nov 6)
_CUR = {"sec": "", "n": 0}


def check(sec, label, value, ref, count=False):
    """Record one regenerated value against its reference. Returns a table row."""
    diff = float(value) - float(ref)
    flag = (diff != 0) if count else (abs(diff) > TIE + 1e-12)
    CMP.append(dict(section=sec, item=label, regenerated=value, ref=ref, diff=diff, flag=bool(flag)))
    VALS.append(dict(section=sec, table="check", row=label, column="regenerated", value=float(value)))
    fmt = (lambda v: f"{v:.0f}") if count else (lambda v: f"{v:.3f}")
    return f"| {label} | {fmt(value)} | {fmt(ref)} | {'**FLAG**' if flag else ''} |"


def head(title, *notes):
    _CUR.update(sec=title.split(".")[0], n=0)
    L.extend([f"## {title}", ""])
    for n in notes:
        L.extend([n, ""])


def checks(sec, rows):
    L.extend(["| Item | Regenerated | Reference | Flag |", "|---|---|---|---|"])
    L.extend(check(sec, *r) for r in rows)
    L.append("")


def md(df, index=True):
    try:
        return df.to_markdown(index=index, floatfmt=".3f")
    except ImportError:
        return "```\n" + df.round(3).to_string(index=index) + "\n```"


def _lab(v):
    if isinstance(v, tuple):
        return ", ".join(_lab(x) for x in v)
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def table(df, index=True):
    L.extend([md(df, index), ""])
    _CUR["n"] += 1
    d = df.reset_index() if index else df.reset_index(drop=True)
    d.columns = [_lab(c) for c in d.columns]
    keys = [c for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])]
    if index:
        keys = list(dict.fromkeys([_lab(n) if n is not None else "index" for n in df.index.names] + keys))
    for i, r in d.iterrows():
        row = " / ".join(_lab(r[k]) for k in keys) if keys else str(i)
        for c in d.columns:
            if c in keys or not pd.api.types.is_numeric_dtype(d[c]) or pd.isna(r[c]):
                continue
            VALS.append(dict(section=_CUR["sec"], table=f"t{_CUR['n']}", row=row, column=c, value=float(r[c])))


def wilcox(x):
    x = np.asarray(x, float)
    nz = x[np.abs(x) > 1e-12]
    return float(stats.wilcoxon(nz).pvalue) if len(nz) else 1.0


def nogueira(Z):
    M, d = Z.shape
    kbar = Z.sum(1).mean()
    if kbar <= 0 or kbar >= d:
        return np.nan
    ph = Z.mean(0)
    return 1 - (M / (M - 1) * ph * (1 - ph)).mean() / ((kbar / d) * (1 - kbar / d))


def fold_names(d, X_df, y):
    """Encoded names per fold, with the same cap and fit as run.py (C-040)."""
    nm = {}
    for fold in FOLDS:
        split = load_split(d, *fold, str(root / "splits"))
        tr = np.asarray(split["train"])
        if BY_ID[d].capped:
            tr = cap_training_rows(tr, y, split["seed"])
        nm[fold] = list(make_preprocessor(X_df).fit(X_df.iloc[tr]).get_feature_names_out())
    return nm


main = pd.read_csv(syn / "main.csv")
flip = pd.read_csv(syn / "signflip.csv")
abl_main = pd.read_csv(syn / "ablation_main.csv")
abl = pd.concat([abl_main, pd.read_csv(syn / "ablation_signflip.csv")], ignore_index=True)
raw_syn = pd.read_csv(syn / "contrast_raw_main.csv")
base = pd.read_csv(syn / "baselines_main.csv")
R3 = ["min_class_own_recall", "signal_recall", "n_noise_selected"]

# ------------------------------------------------------------------ A. C-013
head("A. C-013 main grid (`main.csv`)", f"{len(main[CELL].drop_duplicates())} cells. Means over cells.")
pc01 = main[(main.method == "per_class_union") & (main.q == .01)]
ge05 = main[(main.method == "global_equal") & (main.q == .05)]
a = pd.concat({"per_class_q01": pc01.groupby("delta")[R3].mean(), "global_q05": ge05.groupby("delta")[R3].mean()}, axis=1)
a.columns = [f"{x}:{y}" for x, y in a.columns]
table(a)
rows = []
for dl, vals in {.5: ((.14, .56, 1.9), (.16, .57, 1.9)), .75: ((.40, .76, 3.4), (.43, .78, 3.4)),
                 1.0: ((.69, .88, 4.1), (.72, .89, 5.2))}.items():
    for src, tag, v in ((pc01, "per-class q.01", vals[0]), (ge05, "global q.05", vals[1])):
        m = src[src.delta == dl][R3].mean()
        rows += [(f"δ {dl:g} {tag} {lab}", m[c], r) for c, lab, r in zip(R3, ("smallest", "signal", "noise"), v)]
k10 = (pc01[pc01.K == 10][R3].mean(), ge05[ge05.K == 10][R3].mean())
rows += [("K=10 per-class q.01 smallest", k10[0].iloc[0], .45), ("K=10 global q.05 smallest", k10[1].iloc[0], .42),
         ("K=10 per-class q.01 noise", k10[0].iloc[2], 5.3), ("K=10 global q.05 noise", k10[1].iloc[2], 5.3)]
samq = main.pivot_table(index=["q"] + CELL, columns="method", values=R3)
for q, r_noise in zip(QS, (1.2, 2.7, 10.2)):
    s = samq.xs(q, level="q")
    rows.append((f"same q {q:g}: per-class minus global, noise", (s[("n_noise_selected", "per_class_union")] - s[("n_noise_selected", "global_equal")]).mean(), r_noise))
checks("A", rows)
pr = main[main.method.isin(["global_prior", "global_equal"])].pivot_table(index=["ir", "q"], columns="method", values="min_class_own_recall")
pr["prior_minus_equal"] = pr.global_prior - pr.global_equal
table(pr)
checks("A", [("IR 200 q.05 prior smallest", pr.loc[(200, .05), "global_prior"], .40),
             ("IR 200 q.05 equal smallest", pr.loc[(200, .05), "global_equal"], .44)])

# ------------------------------------------------------------------ B. C-014
head("B. C-014 sign-flip (`signflip.csv`)", "Matching cells: same δ, K, IR, noise and replicate in `main.csv`.")
fq = flip.pivot_table(index="q", columns="method", values=R3)
b = pd.DataFrame({"per_class_smallest": fq[("min_class_own_recall", "per_class_union")],
                  "global_smallest": fq[("min_class_own_recall", "global_equal")],
                  "signal_diff": fq[("signal_recall", "per_class_union")] - fq[("signal_recall", "global_equal")],
                  "per_class_noise": fq[("n_noise_selected", "per_class_union")],
                  "global_noise": fq[("n_noise_selected", "global_equal")]})
b["noise_diff"] = b.per_class_noise - b.global_noise
pcm = main[main.method == "per_class_union"].set_index(["q"] + CELL)[R3]
pcf = flip[flip.method == "per_class_union"].set_index(["q"] + CELL)[R3]
mt = pcm.join(pcf, lsuffix="_noflip", rsuffix="_flip", how="inner")
wf = mt.groupby("q")[["min_class_own_recall_noflip", "min_class_own_recall_flip", "signal_recall_noflip", "signal_recall_flip"]].mean()
wf["signal_drop"] = wf.signal_recall_noflip - wf.signal_recall_flip
table(b)
table(wf)
k10f = flip[(flip.K == 10) & (flip.q == .2)].groupby("method").min_class_own_recall.mean()
rows = []
for q, s1, s2, sd, nd, nf, fl in zip(QS, (.045, .078, .195), (.023, .036, .091), (.02, .03, .04), (1.0, 2.6, 8.9), (.41, None, .63), (.05, None, .20)):
    rows += [(f"q {q:g} per-class smallest", b.loc[q, "per_class_smallest"], s1), (f"q {q:g} global smallest", b.loc[q, "global_smallest"], s2),
             (f"q {q:g} signal difference", b.loc[q, "signal_diff"], sd), (f"q {q:g} noise difference", b.loc[q, "noise_diff"], nd)]
    if nf is not None:
        rows += [(f"q {q:g} per-class smallest, no flip", wf.loc[q, "min_class_own_recall_noflip"], nf),
                 (f"q {q:g} per-class smallest, flip", wf.loc[q, "min_class_own_recall_flip"], fl)]
rows += [("K=10 q.20 per-class smallest", k10f["per_class_union"], .19), ("K=10 q.20 global smallest", k10f["global_equal"], .07),
         ("signal drop, lowest over q", wf.signal_drop.min(), .06), ("signal drop, highest over q", wf.signal_drop.max(), .08)]
checks("B", rows)

# ------------------------------------------------------------------ C. C-019
head("C. C-019 ablations (`ablation_main.csv`, `ablation_signflip.csv`)",
     "Absolute minus signed is paired within cell, method and q. Matched size: signed relevance, per-class union minus global top-|U|.")
w = abl.pivot_table(index=["design", "method", "q"] + CELL, columns="relevance", values=["min_class_own_recall", "n_noise_selected"])
ds = pd.DataFrame({m: w[(m, "absolute")] - w[(m, "signed")] for m in ("min_class_own_recall", "n_noise_selected")}).reset_index()
allm = ds.groupby("design")[["min_class_own_recall", "n_noise_selected"]].mean()
pcu = ds[ds.method == "per_class_union"].groupby("design")[["min_class_own_recall", "n_noise_selected"]].mean()
table(allm)
table(pcu)
rows = [("main, all methods: smallest", allm.loc["main"].iloc[0], -.051), ("main, all methods: noise", allm.loc["main"].iloc[1], .32),
        ("sign-flip, all methods: smallest", allm.loc["signflip"].iloc[0], -.007), ("sign-flip, all methods: noise", allm.loc["signflip"].iloc[1], .44),
        ("main, per-class: smallest", pcu.loc["main"].iloc[0], -.020), ("main, per-class: noise", pcu.loc["main"].iloc[1], 1.45),
        ("sign-flip, per-class: smallest", pcu.loc["signflip"].iloc[0], -.003), ("sign-flip, per-class: noise", pcu.loc["signflip"].iloc[1], 1.42)]
checks("C", rows)
s = abl[(abl.relevance == "signed") & abl.method.isin(["per_class_union", "global_equal_matched"])]
p = s.pivot_table(index=["design", "q"] + CELL, columns="method", values="min_class_own_recall").reset_index()
p["d"] = p.per_class_union - p.global_equal_matched


def hlt(g):
    return pd.Series(dict(mean_diff=g.d.mean(), higher=int((g.d > 0).sum()), lower=int((g.d < 0).sum()), tied=int((g.d == 0).sum())))


byq = p.groupby(["design", "q"])[["d"]].apply(hlt)
byk = p.groupby(["design", "K"])[["d"]].apply(hlt)
byqk = p.groupby(["design", "q", "K"])[["d"]].apply(hlt)
table(byq)
table(byk)
byqk.to_csv(out / "section6_c019_by_q_k.csv")
rows = []
for q, md_, h, lo, t in ((.01, -.010, 26, 38, 296), (.05, -.029, 28, 56, 276), (.2, .001, 52, 50, 258)):
    v = byq.loc[("main", q)]
    rows.append((f"main q {q:g} mean difference", v.mean_diff, md_))
    rows += [(f"main q {q:g} {n}", v[n], r, True) for n, r in (("higher", h), ("lower", lo), ("tied", t))]
rows += [(f"main K {k} mean difference", byk.loc[("main", k), "mean_diff"], r) for k, r in ((3, -.024), (6, -.018), (10, .004))]
rows += [("sign-flip q .20 mean difference", byq.loc[("signflip", .2), "mean_diff"], .026)]
for k, md_, h, lo in ((6, .050, 30, 14), (10, .047, 31, 15)):
    v = byqk.loc[("signflip", .2, k)]
    rows += [(f"sign-flip q .20 K {k} mean difference", v.mean_diff, md_), (f"sign-flip q .20 K {k} higher", v.higher, h, True), (f"sign-flip q .20 K {k} lower", v.lower, lo, True)]
checks("C", rows)

# ------------------------------------------------------------------ D. C-021
head("D. C-021 realised FDP, global subset",
     "**Configuration:** one (q, δ, K, IR, noise) combination, with FDP averaged over its 5 replicates. FDP = V / max(|S|, 1). "
     "SE = replicate SD / sqrt(5). A configuration counts when mean FDP > q + 2 SE. Primary source: `ablation_main.csv`, signed "
     "relevance, `global_equal`, noise 20 and 200 (36 configurations per q and noise level). `main.csv` is shown as well because it "
     "adds noise 2,000; its noise 20 and 200 rows give the same values on this metric.")


def fdp_tab(frame):
    f = frame.assign(fdp=frame.n_noise_selected / frame.n_selected.clip(lower=1))
    c = f.groupby(["q", "n_noise", "delta", "K", "ir"]).fdp.agg(["mean", "std"]).reset_index()
    c["above"] = c["mean"] > c.q + 2 * c["std"] / np.sqrt(5)
    return c.groupby(["q", "n_noise"]).agg(configs=("mean", "size"), mean_fdp=("mean", "mean"), above_q_2se=("above", "sum")), c


fd, _ = fdp_tab(abl_main[(abl_main.relevance == "signed") & (abl_main.method == "global_equal")])
fd2, _ = fdp_tab(main[main.method == "global_equal"])
table(fd)
L.extend(["`main.csv`, same definition:", ""])
table(fd2)
fq_all = fd.groupby("q").agg(configs=("configs", "sum"), above=("above_q_2se", "sum"))
table(fq_all)
L.extend(["The log's \"29 of 36\" does not name its q or noise level. It equals the count at q .05, noise 200, which is the comparison below.", ""])
checks("D", [("q .05, noise 20: mean FDP", fd.loc[(.05, 20), "mean_fdp"], .046), ("q .05, noise 200: mean FDP", fd.loc[(.05, 200), "mean_fdp"], .178),
             ("q .05, noise 200: configurations above q + 2 SE", fd.loc[(.05, 200), "above_q_2se"], 29, True)])

# ------------------------------------------------------------------ E. C-024
head("E. C-024 contrast vs raw (`contrast_raw_main.csv`)",
     "Contrast arm: `ablation_main.csv`, signed relevance. Raw arm: `contrast_raw_main.csv`. 360 cells, noise 20 and 200.",
     "**Matched-noise procedure (copied from `analysis/contrast/contrast_summary.py`).** It works per cell, separately for each "
     "method. In a cell, the raw arm has one point per q (.01, .05, .20): noise count on x, recall on y. Points sharing a noise count "
     "are averaged and x is sorted. For each contrast row (one per q), raw recall is read at the contrast row's noise count by "
     "piecewise-linear interpolation (`numpy.interp`). Outside raw's noise range in that cell, `numpy.interp` holds the nearest "
     "endpoint's recall constant; it does not extrapolate. Such points are flagged. The gain is contrast recall minus that raw recall, "
     "averaged over cells within q. It is not computed on means. Both all points and interpolated-only points are reported.")
c_arm = abl_main[(abl_main.relevance == "signed") & abl_main.method.isin(["per_class_union", "global_equal", "global_equal_matched"])].assign(transform="contrast")
d = pd.concat([c_arm, raw_syn], ignore_index=True)
own = d[d.method != "global_equal_matched"]
t = own.pivot_table(index=["method", "q"], columns="transform", values=["min_class_own_recall", "mean_own_recall", "n_noise_selected"])
pp = own.pivot_table(index=["method", "q"] + CELL, columns="transform", values="min_class_own_recall").reset_index()
pp["d"] = pp.contrast - pp.raw
hl = pp.groupby(["method", "q"]).agg(higher=("d", lambda x: int((x > 0).sum())), lower=("d", lambda x: int((x < 0).sum())), tied=("d", lambda x: int((x == 0).sum())))
e = pd.DataFrame({"contrast_smallest": t[("min_class_own_recall", "contrast")], "raw_smallest": t[("min_class_own_recall", "raw")],
                  "mean_own_diff": t[("mean_own_recall", "contrast")] - t[("mean_own_recall", "raw")],
                  "noise_diff": t[("n_noise_selected", "contrast")] - t[("n_noise_selected", "raw")]}).join(hl)
table(e)


def at_noise(g, target, col):
    g = g.groupby("n_noise_selected")[col].mean().sort_index()
    x, y = g.index.to_numpy(float), g.to_numpy(float)
    return float(np.interp(target, x, y)), bool(target < x.min() or target > x.max())


mrows = []
for method in ("global_equal", "per_class_union"):
    for key, g in d[d.method == method].groupby(CELL):
        gc, gr = g[g["transform"] == "contrast"], g[g["transform"] == "raw"]
        for _, row in gc.iterrows():
            v, ext = at_noise(gr, row.n_noise_selected, "min_class_own_recall")
            mrows.append(dict(method=method, q=row.q, gain=row.min_class_own_recall - v, extrapolated=ext))
mn = pd.DataFrame(mrows)
mall = mn.groupby(["method", "q"]).agg(gain_all=("gain", "mean"), share_outside_range=("extrapolated", "mean"))
mint = mn[~mn.extrapolated].groupby(["method", "q"]).agg(gain_interpolated_only=("gain", "mean"), n=("gain", "size"))
table(mall.join(mint))
sz = d[(d.method == "global_equal_matched") & (d.q == .05)].groupby("transform").min_class_own_recall.mean()
rowfb = float((raw_syn.fallback_classes > 0).mean())
cellfb = float(raw_syn.groupby(CELL).fallback_classes.max().gt(0).mean())
L.extend([f"Raw fallback: {rowfb:.3f} of rows (cell × method × q, as in `contrast_summary.py`) have at least one class falling back; "
          f"{cellfb:.3f} of cells do at some q.", "",
          "**|Σφ|/Σ|φ|:** not stored in any result CSV. Section M computes it on a small pre-stated subset.", ""])
rows = []
for q, gc_, gr_, pc_, pr_, gain, gi in zip(QS, (.454, .505, .602), (.233, .274, .378), (.474, .548, .703), (.338, .389, .486), (.17, .20, .27), (.17, .20, .24)):
    rows += [(f"global q {q:g} contrast", e.loc[("global_equal", q), "contrast_smallest"], gc_), (f"global q {q:g} raw", e.loc[("global_equal", q), "raw_smallest"], gr_),
             (f"per-class q {q:g} contrast", e.loc[("per_class_union", q), "contrast_smallest"], pc_), (f"per-class q {q:g} raw", e.loc[("per_class_union", q), "raw_smallest"], pr_),
             (f"global q {q:g} matched-noise gain", mall.loc[("global_equal", q), "gain_all"], gain),
             (f"global q {q:g} matched-noise gain, interpolated only", mint.loc[("global_equal", q), "gain_interpolated_only"], gi)]
g = e.loc["global_equal"]
rows += [("global, contrast higher: lowest over q", g.higher.min(), 175, True), ("global, contrast higher: highest over q", g.higher.max(), 182, True),
         ("global, contrast lower: lowest over q", g.lower.min(), 2, True), ("global, contrast lower: highest over q", g.lower.max(), 8, True),
         ("global mean own recall difference: lowest", g.mean_own_diff.min(), .08), ("global mean own recall difference: highest", g.mean_own_diff.max(), .09),
         ("global noise difference: lowest", g.noise_diff.min(), 1.0), ("global noise difference: highest", g.noise_diff.max(), 1.9),
         ("matched size q .05 contrast", sz["contrast"], .58), ("matched size q .05 raw", sz["raw"], .36), ("raw fallback rate", rowfb, .24)]
checks("E", rows)

# ------------------------------------------------------------------ F. C-025
head("F. C-025 real contrast vs raw (`results_full`, 17 datasets)",
     "`cs_svf_global_raw` vs `cs_svf_global`, q .05. Means over 10 folds, status ok. Names use the capped-fold mapping (C-040). "
     "Size is the mean over folds, then the median over datasets, as in `real_contrast_summary.py`.")
REAL = [39, 181, 40691, 2, 35, 40498, 1466, 5, 40707, 40685, 1515, 40670, 1476, 1106, 40672, 1113, 1596]
frows = []
fb_n, fb_t = 0, 0
for dsid in REAL:
    res = full / str(dsid)
    f1 = {(lab, c): pd.read_csv(res / f"{lab}__{c}.csv").query("status == 'ok'").macro_f1.mean()
          for lab in ("cs_svf_global", "cs_svf_global_raw") for c in CL}
    X_raw, y_raw, _ = load_raw(dsid, str(root / "openml_cache"))
    X_df, y, _ = clean(X_raw, y_raw, BY_ID[dsid])
    nm = fold_names(dsid, X_df, y)
    uni = sorted(set().union(*nm.values()))
    pos = {n: i for i, n in enumerate(uni)}
    Z = {lab: np.zeros((len(FOLDS), len(uni)), int) for lab in ("cs_svf_global", "cs_svf_global_raw")}
    jac, ks = [], {lab: [] for lab in Z}
    for i, fold in enumerate(FOLDS):
        S = {}
        for lab in Z:
            js = json.loads((res / "subsets" / f"{lab}_r{fold[0]}_f{fold[1]}.json").read_text())
            S[lab] = {nm[fold][j] for j in js["union"]}
            Z[lab][i, [pos[n] for n in S[lab]]] = 1
            ks[lab].append(len(js["union"]))
            if lab == "cs_svf_global_raw" and js.get("fallback") is not None:
                v = js["fallback"] if isinstance(js["fallback"], list) else [js["fallback"]]
                fb_t += len(v)
                fb_n += sum(bool(t_) for t_ in v)
        a_, b_ = S["cs_svf_global"], S["cs_svf_global_raw"]
        jac.append(len(a_ & b_) / len(a_ | b_))
    frows.append(dict(dataset=names[dsid], **{f"dF1_{c}": f1[("cs_svf_global_raw", c)] - f1[("cs_svf_global", c)] for c in CL},
                      k_contrast=np.mean(ks["cs_svf_global"]), k_raw=np.mean(ks["cs_svf_global_raw"]), median_jaccard=float(np.median(jac)),
                      nogueira_contrast=nogueira(Z["cs_svf_global"]), nogueira_raw=nogueira(Z["cs_svf_global_raw"])))
F = pd.DataFrame(frows).set_index("dataset")
F.to_csv(out / "section6_real_contrast_vs_raw.csv")
table(F)
nn = F[["nogueira_contrast", "nogueira_raw"]].dropna()
dn = (nn.nogueira_raw - nn.nogueira_contrast).to_numpy()
rows = []
for c, m_, p_ in zip(CL, (-.002, -.003, .001), (.95, .45, .43)):
    x = F[f"dF1_{c}"]
    L.append(f"- {c}: raw minus contrast median {x.median():+.4f}, mean {x.mean():+.4f}, raw p {wilcox(x):.3f}")
    rows += [(f"{c} median", x.median(), 0), (f"{c} mean", x.mean(), m_), (f"{c} Wilcoxon p", wilcox(x), p_)]
L.extend([f"- Nogueira, raw minus contrast: n {len(nn)}, median {np.median(dn):+.3f}, raw p {wilcox(dn):.3f}",
          f"- Raw fallback: {fb_n} of {fb_t} class-folds", ""])
rows += [(f"GCM contrast minus raw, {c}", -F.loc["GCM", f"dF1_{c}"], r) for c, r in zip(CL, (.044, .038, .019))]
rows += [("median Jaccard", F.median_jaccard.median(), .88), ("Jaccard minimum", F.median_jaccard.min(), .66), ("Jaccard maximum", F.median_jaccard.max(), 1.0),
         ("median size, contrast", F.k_contrast.median(), 31.9), ("median size, raw", F.k_raw.median(), 28.5),
         ("Nogueira raw minus contrast, median", np.median(dn), -.017), ("contrast more stable, datasets", int((dn < 0).sum()), 11, True),
         ("raw more stable, datasets", int((dn > 0).sum()), 4, True), ("Nogueira p", wilcox(dn), .083),
         ("wine-white contrast Nogueira", F.loc["wine-quality-white", "nogueira_contrast"], .53), ("wine-white raw Nogueira", F.loc["wine-quality-white", "nogueira_raw"], .10),
         ("gas-drift contrast Nogueira", F.loc["gas-drift", "nogueira_contrast"], .82), ("gas-drift raw Nogueira", F.loc["gas-drift", "nogueira_raw"], .45),
         ("shuttle contrast Nogueira", F.loc["shuttle", "nogueira_contrast"], .65), ("shuttle raw Nogueira", F.loc["shuttle", "nogueira_raw"], .94),
         ("raw fallback, class-folds", fb_n, 79, True), ("raw fallback, denominator", fb_t, 1380, True)]
checks("F", rows)

# ------------------------------------------------------------------ G. C-026
head("G. C-026 synthetic baselines (`baselines_main.csv`)", "Baselines cut at |cs_svf_global| for the same cell and q (matched size), compared with `ablation_main.csv` signed `global_equal`. Means over 360 cells.")
gl = abl_main[(abl_main.relevance == "signed") & (abl_main.method == "global_equal")]
gq = gl[gl.q == .05].set_index(CELL)
rows_t, rows = [dict(selector="cs_svf_global", size=gq.n_selected.mean(), smallest=gq.min_class_own_recall.mean(), noise=gq.n_noise_selected.mean())], []
refs = {"anova": (.515, 1.65, 53, 58), "shap_topk": (.395, 3.10, 132, 36), "gain": (.438, 7.26, 127, 74), "mrmr": (.300, 4.33, 185, 29)}
for sel, (rs, rn, rh, rl) in refs.items():
    bq = base[(base.selector == sel) & (base.size_rule == "@0.05")].set_index(CELL)
    dif = (gq.min_class_own_recall - bq.min_class_own_recall).dropna()
    rows_t.append(dict(selector=sel, size=bq.n_selected.mean(), smallest=bq.min_class_own_recall.mean(), noise=bq.n_noise_selected.mean(),
                       cs_higher=int((dif > 0).sum()), cs_lower=int((dif < 0).sum())))
    rows += [(f"{sel} smallest", bq.min_class_own_recall.mean(), rs), (f"{sel} noise", bq.n_noise_selected.mean(), rn),
             (f"CS-SVF higher than {sel}, cells", int((dif > 0).sum()), rh, True), (f"CS-SVF lower than {sel}, cells", int((dif < 0).sum()), rl, True)]
table(pd.DataFrame(rows_t), index=False)
bn = base[base.size_rule == "@0.05"].groupby(["selector", "n_noise"]).min_class_own_recall.mean().unstack()
bn.loc["cs_svf_global"] = gl[gl.q == .05].groupby("n_noise").min_class_own_recall.mean()
table(bn)
own_s = base[base.size_rule == "own"].groupby("selector")[["n_selected", "n_noise_selected", "mean_own_recall"]].mean()
table(own_s)
rankers = own_s.drop(index="boruta").n_noise_selected
rows += [("mean size q .05", gq.n_selected.mean(), 18.9), ("cs_svf_global smallest", gq.min_class_own_recall.mean(), .505), ("cs_svf_global noise", gq.n_noise_selected.mean(), 1.94)]
for sel, a20, a200 in (("cs_svf_global", .54, .47), ("shap_topk", .46, .33), ("gain", .54, .34)):
    rows += [(f"{sel} recall, noise 20", bn.loc[sel, 20], a20), (f"{sel} recall, noise 200", bn.loc[sel, 200], a200)]
rows += [("Boruta own-size noise", own_s.loc["boruta", "n_noise_selected"], .95), ("Boruta own-size size", own_s.loc["boruta", "n_selected"], 15.1),
         ("Boruta mean own recall", own_s.loc["boruta", "mean_own_recall"], .62), ("cs_svf_global mean own recall q .05", gq.mean_own_recall.mean(), .74),
         ("inner-CV rankers' noise: lowest", rankers.min(), 7), ("inner-CV rankers' noise: highest", rankers.max(), 23)]
checks("G", rows)

# ------------------------------------------------------------------ load benchmark rows (same rule as final_analysis_v2)
frames = []
for dsid in sorted(int(p.name) for p in full.iterdir() if p.is_dir() and p.name.isdigit()):
    for f in (full / str(dsid)).glob("*__*.csv"):
        if f.name.rsplit("__", 1)[0] in ABLATION:
            continue
        frames.append(pd.read_csv(f, usecols=["dataset_id", "repeat", "fold", "selector", "classifier", "mode", "n_selected_union", "p",
                                              "macro_f1", "balanced_acc", "status", "selection_time_s"]))
D = pd.concat(frames, ignore_index=True)
D["sel"] = D.selector.where(D["mode"] == "global", D.selector + " " + D["mode"])
D["ds"] = D.dataset_id.map(names)
ok = D[D.status == "ok"]
G = ok.groupby(["sel", "ds", "dataset_id", "classifier"]).agg(folds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), balanced_acc=("balanced_acc", "mean"),
                                                              k=("n_selected_union", "median"), p=("p", "median")).reset_index()
complete = G[G.folds == 10]
xg = ok[ok.classifier == "xgb"].assign(frac=lambda x: x.n_selected_union / x.p)
PF = xg.groupby(["sel", "ds"]).agg(frac=("frac", "median"), k=("n_selected_union", "median"), p=("p", "median"), n=("frac", "size")).reset_index()
PF = PF[PF.n == 10]


def wide(metric, c, labels):
    return complete[(complete.classifier == c) & complete.sel.isin(labels)].pivot(index="ds", columns="sel", values=metric)


# ------------------------------------------------------------------ H. Powershap
head("H. Powershap (C-033): retained fraction and large losses",
     "Canonical retained fraction: median over datasets of the per-dataset median over folds of k/p (xgb rows, status ok, all 10 folds).")
frac = {s: PF[PF.sel == s].set_index("ds").frac for s in ("powershap", "cs_svf_global", "shap_topk")}
table(pd.DataFrame({s: dict(median_retained_fraction=v.median(), datasets=len(v)) for s, v in frac.items()}))
checks("H", [("powershap retained fraction", frac["powershap"].median(), .26), ("cs_svf_global retained fraction", frac["cs_svf_global"].median(), .63),
             ("shap_topk retained fraction", frac["shap_topk"].median(), .56)])
wp = wide("macro_f1", "xgb", ["powershap", "cs_svf_global"]).dropna()
los = (wp.powershap - wp.cs_svf_global)
kk = PF[PF.sel.isin(["powershap", "cs_svf_global"])].pivot(index="ds", columns="sel", values="k")
big = pd.DataFrame({"xgb_diff": los[los < -.03], "k_powershap": kk.powershap, "k_cs_svf_global": kk.cs_svf_global, "p": PF[PF.sel == "powershap"].set_index("ds").p}).dropna().sort_values("xgb_diff")
L.extend([f"Datasets where Powershap loses more than .03 xgb macro-F1 to cs_svf_global ({len(big)}):", ""])
table(big)
big.to_csv(out / "section6_powershap_losses.csv")
L.extend([f"\"4 versus 50\" is {'reproduced' if ((kk.powershap == 4) & (kk.cs_svf_global == 50)).any() else 'NOT reproduced'} as a median-k pair among all datasets; "
          f"\"9 versus 47\" is {'reproduced' if ((kk.powershap == 9) & (kk.cs_svf_global == 47)).any() else 'NOT reproduced'}. "
          f"The nearest pair to the first is first-order-theorem-proving at {kk.loc['first-order-theorem-proving', 'powershap']:g} versus "
          f"{kk.loc['first-order-theorem-proving', 'cs_svf_global']:g}; `powershap_summary.py` prints k with `:.0f`, which would show 3.5 as 4.", ""])

# ------------------------------------------------------------------ I. GCM
head("I. GCM: selector minus all features", "Mean macro-F1 over 10 folds minus all features' mean. Negative means a loss against all features. k is the median over folds (xgb rows).")
gsel = ["cs_svf_global", "shap_topk", "shap_topk@eq", "cs_svf_rank"]
gcm = {}
for s in gsel:
    gcm[s] = {c: float(complete[(complete.ds == "GCM") & (complete.classifier == c) & (complete.sel == s)].macro_f1.iloc[0]
                       - complete[(complete.ds == "GCM") & (complete.classifier == c) & (complete.sel == "all")].macro_f1.iloc[0]) for c in CL}
    gcm[s]["median_k"] = float(PF[(PF.sel == s) & (PF.ds == "GCM")].k.iloc[0])
GT = pd.DataFrame(gcm).T
table(GT)
less = {c: GT.loc["shap_topk", c] > GT.loc["cs_svf_global", c] for c in CL}
L.extend(["**Claim check, own-size SHAP top-k lost less than CS-SVF on GCM:** " + ", ".join(f"{c} {'true' if v else 'false'}" for c, v in less.items())
          + f". The SHAP top-k row uses k = {GT.loc['shap_topk', 'median_k']:.0f}, against {GT.loc['cs_svf_global', 'median_k']:.0f} for CS-SVF, so this is not a comparison at equal size. "
          f"At equal size (`shap_topk@eq`): " + ", ".join(f"{c} {GT.loc['shap_topk@eq', c]:+.3f} vs {GT.loc['cs_svf_global', c]:+.3f}" for c in CL) + ".", ""])
checks("I", [(f"cs_svf_global minus all, {c}", GT.loc["cs_svf_global", c], r) for c, r in zip(CL, (-.04, -.04, -.14))])

# ------------------------------------------------------------------ J. own-size k
head("J. Own-size median k and retained fraction",
     "Median over datasets of the per-dataset median `n_selected_union` (xgb rows, status ok). Wide: p ≥ 300, as in Section 5.")
jr, rows = [], []
refs_j = {"overall": ((23, 27.5), (.555, .630)), "wide": (None, (.150, .207)), "other": (None, (.666, .826))}
for grp, mask in (("overall", lambda x: x.p > 0), ("wide", lambda x: x.p >= 300), ("other", lambda x: x.p < 300)):
    row = dict(group=grp)
    for i, s in enumerate(("shap_topk", "cs_svf_global")):
        v = PF[PF.sel == s]
        v = v[mask(v)]
        row.update({f"k_{s}": v.k.median(), f"frac_{s}": v.frac.median(), f"n_{s}": len(v)})
        rk, rf = refs_j[grp]
        if rk:
            rows.append((f"{grp} median k, {s}", v.k.median(), rk[i]))
        rows.append((f"{grp} retained fraction, {s}", v.frac.median(), rf[i]))
    jr.append(row)
table(pd.DataFrame(jr), index=False)
checks("J", rows)

# ------------------------------------------------------------------ K. losses
head("K. Datasets where cs_svf_global loses (difference < -.005)",
     "Same rule as `results_summary` §3: means over 10 folds, status ok, complete datasets only. The strongest non-Shapley baseline is chosen per classifier by mean macro-F1, excluding the random control.")
sels = sorted(complete.sel.unique())
strongest = {}
for c in CL:
    cand = [s for s in sels if s.split("@")[0].split(" ")[0] in NON_SHAPLEY - {"random"}]
    strongest[c] = complete[(complete.classifier == c) & complete.sel.isin(cand)].groupby("sel").macro_f1.mean().idxmax()
stored = pd.read_csv(root / "analysis_final_v2/wins_ties_losses.csv")
krows, mism = [], 0
for metric in ("macro_f1", "balanced_acc"):
    for c in CL:
        for other in ("shap_topk", "shap_topk@eq", "powershap", strongest[c]):
            w_ = wide(metric, c, ["cs_svf_global", other]).dropna()
            x = (w_["cs_svf_global"] - w_[other]).sort_values()
            ls = x[x < -TIE]
            krows.extend(dict(metric=metric, classifier=c, vs=other, dataset=k_, difference=v_) for k_, v_ in ls.items())
            ref = stored[(stored.metric == metric) & (stored.classifier == c) & (stored.vs == other)].losses.iloc[0]
            mism += int(ref != len(ls))
            txt = ", ".join(f"{k_} {v_:+.3f}" for k_, v_ in ls.items()) or "none"
            L.append(f"- {metric}, {c}, vs {other} ({len(ls)} of {len(x)}): {txt}")
L.append("")
pd.DataFrame(krows).to_csv(out / "section6_losses.csv", index=False)
checks("K", [("loss counts differing from `wins_ties_losses.csv`", mism, 0, True)])

# ------------------------------------------------------------------ L. val50
vids = sorted(int(p.parent.name) for p in full.glob("*/shap_select_val50__xgb.csv"))
vn = [names[i] for i in vids]
tm = ok[(ok.sel == "shap_select") & (ok.classifier == "xgb")].groupby("ds").selection_time_s.median().sort_values()
fastest = list(tm.index[:8])
head("L. Shap-select validation share (`shap_select_val50`)",
     f"**The 8 datasets:** {', '.join(sorted(vn))}.",
     "**How they were chosen:** the concept log says \"the 8 fastest datasets\". Neither the launcher nor the log records a rule beyond that "
     "(`shap_select_val50_d016.log` only shows the run order). Check against the stored default arm's median xgb selection time over "
     f"status-ok folds: the 8 fastest are {', '.join(fastest)}; {len(set(fastest) & set(vn))} of the 8 coincide. So \"8 fastest\" is not "
     "reproduced exactly from the stored times; those are not necessarily the times available when the arm was chosen.")
lr = []
for c in CL:
    for ds_ in vn:
        row = dict(dataset=ds_, classifier=c)
        for s in ("shap_select", "shap_select_val50", "cs_svf_global"):
            v = G[(G.ds == ds_) & (G.classifier == c) & (G.sel == s)]
            row[s] = float(v.macro_f1.iloc[0]) if len(v) else np.nan
            row[f"folds_{s}"] = int(v.folds.iloc[0]) if len(v) else 0
            row[f"k_{s}"] = float(v.k.iloc[0]) if len(v) else np.nan
        lr.append(row)
LR = pd.DataFrame(lr)
LR.to_csv(out / "section6_val50.csv", index=False)
table(LR[["dataset", "classifier", "shap_select", "shap_select_val50", "cs_svf_global", "k_shap_select", "k_shap_select_val50", "k_cs_svf_global", "folds_shap_select", "folds_shap_select_val50"]], index=False)
for c in CL:
    z = LR[LR.classifier == c]
    a1, a2 = z.shap_select_val50 - z.shap_select, z.shap_select_val50 - z.cs_svf_global
    L.append(f"- {c}: median val50 minus default {a1.median():+.3f} (raw p {wilcox(a1.dropna()):.3f}); median val50 minus cs_svf_global {a2.median():+.3f} (raw p {wilcox(a2.dropna()):.3f}); val50 beats cs_svf_global on {int((a2 > 0).sum())} of {int(a2.notna().sum())}")
L.append("")
x_ = LR[LR.classifier == "xgb"].set_index("dataset")
rows = []
for ds_, r1, r2 in (("ecoli", .546, .768), ("yeast", .401, .516), ("anneal", .598, .691), ("thyroid-new", .809, .882), ("cardiotocography", .830, .871)):
    rows += [(f"{ds_} default xgb", x_.loc[ds_, "shap_select"], r1), (f"{ds_} val50 xgb", x_.loc[ds_, "shap_select_val50"], r2)]
checks("L", rows)

# ------------------------------------------------------------------ M. common-mode ratio
head("M. Common-mode ratio |Σ_k φ| / Σ_k |φ|",
     "**Definition.** The frozen `CSSVF.fit` runs unchanged (default B = 10, 4 threads). Inside this process only, `contrast_attributions` is wrapped "
     "to read its input φ and then returns the original result, so selection is not altered. φ[i, k, j] is the TreeSHAP contribution of feature j to "
     "the margin of class k on held-out sample i, from every cross-fitted half of every resample (20 surrogate fits). Shadow features and the bias "
     "column are excluded. For each real feature j, r[i, j] = |Σ_k φ[i, k, j]| / Σ_k |φ[i, k, j]| over samples where the denominator is nonzero, and "
     "R_j is the median of r[i, j] over those samples. Features with no nonzero attribution have no R_j. Per cell or dataset, the table gives the median "
     "and IQR of R_j over features. The summary gives the median of each column over cells.",
     "**Pre-stated subset.** Synthetic main design: δ .75, K {3, 6, 10}, IR {10, 200}, noise 20, replicate 0, grid seeds (6 cells). Real: dermatology, "
     "yeast and allbp, repeat 0 fold 0, preprocessed as in `run.py`. `subset matches` compares the wrapped fit's union with the stored `cs_svf` subset.")
import time  # noqa: E402

import cssvf.selectors.cs_svf as cs_svf_module  # noqa: E402
from cssvf.selectors.cs_svf import CSSVF, CSSVFConfig  # noqa: E402
from cssvf.synthetic import GRID_MIN_CLASS, make_class_specific  # noqa: E402
sys.path.insert(0, str(root / "scripts"))
from synthetic_seeds import cell_seed  # noqa: E402

_orig_contrast = cs_svf_module.contrast_attributions


def common_mode(X, y, seed):
    """Fit frozen CS-SVF and return (feature-level R_j, union, n features with nonzero attribution, seconds)."""
    p = X.shape[1]
    pooled = [[] for _ in range(p)]

    def wrapper(phi):
        real = phi[:, :, :p]
        num, den = np.abs(real.sum(axis=1)), np.abs(real).sum(axis=1)
        for j in range(p):
            keep = den[:, j] > 0
            if keep.any():
                pooled[j].append(num[keep, j] / den[keep, j])
        return _orig_contrast(phi)

    t0 = time.perf_counter()
    cs_svf_module.contrast_attributions = wrapper
    try:
        model = CSSVF(CSSVFConfig(n_jobs=4)).fit(X, y, seed)
    finally:
        cs_svf_module.contrast_attributions = _orig_contrast
    R = np.array([float(np.median(np.concatenate(v))) for v in pooled if v])
    return R, model.union_, len(R), time.perf_counter() - t0


mrows = []
for K_ in (3, 6, 10):
    for ir_ in (10, 200):
        seed_ = cell_seed(.75, K_, ir_, 20, 0)   # grid seed (scripts/synthetic_seeds.py; audit fix Nov 6, 2026) with rep 0, noise 20, delta .75
        X_, y_, _t = make_class_specific(K_, ir_, 20, delta=.75, min_class=GRID_MIN_CLASS, sign_flip_class=None, seed=seed_)
        R_, _u, nz_, sec_ = common_mode(np.asarray(X_), np.asarray(y_), seed_)
        mrows.append(dict(source="synthetic", case=f"K {K_}, IR {ir_}", p=X_.shape[1], features_nonzero=nz_, median=np.median(R_), q25=np.quantile(R_, .25),
                          q75=np.quantile(R_, .75), seconds=sec_, subset_matches=""))
for ds_ in ("dermatology", "yeast", "allbp"):
    dsid = ids[ds_]
    X_raw, y_raw, _ = load_raw(dsid, str(root / "openml_cache"))
    X_df, y_all, _ = clean(X_raw, y_raw, BY_ID[dsid])
    split = load_split(dsid, 0, 0, str(root / "splits"))
    tr = np.asarray(split["train"])
    if BY_ID[dsid].capped:
        tr = cap_training_rows(tr, y_all, split["seed"])
    X_ = make_preprocessor(X_df).fit_transform(X_df.iloc[tr]).astype(np.float32)
    R_, u_, nz_, sec_ = common_mode(X_, y_all[tr], split["seed"])
    stored_u = json.loads((full / str(dsid) / "subsets" / "cs_svf_r0_f0.json").read_text())["union"]
    mrows.append(dict(source="real", case=ds_, p=X_.shape[1], features_nonzero=nz_, median=np.median(R_), q25=np.quantile(R_, .25),
                      q75=np.quantile(R_, .75), seconds=sec_, subset_matches=str(sorted(u_) == sorted(stored_u))))
MT = pd.DataFrame(mrows)
MT.to_csv(out / "section6_common_mode.csv", index=False)
table(MT, index=False)
table(MT.groupby("source")[["median", "q25", "q75"]].median())
L.extend([f"The log's range (≈ 0.6–0.9, C-024) is compared with the synthetic cells' medians, lowest {MT[MT.source == 'synthetic']['median'].min():.3f} and "
          f"highest {MT[MT.source == 'synthetic']['median'].max():.3f}. Total time {MT.seconds.sum() / 60:.1f} minutes. A ratio of 1 only means a feature's "
          "contributions on that sample share one sign across classes, which includes the case where only one class's trees use the feature. It therefore "
          "does not by itself show a common-mode part shared by several classes, and the ratio falls with K here.", ""])
_ms = MT[MT.source == "synthetic"]["median"]
checks("M", [("synthetic cell median: lowest", _ms.min(), .6), ("synthetic cell median: highest", _ms.max(), .9)])

# ------------------------------------------------------------------ flags
C = pd.DataFrame(CMP)
C.to_csv(out / "section6_compare.csv", index=False)
pd.DataFrame(VALS).to_csv(out / "section6_values.csv", index=False)
fl = C[C.flag]
summary = ["## Flagged differences", "", f"{len(fl)} of {len(C)} compared values are flagged.", ""]
summary += ([md(fl[["section", "item", "regenerated", "ref", "diff"]], index=False), ""] if len(fl) else ["None.", ""])
L[4:4] = summary
(out / "section6_numbers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"wrote {out / 'section6_numbers.md'}; {len(fl)} of {len(C)} flagged")
