"""Paper figures 2-5 (final, approved by [author] on Nov 5, 2026).

Read-only on results: reads stored analysis CSVs and subset JSONs, writes only inside figures/.
Figures are numbered in order of first citation (renumbered Nov 5, 2026: old 3->2, 4->3, 2->4).
Every plotted value quoted in final Section 6 v0.2 (D-026) is compared with that section's
printed value in figures/number_check.csv.

Usage (from the repo root):  python figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "out"
OUT.mkdir(exist_ok=True)
A = ROOT / "analysis_final_v2"
FK = ROOT / "analysis" / "stability_fixedk" / "outputs"
SYN = ROOT / "results" / "synthetic"
PILOT_IDS = {35, 181, 30, 40707, 1106}  # PILOT in analysis/final_v2/final_analysis_v2.py

CS, SHAP, OTHER, INK, MUTED, GRID = "#1f5fae", "#d9541e", "#6f6e69", "#0b0b0b", "#52514e", "#e4e3df"
W2 = 7.48  # double-column width, inches (190 mm)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.axisbelow": True,
})

CHECKS = []


def check(fig, item, value, s6, where, tol=0.00051):
    """s6 is the value printed in Section 6; the default tol is half a unit of its third decimal."""
    CHECKS.append(dict(figure=fig, item=item, plotted=round(float(value), 4), section6=s6, section6_line=where,
                       ok=abs(float(value) - s6) <= tol))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def dec(v, n=3):
    return f"{v:.{n}f}".lstrip("0")


# ---------------------------------------------------------------- Figure 4: stability (6.3; was Figure 2 before Nov 5 renumbering)
def fig1():
    s = pd.read_csv(A / "stability_per_dataset.csv")
    fx = pd.read_csv(FK / "fixedk_stability_per_dataset.csv").rename(columns={"dataset": "ds"})
    fx = fx[fx.sel.isin(["shap_topk_fixk_own", "shap_topk_fixk_cs"])][["ds", "sel", "nogueira", "jaccard"]]
    d = pd.concat([s, fx], ignore_index=True).dropna(subset=["nogueira"])  # undefined Nogueira is dropped, not 0
    rows = [("cs_svf_global", "CS-SVF", CS, "o", .801, 19),
            ("shap_topk", "SHAP top-k, own size", SHAP, "D", .321, 21),
            ("shap_topk_fixk_own", "SHAP top-k, k fixed at\nits median own size", SHAP, "D", .754, 19),
            ("shap_topk_fixk_cs", "SHAP top-k, k fixed at\nCS-SVF's median size", SHAP, "D", .732, 18),
            ("shap_topk@eq", "SHAP top-k, matched size", SHAP, "D", .792, 19),
            ("powershap", "Powershap", OTHER, "s", .794, 21),
            ("boruta", "Boruta", OTHER, "s", .909, 17),
            ("mrmr@eq", "mRMR, matched size", OTHER, "s", .867, 19),
            ("anova@eq", "ANOVA, matched size", OTHER, "s", .840, 19)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 4.1), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=1.0))
    rng = np.random.default_rng(0)
    ypos = [0, 1.45, 2.45, 3.45, 4.45, 5.9, 6.9, 7.9, 8.9]  # gaps separate CS-SVF, SHAP top-k and the other selectors
    a.axhspan(.85, 5.05, color="#f6f5f2", zorder=0, lw=0)
    for i, (lab, name, col, m, med6, n6) in zip(ypos, rows):
        v = d[d.sel == lab].nogueira.values
        check("4a", f"median Nogueira {lab}", np.median(v), med6, "6.3 Table 9")
        check("4a", f"datasets {lab}", len(v), n6, "6.3 Table 9", tol=0)
        a.scatter(v, i + rng.uniform(-.2, .2, len(v)), s=13, marker=m, facecolor=col, edgecolor="white",
                  linewidth=.35, alpha=.85, zorder=3)
        a.plot([np.median(v)] * 2, [i - .36, i + .36], color=INK, lw=1.5, zorder=4, solid_capstyle="butt")
        a.text(1.05, i, dec(np.median(v)), va="center", ha="left", fontsize=7.5, color=INK)
        a.text(1.3, i, f"{len(v)}", va="center", ha="left", fontsize=7.5, color=MUTED)
    a.text(1.05, -.85, "Median", fontsize=7, color=MUTED, ha="left", va="center")
    a.text(1.3, -.85, "n", fontsize=7, color=MUTED, ha="left", va="center")
    a.set_yticks(ypos)
    a.set_yticklabels([r[1] for r in rows])
    a.set_ylim(9.4, -1.2)
    a.set_xlim(-.05, 1.02)
    a.set_xticks([0, .25, .5, .75, 1])
    a.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    a.set_xlabel("Nogueira index across 10 outer folds")
    a.grid(axis="x", color=GRID, lw=.6)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_title("a  Per-dataset stability", x=-.66)

    # paired numbers quoted in the caption and in 6.3 item 1
    p = pd.concat([s, fx]).pivot_table(index="ds", columns="sel", values="nogueira")
    gap = (p.cs_svf_global - p.shap_topk).dropna()
    check("4a", "paired CS-SVF minus own size, median", gap.median(), .472, "6.3 item 1")
    check("4a", "paired CS-SVF minus own size, n", len(gap), 18, "6.3 item 1", tol=0)
    check("4a", "paired CS-SVF minus own size, higher", (gap > 0).sum(), 17, "6.3 item 1", tol=0)
    c = p.dropna(subset=["cs_svf_global", "shap_topk", "shap_topk_fixk_own"])
    rise = (c.shap_topk_fixk_own - c.shap_topk).median()
    g17 = (c.cs_svf_global - c.shap_topk).median()
    check("4a", "D-024 n", len(c), 17, "6.3 item 1", tol=0)
    check("4a", "D-024 rise from fixing k", rise, .351, "6.3 item 1")
    check("4a", "D-024 ratio", rise / g17, .76, "6.3 item 1", tol=.0051)

    # panel b: fold-to-fold subset size, sorted by number of encoded features
    z = pd.read_csv(FK / "fixedk_sizes.csv")
    ids = dict(pd.read_csv(ROOT / "data_meta/dataset_table.csv")[["name", "openml_id"]].values)
    rec = []
    for _, r in z.iterrows():
        sz = {}
        for lab in ("cs_svf_global", "shap_topk"):
            fs = sorted((ROOT / "results_full" / str(ids[r.dataset]) / "subsets").glob(f"{lab}_r[0-9]_f[0-9].json"))
            assert len(fs) == 10, (r.dataset, lab, len(fs))
            sz[lab] = [len(json.loads(f.read_text())["union"]) for f in fs]
        assert (min(sz["shap_topk"]), max(sz["shap_topk"])) == (r.k_own_min, r.k_own_max), r.dataset
        rec.append(dict(ds=r.dataset, d=r.d, cmin=min(sz["cs_svf_global"]), cmax=max(sz["cs_svf_global"]),
                        smin=r.k_own_min, smax=r.k_own_max))
    k = pd.DataFrame(rec).sort_values("d", ascending=False).reset_index(drop=True)
    k.to_csv(ROOT / "figures" / "fig4b_k_ranges.csv", index=False)
    derm, ab = k[k.ds == "dermatology"].iloc[0], k[k.ds == "allbp"].iloc[0]
    for it, v, ref in (("dermatology min", derm.smin, 26), ("dermatology max", derm.smax, 98),
                       ("allbp min", ab.smin, 3), ("allbp max", ab.smax, 54)):
        check("4b", f"SHAP top-k own-size k, {it}", v, ref, "6.3 item 1", tol=0)
    for i, r in k.iterrows():
        for lo, hi, col, m, off in ((r.smin, r.smax, SHAP, "D", .19), (r.cmin, r.cmax, CS, "o", -.19)):
            b.plot([lo, hi], [i + off] * 2, color=col, lw=1.6, solid_capstyle="round", zorder=3)
            b.scatter([lo, hi], [i + off] * 2, s=9, color=col, marker=m, zorder=4, linewidth=0)
    b.set_yticks(range(len(k)))
    b.set_yticklabels(k.ds, fontsize=6.6)
    b.set_ylim(len(k) - .4, -.6)
    b.set_xscale("log")
    b.set_xlim(1.5, 2500)
    b.set_xticks([2, 10, 100, 1000])
    b.set_xticklabels(["2", "10", "100", "1,000"])
    b.set_xlabel("Selected features per fold, min to max (log)")
    b.grid(axis="x", color=GRID, lw=.6)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.legend(handles=[Line2D([], [], color=SHAP, marker="D", ms=3, lw=1.6, label="SHAP top-k, own size"),
                      Line2D([], [], color=CS, marker="o", ms=3, lw=1.6, label="CS-SVF")],
             loc="lower right", bbox_to_anchor=(1.02, 0))
    b.set_title("b  Subset size across folds", x=-.56)
    save(fig, "figure4_stability")


# ---------------------------------------------------------------- Figure 2: equivalence (6.1, Table 7; was Figure 3)
def fig2():
    b = pd.read_csv(A / "bayes_signed_rank.csv")
    b = b[b.role == "primary"]
    rows = [("shap_topk", "SHAP top-k,\nown size"), ("shap_topk@eq", "SHAP top-k,\nmatched size"), ("all", "All features")]
    cl = [("xgb", "XGBoost", CS, "o", -.2), ("rf", "Random forest", SHAP, "D", 0), ("lr", "Logistic regression", INK, "s", .2)]
    g = lambda m, vs, c: b[(b.metric == m) & (b.vs == vs) & (b.classifier == c)].P_rope.iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 1.95), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, (m, t) in zip(axs, (("macro_f1", "a  Macro-F1"), ("balanced_acc", "b  Balanced accuracy"))):
        ax.axvline(.95, color=MUTED, lw=.9, ls=(0, (4, 3)), zorder=1)
        for i, (vs, _) in enumerate(rows):
            ax.axhline(i, color=GRID, lw=.6, zorder=0)
            for c, name, col, mk, off in cl:
                v = g(m, vs, c)
                ax.scatter(v, i + off, s=24, color=col, marker=mk, edgecolor="white", linewidth=.4, zorder=3)
                if v < .95:
                    ax.annotate(dec(v), (v, i + off), xytext=(5, 0), textcoords="offset points",
                                va="center", fontsize=7, color=INK)
        ax.set_xlim(.87, 1.003)
        ax.set_xticks([.9, .95, 1])
        ax.set_xticklabels([".90", ".95", "1"])
        ax.set_xlabel("P(difference within ROPE ±.01)")
        ax.set_title(t)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axs[0].set_yticks(range(3))
    axs[0].set_yticklabels([r[1] for r in rows])
    axs[0].set_ylim(2.5, -.5)
    fig.legend(handles=[Line2D([], [], color=c[2], marker=c[3], ls="", ms=4.5, label=c[1]) for c in cl] +
               [Line2D([], [], color=MUTED, lw=.9, ls=(0, (4, 3)), label=".95 write-up convention")],
               loc="upper center", ncol=4, bbox_to_anchor=(.53, 1.1))
    for it, v, ref in (("all, xgb, F1", g("macro_f1", "all", "xgb"), .978), ("all, xgb, BA", g("balanced_acc", "all", "xgb"), .997),
                       ("all, rf, F1", g("macro_f1", "all", "rf"), .999), ("all, rf, BA", g("balanced_acc", "all", "rf"), .998),
                       ("all, lr, F1", g("macro_f1", "all", "lr"), .894), ("all, lr, BA", g("balanced_acc", "all", "lr"), .916)):
        check("2", f"P(ROPE) {it}", v, ref, "6.1 practical equivalence")
    check("2", "P(ROPE) own-size SHAP top-k, minimum", b[b.vs == "shap_topk"].P_rope.min(), .970, "6.1 (>= .970)")
    check("2", "P(ROPE) matched SHAP top-k, minimum", b[b.vs == "shap_topk@eq"].P_rope.min(), .994, "6.1 (>= .994)")
    save(fig, "figure2_equivalence")


# ---------------------------------------------------------------- Figure 3: size and losses (6.2; was Figure 4)
def fig3():
    t = pd.read_csv(ROOT / "data_meta/dataset_table.csv")
    pilot = set(t[t.openml_id.isin(PILOT_IDS)].name)
    r = pd.read_csv(A / "retained_fraction.csv")
    l = pd.read_csv(A / "loss_vs_all.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.75), gridspec_kw=dict(wspace=.3, width_ratios=[1, 1.1]))
    for _, x in r.iterrows():
        a.scatter(x.p, x.frac, s=24, marker="o", facecolor=CS if x.ds in pilot else "white", edgecolor=CS, linewidth=.9, zorder=3)
    lab = {"GCM": (-4, 7, "right"), "allbp": (6, -2, "left"), "micro-mass": (0, 7, "center"),
           "arrhythmia": (6, -3, "left"), "dna": (6, 2, "left")}
    for ds, (dx, dy, ha) in lab.items():
        x = r[r.ds == ds].iloc[0]
        a.annotate(ds, (x.p, x.frac), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, color=INK)
    a.set_xscale("log")
    a.set_xticks([10, 100, 1000, 10000])
    a.set_xticklabels(["10", "100", "1,000", "10,000"])
    a.set_xlim(3.5, 30000)
    a.set_ylim(-.04, 1.06)
    a.set_yticks([0, .25, .5, .75, 1])
    a.set_yticklabels(["0", ".25", ".50", ".75", "1"])
    a.set_xlabel("Encoded features, p (log)")
    a.set_ylabel("Median retained fraction")
    a.grid(color=GRID, lw=.6)
    a.set_title("a  Subset size")
    a.axvspan(300, 30000, color="#f1f0ec", zorder=0, lw=0)
    a.text(29000, 1.0, "wide datasets, p ≥ 300", fontsize=7, color=MUTED, ha="right", va="center")
    a.axhline(.63, color=MUTED, lw=.9, ls=(0, (4, 3)), zorder=1)
    a.text(29000, .645, "median .630", fontsize=7, color=MUTED, ha="right", va="bottom")

    # every point beyond -.02 or +.04 is labelled; (y offset, label dx, label dy, alignment)
    LABELS = {("xgb", "GCM"): (0, -5, 0, "right"), ("xgb", "allbp"): (-.16, -5, 0, "right"),
              ("xgb", "wine-quality-red"): (.2, -5, 0, "right"),
              ("rf", "GCM"): (0, 0, 8, "center"), ("rf", "allbp"): (0, 0, 8, "center"),
              ("lr", "GCM"): (0, 0, 8, "center"), ("lr", "allbp"): (0, 0, 8, "center"),
              ("lr", "anneal"): (-.2, -5, 0, "right"), ("lr", "wine-quality-red"): (.2, -5, 0, "right"),
              ("lr", "micro-mass"): (0, 0, 8, "center")}
    assert set(L_key for L_key in LABELS) >= {(c, d) for c in ("xgb", "rf", "lr") for d in l.ds if l[l.ds == d][c].iloc[0] < -.02 or l[l.ds == d][c].iloc[0] > .04}
    rng = np.random.default_rng(1)
    L = l.melt(id_vars="ds", var_name="c", value_name="v")
    names = {"xgb": "XGBoost", "rf": "Random forest", "lr": "Logistic regression"}
    b.axvspan(-.01, .01, color="#f1f0ec", zorder=0)
    b.axvline(0, color=MUTED, lw=.7, zorder=1)
    for i, c in enumerate(names):
        for _, x in L[L.c == c].iterrows():
            y = i + rng.uniform(-.17, .17)
            if (c, x.ds) in LABELS:
                y = i + LABELS[(c, x.ds)][0]
            b.scatter(x.v, y, s=20, marker="o", facecolor=CS if x.ds in pilot else "white", edgecolor=CS, linewidth=.8, zorder=3)
            if (c, x.ds) in LABELS:
                _, dx, dy, ha = LABELS[(c, x.ds)]
                b.annotate(x.ds, (x.v, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, ha=ha, va="center", color=INK)
    b.set_yticks(range(3))
    b.set_yticklabels(names.values())
    b.set_ylim(2.55, -.6)
    b.set_xlim(-.16, .08)
    b.set_xticks([-.15, -.1, -.05, 0, .05])
    b.set_xticklabels(["−.15", "−.10", "−.05", "0", "+.05"])
    b.set_xlabel("Macro-F1, CS-SVF minus all features")
    b.grid(axis="x", color=GRID, lw=.6)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_title("b  Difference from all features")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.5, mfc=CS, mec=CS, label="Pilot dataset (development)"),
                        Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=CS, label="Other dataset")],
               loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.05))
    wide = r[r.p >= 300]
    check("3a", "median retained fraction", r.frac.median(), .630, "6.2", tol=.0015)
    check("3a", "IQR low", r.frac.quantile(.25), .311, "6.2", tol=.0015)
    check("3a", "IQR high", r.frac.quantile(.75), .948, "6.2", tol=.0015)
    check("3a", "wide datasets", len(wide), 4, "6.2", tol=0)
    check("3a", "wide median", wide.frac.median(), .207, "6.2", tol=.0015)
    check("3a", "other 18 median", r[r.p < 300].frac.median(), .826, "6.2", tol=.0015)
    check("3a", "datasets keeping every feature", r.all_kept_median_fold.sum(), 4, "6.2", tol=0)
    for c, ref, gc, md in (("xgb", 3, .043, 0), ("rf", 1, .042, .001), ("lr", 4, .141, 0)):
        check("3b", f"{c} datasets losing more than .01", (l[c] < -.01).sum(), ref, "6.2", tol=0)
        check("3b", f"{c} GCM loss", -l[l.ds == "GCM"][c].iloc[0], gc, "6.2")
        check("3b", f"{c} median difference", l[c].median(), md, "6.2")
    check("3b", "lr datasets losing more than .05", (l.lr < -.05).sum(), 2, "6.2", tol=0)
    assert set(l[l.lr < -.05].ds) == {"GCM", "allbp"} and {"GCM", "allbp"} <= pilot
    save(fig, "figure3_size_and_losses")


# ---------------------------------------------------------------- Figure 5: contrast vs raw (6.4 A2)
def fig4():
    c = pd.read_csv(SYN / "ablation_main.csv")
    c = c[c.relevance == "signed"]
    r = pd.read_csv(SYN / "contrast_raw_main.csv")
    qs = [.01, .05, .20]
    ql = ["q = .01", "q = .05", "q = .20"]
    panels = [("global_equal", "min_class_own_recall", "a  Global subset:\nsmallest class's own block", "Recovery", (0, .8)),
              ("per_class_union", "min_class_own_recall", "b  Per-class union:\nsmallest class's own block", "Recovery", (0, .8)),
              ("global_equal", "n_noise_selected", "c  Global subset:\nnoise features selected", "Noise features", None)]
    ref = {("global_equal", .01): (.454, .233), ("global_equal", .05): (.505, .274), ("global_equal", .20): (.602, .378),
           ("per_class_union", .01): (.474, .338), ("per_class_union", .05): (.548, .389), ("per_class_union", .20): (.703, .486)}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=.34))
    for ax, (m, col, t, yl, lim) in zip(axs, panels):
        for i, q in enumerate(qs):
            ca = c[(c.method == m) & (c.q == q)]
            ra = r[(r.method == m) & (r.q == q)]
            assert len(ca) == 360 and len(ra) == 360
            vc, vr = ca[col].mean(), ra[col].mean()
            ax.plot([i - .13, i + .13], [vc, vr], color=MUTED, lw=.9, zorder=2)
            ax.scatter(i - .13, vc, s=30, color=CS, marker="o", zorder=3)
            ax.scatter(i + .13, vr, s=30, color=SHAP, marker="D", zorder=3)
            f = dec if col != "n_noise_selected" else (lambda v: f"{v:.2f}")
            ax.annotate(f(vc), (i - .13, vc), xytext=(-3, 5), textcoords="offset points", ha="right", fontsize=6.8, color=INK)
            ax.annotate(f(vr), (i + .13, vr), xytext=(3, -9), textcoords="offset points", ha="left", fontsize=6.8, color=INK)
            if col == "min_class_own_recall":
                check("5", f"{m} contrast, q {q}", vc, ref[(m, q)][0], "6.4 A2")
                check("5", f"{m} raw, q {q}", vr, ref[(m, q)][1], "6.4 A2")
            else:
                dn = vc - vr
                CHECKS.append(dict(figure="5", item=f"noise difference, q {q}", plotted=round(dn, 4), section6="1.0 to 1.9",
                                   section6_line="6.4 A2", ok=.95 <= dn <= 1.95))
        ax.set_xticks(range(3))
        ax.set_xticklabels(ql)
        ax.set_xlim(-.8, 2.7)
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=8)
        ax.grid(axis="y", color=GRID, lw=.6)
        ax.tick_params(axis="x", length=0)
        if lim:
            ax.set_ylim(*lim)
            ax.set_yticks([0, .2, .4, .6, .8])
            ax.set_yticklabels(["0", ".2", ".4", ".6", ".8"])
        else:
            ax.set_ylim(0, None)
    fig.legend(handles=[Line2D([], [], color=CS, marker="o", ls="", ms=5, label="Class contrast (CS-SVF)"),
                        Line2D([], [], color=SHAP, marker="D", ls="", ms=4.5, label="Raw per-class SHAP")],
               loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.12))
    save(fig, "figure5_contrast_vs_raw")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4):
        f()
    chk = pd.DataFrame(CHECKS)
    chk.to_csv(ROOT / "figures" / "number_check.csv", index=False)
    print(f"{int(chk.ok.sum())} of {len(chk)} plotted values match Section 6")
    print(chk[~chk.ok].to_string())
