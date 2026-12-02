"""Table rules for the manuscript number gate: every number in Tables 1, 2 and 5-11 (and the Supplement S5 exclusion table and Table S10) is traced cell by
cell to one row of a tracked output (the files build_tables.py read on Nov 5) or, for Table 1, to the
line of code that sets the default. Tables 3 and 4 hold citations and design facts; their numbers are
covered by claims.py (Table 4) or the citation exemption (Table 3)."""
import re
from types import SimpleNamespace

from resolve import agrees

F = "analysis_final_v2/"
REV = "analysis/review_2026_11_18/out/"   # review checks B1-B4 (E26, Nov 18-19)
CELLS6 = [("macro_f1", "xgb"), ("macro_f1", "rf"), ("macro_f1", "lr"),
          ("balanced_acc", "xgb"), ("balanced_acc", "rf"), ("balanced_acc", "lr")]
CL = {"XGBoost": "xgb", "Random forest": "rf", "Logistic regression": "lr"}
NAME = {'ANOVA F': 'anova', 'GBDT gain': 'gain', 'L1 logistic regression': 'l1_lr', 'Mutual information': 'mi',
        'mRMR': 'mrmr', 'Permutation importance': 'perm', 'ReliefF': 'relieff', 'Random subset': 'random',
        'Undersampled SHAP top-k': 'rus_shap_topk', 'SHAP top-k': 'shap_topk',
        'Per-class SHAP top-k, Mode U': 'perclass_shap_topk U', 'Per-class SHAP top-k, Mode E': 'perclass_shap_topk E',
        'Pineda-Bautista (MI), Mode U': 'pineda_mi U', 'Pineda-Bautista (MI), Mode E': 'pineda_mi E',
        'CS-SVF Mode U': 'cs_svf U', 'CS-SVF Mode E': 'cs_svf E', 'CS-SVF ranking, inner-CV size': 'cs_svf_rank',
        'All features': 'all', 'Boruta': 'boruta', 'RFECV (random forest)': 'rfecv', 'Powershap': 'powershap',
        'Shap-select (n = 13)': 'shap_select'}


def E(spec, cmp="eq", lit=None, **kw):
    return SimpleNamespace(spec=spec, cmp=cmp, lit=lit, scale=1.0, absval=False, tol=0.05, **kw)


def pcell(spec):
    """A p-value cell: '< .001' is an inequality, anything else a value."""
    return lambda raw_cell: [E(spec, "lt")] if "<" in raw_cell else [E(spec)]


CODE = "cssvf/selectors/cs_svf.py#"
TABLE1 = {  # row symbol -> expectations for the Default cell, in printed order
    "B": [E(CODE + r"n_resamples: int = (\d+)")],
    "α": [E(CODE + r"alpha: float = ([\d.]+)")],
    "q": [E(CODE + r"fdr_q: float = ([\d.]+)")],
    "n_s": [E(CODE + r"min_shadows: int = (\d+)"), E(CODE + r"max_shadows: int = (\d+)")],
    "N_E": [E(CODE + r"n_explain_per_class: int = (\d+)")],
    "—surrogate": [E(CODE + r"max_depth: int = (\d+)"), E(CODE + r"n_estimators: int = (\d+)"),
                   E(CODE + r"learning_rate: float = ([\d.]+)"), E(CODE + r"early_stopping_rounds: int = (\d+)"),
                   E(CODE + r"early_stopping_fraction: float = ([\d.]+)")]   # v13 prints 0.1 (v12 printed 10%, scale 100),
}


def rules(tab, label, ci, cell, header):
    """Expectations for one cell (ci = 0-based column index), or None when the cell holds no result."""
    if tab == "Table 1":
        if ci != 2:
            return None
        key = label if label != "—" else ("—surrogate" if "XGBoost" in cell else None)
        return [E("code:" + e.spec, **({"scale_": e.scale_} if hasattr(e, "scale_") else {})) for e in TABLE1.get(key, [])] if key else []
    if tab == "Table 2":
        ds = label.replace(" †", "").strip()
        f = f"csv:data_meta/dataset_table.csv?name={ds}#"
        col = {1: ["openml_id", "version"], 3: ["n"], 4: ["p_encoded"], 5: ["K"], 6: ["majority"], 7: ["minority"],
               8: ["imbalance_ratio"], 9: ["classes_dropped"]}.get(ci)
        return [E(f + c) for c in col] if col else None
    if tab == "S5 exclusions":       # Supplement S5 (v7): datasets without a complete Shap-select result
        f = f"csv:{F}shap_select_status.csv?name={label}#"
        col = {1: ["n"], 2: ["p_encoded"], 3: ["K"], 4: ["ok", "folds"]}.get(ci)
        return [E(f + c) for c in col] if col else None
    if tab == "Table 5":
        fam = {"Matched size": "matched size", "Own size without Shap-select": "own size without shap_select",
               "Own size": "own size"}[re.sub(r"\s*\(.*", "", label)]
        if ci == 0:
            return [E(f"csv:{F}friedman.csv?family={fam}&metric=macro_f1&classifier=xgb#methods"),
                    E(f"csv:{F}friedman.csv?family={fam}&metric=macro_f1&classifier=xgb#n")]
        m, c = CELLS6[ci - 1]
        f = f"csv:{F}friedman.csv?family={fam}&metric={m}&classifier={c}#"
        return [E(f + "chi2"), E(f + "p"), E(f + "primary_mean_rank"), E(f + "primary_rank_position")]
    if tab == "Table 6":
        fam = "matched size" if header == "(a)" else "own size"
        vs = NAME[label.replace("**", "")]
        if fam == "matched size":
            vs = vs.replace(" ", "@eq ") if " " in vs else vs + "@eq"
        if ci == 0:
            return [E(f"csv:{F}wilcoxon_holm_full_family.csv?family=own size&metric=macro_f1&classifier=xgb&vs=shap_select#n")] if "n = 13" in label else None
        m, c = CELLS6[ci - 1]
        if vs == "powershap":    # v9 (Nov 12): Powershap under shap 0.45.1 (E18); the swap changes only these Holm p-values
            return pcell(f"csv:analysis/audit/powershap_shap045_compare.csv?metric={m}&classifier={c}#p_holm_shap045")(cell)
        return pcell(f"csv:{F}wilcoxon_holm_full_family.csv?family={fam}&metric={m}&classifier={c}&vs={vs}#p_holm")(cell)
    if tab == "Table S10":       # Supplement S10 (v9): effect sizes, same layout as Table 6
        fam = "matched size" if header == "(a)" else "own size"
        vs = NAME[label.replace("**", "")]
        if fam == "matched size":
            vs = vs.replace(" ", "@eq ") if " " in vs else vs + "@eq"
        if ci == 0:
            return [E(f"csv:{F}effect_sizes.csv?family=own size&metric=macro_f1&classifier=xgb&vs=shap_select#n")] if "n = 13" in label else None
        m, c = CELLS6[ci - 1]
        f = f"csv:{F}effect_sizes.csv?family={fam}&metric={m}&classifier={c}&vs={vs}#"
        return [E(f + "hl"), E(f + "hl_lo"), E(f + "hl_hi"), E(f + "r_rb")]
    if tab == "Table 7":
        if ci < 2:
            return None
        vs = {"All features": "all", "SHAP top-k, own size": "shap_topk", "SHAP top-k, matched size": "shap_topk@eq",
              "Powershap": "powershap"}[label]
        return ("T7", vs)
    if tab == "Table 8":
        return ("T8", header)
    if tab == "Table 9":
        if ci == 0:
            return None
        if "k fixed" in label:
            sel = "shap_topk_fixk_own" if "own size" in label else "shap_topk_fixk_cs"
            f = "analysis/stability_fixedk/outputs/fixedk_stability_per_dataset.csv"
        else:
            sel = {"CS-SVF": "cs_svf_global", "SHAP top-k, own size": "shap_topk", "SHAP top-k, matched size": "shap_topk@eq",
                   "Powershap": "powershap", "Boruta": "boruta", "mRMR, matched size": "mrmr@eq",
                   "ANOVA, matched size": "anova@eq",
                   r"Shadow rule with sample-pooled mean \|SHAP\| (A9)": "pooled_shadow"}[label]
            # v13 (Nov 19): A9 row from review arm B4 (E26)
            f = REV + "b4_real_stability.csv" if sel == "pooled_shadow" else F + "stability_per_dataset.csv"
        key = "dataset" if "fixedk" in f else "ds"
        if ci == 1:   # Nogueira: median over the datasets on which it is defined
            return [E(f"median(csv:{f}?sel={sel}&nogueira>-9#nogueira)")]
        if ci == 2:   # Jaccard is defined on all 22 datasets, so its median is over all 22; the n column
            #           counts the datasets where Nogueira is defined
            return [E(f"median(csv:{f}?sel={sel}#jaccard)")]
        return [E(f"count(csv:{f}?sel={sel}&nogueira>-9#{key})")]
    if tab == "Table 10":
        if label.startswith("Reference: default"):     # v13 (Nov 19): reference rows from review check B3 (E26)
            row = {"Reference: default, CPU run (A3–A5, A9)": "default_cpu (all cells)",
                   "Reference: default, GPU run (A7)": "reference_gpu (all cells)",
                   "Reference: default, GPU run on A8's 115 cells": "reference_gpu on the A8 cells"}[label]
            f = f"csv:{REV}b3_table10_reference_rows.csv?row={row}#"
            col = {0: ["cells"], 1: ["cells"], 2: ["min_class_own_recall"], 3: ["signal_recall"], 4: ["n_noise_selected"],
                   5: ["n_selected"]}[ci]
            return [E(f + c) for c in col]
        if label.startswith("A9:"):                    # v13: A9, sample-pooled mean |SHAP| (review arm B4); Δ = A9 minus default
            f = f"csv:{REV}b4_synthetic.csv?q=0.05&arm=pooled_prior#"
            if ci == 0:
                return None
            if ci == 1:
                return [E(f + "cells")]
            base = {2: "min_class_own_recall", 3: "signal_recall", 4: "n_noise_selected", 5: "n_selected"}[ci]
            out = [E(f + base + "_pooled"), E(f + base + "_diff", scale_=-1)]
            if ci < 5:
                out.append(E(f + base + "_p_cells", "lt") if "< .001" in cell else E(f + base + "_p_cells"))
            return out
        v = {"A3: fixed 75th percentile cutoff": "A3_pct75", "A3: fixed 90th percentile cutoff": "A3_pct90",
             "A4: in-sample attributions": "A4_insample", "A5: no surrogate class weights": "A5_unbalanced",
             "A7: B = 5": "A7_B5", "A7: B = 20": "A7_B20", "A7: N_E = 200": "A7_NE200", "A7: N_E = 1,000": "A7_NE1000",
             "A7: α = .01": "A7_alpha01", "A7: α = .10": "A7_alpha10", "A8: random-forest surrogate (δ = .5)": "A8_rf"}[label]
        f = f"csv:{F}ablations_synthetic.csv?variant={v}#"
        if ci == 0:
            lab = {"A7_B5": [5], "A7_B20": [20], "A7_NE200": [200], "A7_NE1000": [1000], "A7_alpha01": [.01],
                   "A7_alpha10": [.10], "A8_rf": [.5]}.get(v, [])
            return [E(f + "variant", lit=x, src=f"variant id {v} in {F}ablations_synthetic.csv") for x in lab]
        if ci == 1:
            return [E(f + "cells")]
        if ci == 5:   # v13: subset-size Δ in parentheses, from review check B3
            return [E(f + "n_selected"), E(f"csv:{REV}b3_table10_reference_rows.csv?row={v}#n_selected_delta")]
        base = {2: "min_class_own_recall", 3: "signal_recall", 4: "n_noise_selected"}[ci]
        p = E(f + base + "_p", "lt") if "< .001" in cell else E(f + base + "_p")
        return [E(f + base), E(f + base + "_delta"), p]
    if tab == "Table 11":
        if ci == 0:
            return None
        me = {"CS-SVF": "cs_svf_global", "SHAP top-k (own size)": "shap_topk", "Boruta": "boruta", "mRMR": "mrmr",
              "Powershap": "powershap", "Shap-select": "shap_select"}[label]
        ds = header[ci]
        f = f"csv:analysis/retiming/retiming_summary.csv?dataset={ds}&method={me}#"
        return [E(f + c) for c in ("sel_median_s", "sel_min_s", "sel_max_s", "k_median")]
    return None


def check_tables(text, toks, R):
    out = []
    lines = text.split("\n")
    tab, sub, header = "", "", []
    for ln, line in enumerate(lines, 1):
        m = re.match(r"\*\*Table (\d+)", line)
        if m:
            tab, sub = f"Table {m.group(1)}", ""
            continue
        if line.startswith("**Table S10."):
            tab, sub = "Table S10", ""
            continue
        if line.startswith("**Datasets without a complete Shap-select result.**"):
            tab, sub = "S5 exclusions", ""
            continue
        if re.match(r"^\((a|b)\)", line):
            sub = line[:3]
            continue
        if line.startswith("#"):
            tab = ""
        if not tab or not line.startswith("|"):
            continue
        cells, pos = _cells(line)
        if set(line) <= set("|-: "):
            continue
        if cells[0] in ("Symbol", "Dataset", "Family", "Comparator", "Selector", "Ablation", "Method", "ID", "Group"):
            header = cells
            continue
        label = cells[0].replace("**", "").strip()
        for ci, (cell, (s0, s1)) in enumerate(zip(cells, pos)):
            ctoks = [t for t in toks if t[0] == ln and s0 <= t[3] and t[4] <= s1]
            if not ctoks:
                continue
            hdr = sub if tab in ("Table 6", "Table 8", "Table S10") else header
            try:
                exp = rules(tab, label, ci, cell, hdr)
            except KeyError as e:      # a row the table rules do not know: report, never crash the gate
                out.extend(dict(line=ln, start=t[3], status="UNTRACED", note=f"{tab}: no table rule for row {e}")
                           for t in ctoks)
                continue
            if exp is None:
                continue
            if isinstance(exp, tuple) and exp[0] == "T7":
                c = CL[cells[1]]
                m_ = "macro_f1" if ci == 2 else "balanced_acc"
                f = f"csv:{F}bayes_signed_rank.csv?role=primary&vs={exp[1]}&classifier={c}&metric={m_}#"
                exp = [E(f + "P_other_better"), E(f + "P_rope"), E(f + "P_cs_svf_better")]
            elif isinstance(exp, tuple) and exp[0] == "T8":
                if ci < 2:
                    continue
                vs = {"SHAP top-k, own size": "shap_topk", "SHAP top-k, matched size": "shap_topk@eq", "Powershap": "powershap",
                      "Strongest non-Shapley (L1 logistic regression)": "l1_lr", "Strongest non-Shapley (ANOVA)": "anova"}[label]
                c = CL[cells[1]]
                m_ = "macro_f1" if ci == 2 else "balanced_acc"
                if exp[1] == "(a)":
                    f = f"csv:{F}wins_ties_losses.csv?vs={vs}&classifier={c}&metric={m_}#"
                    exp = [E(f + "wins"), E(f + "ties"), E(f + "losses")]
                else:
                    exp = []
                    for part in cell.split(";"):
                        dsn = part.strip().rsplit(" ", 1)[0]
                        exp.append(E(f"csv:{F}section6_losses.csv?vs={vs}&classifier={c}&metric={m_}&dataset={dsn}#difference"))
            for i, t in enumerate(ctoks):
                key = dict(line=ln, start=t[3])
                if i >= len(exp):
                    out.append(dict(key, status="UNTRACED", note=f"{tab}: more numbers in cell than the rule expects"))
                    continue
                e = exp[i]
                e.scale = getattr(e, "scale_", 1.0)
                if e.lit is not None:
                    val, src, err = float(e.lit), e.src, None
                else:
                    val, src, err = R.get(e.spec)
                if err:
                    out.append(dict(key, status="NO_SOURCE", source=e.spec, expected=err, note=tab))
                    continue
                ok, expv = agrees(t[5], val, e)
                out.append(dict(key, status="TRACED" if ok else "MISMATCH", source=src, expected=expv, note=tab))
            if len(exp) > len(ctoks):
                out.append(dict(line=ln, start=-1, status="UNTRACED", note=f"{tab}: cell has fewer numbers than expected"))
    return out


def _cells(line):
    r"""Split a Markdown table row on unescaped pipes (v13: labels contain \|SHAP\|)."""
    bars = [m.start() for m in re.finditer(r"(?<!\\)\|", line)]
    cells, pos = [], []
    for a, b in zip(bars[:-1], bars[1:]):
        cells.append(line[a + 1:b].strip())
        pos.append((a + 1, b))
    return cells, pos
