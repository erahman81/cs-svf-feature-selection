"""Figures 2, 3 and S1 of the current manuscript, drawn by the functions of figures/make_figures.py.

Figure 2 adds two rows to panel (a) (same stopping rule with pooled mean |SHAP|; BorutaShap), so the fig1() source is
adapted below instead of being copied. The smallest and largest CS-SVF fold sizes in panel (b) are read from the
per-fold CSVs. Needs results_full/ from the results archive beside run.py.
Usage (repo root):  python figures/current/make_figures_current.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "figures/make_figures.py").read_text(encoding="utf-8")
exec(src[:src.index("# ------")].replace("Path(__file__).resolve().parents[1]", "Path(__file__).resolve().parents[2]")
     .replace('"Arial", "Helvetica"', '"Arial", "Liberation Sans"'))
OUT = ROOT / "figures" / "current"
body=src[src.index('def fig1():'):src.index('# ---------------------------------------------------------------- Figure 2: equi')]
p9 = pd.read_csv(ROOT / "analysis/review_2026_11_18/out/b4_real_stability.csv")
p9 = p9[(p9.sel == "pooled_shadow") & p9.nogueira.notna()][["ds", "sel", "nogueira"]]
bs = pd.read_csv(ROOT / "analysis/borutashap_2026_12_28/out/borutashap_stability_per_dataset.csv")
extra = pd.concat([p9, pd.DataFrame(dict(ds=bs.ds, sel="borutashap", nogueira=bs.nog_borutashap))])


def rep(a,b):
    global body
    assert body.count(a)==1,a;body=body.replace(a,b)
rep('d = pd.concat([s, fx], ignore_index=True)','d = pd.concat([s, fx, extra], ignore_index=True)')
rep('''            ("shap_topk", "SHAP top-k, own size", SHAP''','''            ("pooled_shadow", "Same stopping rule,\\npooled mean |SHAP|", CS, "o", .779, 19),
            ("shap_topk", "SHAP top-k, own size", SHAP''')
rep('"s", .794, 21)','"s", .772, 21)')
rep('''            ("mrmr@eq"''','''            ("borutashap", "BorutaShap", OTHER, "s", .712, 21),
            ("mrmr@eq"''')
rep('ypos = [0, 1.45, 2.45, 3.45, 4.45, 5.9, 6.9, 7.9, 8.9]','ypos = [0, 1, 2.45, 3.45, 4.45, 5.45, 6.9, 7.9, 8.9, 9.9, 10.9]')
rep('a.axhspan(.85, 5.05','a.axhspan(1.85, 6.05');rep('a.set_ylim(9.4, -1.2)','a.set_ylim(11.4, -1.2)');rep('figsize=(W2, 4.1)','figsize=(W2, 4.6)')
rep('a.set_title("a  Per-dataset stability", x=-.66)','a.set_title("a  Per-dataset stability", x=-.66)')
i=body.index('    rec = []');j=body.index('    k = pd.DataFrame(rec)')
body=body[:i]+'''    rec = []
    for _, r in z.iterrows():
        n = pd.read_csv(ROOT / "results_full" / str(ids[r.dataset]) / "cs_svf_global__xgb.csv").query("mode == 'global'").n_selected_union
        assert len(n) == 10
        rec.append(dict(ds=r.dataset, d=r.d, cmin=n.min(), cmax=n.max(), smin=r.k_own_min, smax=r.k_own_max))
'''+body[j:]
rep('save(fig, "figure4_stability")','save(fig, "Figure_2")')
exec(body);fig1()
b2=src[src.index('def fig2():'):src.index('# ---------------------------------------------------------------- Figure 3: size')].replace('"figure2_equivalence"','"Figure_3"')
exec(b2);fig2()
b3 = src[src.index("def fig3():"):src.index("# ---------------------------------------------------------------- Figure 5")]
exec(b3.replace('"figure3_size_and_losses"', '"Figure_S1"'))
fig3()
c = pd.DataFrame(CHECKS)
print(f"{int(c.ok.sum())} of {len(c)} plotted values match the printed ones")
if not c.ok.all():
    print(c[~c.ok].to_string())
