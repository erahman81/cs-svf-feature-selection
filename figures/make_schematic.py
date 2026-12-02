"""Figure 1, method schematic. Checked line by line against frozen Section 4 v0.5 (Nov 5, 2026). No data are read."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "out"
CS, SHAP, INK, MUTED = "#1f5fae", "#d9541e", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular"})
fig, ax = plt.subplots(figsize=(7.48, 3.75))
ax.set_xlim(0, 7.3); ax.set_ylim(.25, 4.05); ax.axis("off")


def box(x, y, w, h, text, fc="white", ec=MUTED, color=INK, weight="normal", ls="-", lw=.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.05", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=color, weight=weight, zorder=3, linespacing=1.25)


def arrow(p, q, ls="-", color=MUTED, style="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=.9, ls=ls, color=color, connectionstyle=style, zorder=1, shrinkA=0, shrinkB=0))


# resample frame
ax.add_patch(FancyBboxPatch((1.12, 1.62), 6.13, 2.38, boxstyle="round,pad=0,rounding_size=.07", fc="#f6f5f2", ec="none", zorder=0))
ax.text(1.22, 3.88, "Repeated in each of B = 10 resamples, with new shadows", fontsize=7.5, weight="bold", color=INK, va="center")

H = .52
box(0, 2.72, .95, .62, "Training fold D\n(p features,\nK classes)", weight="bold")
box(1.25, 2.77, 1.05, H, "Append shadow\nfeatures (permuted\ncopies)")
box(2.5, 2.77, .95, H, "Split into two\nstratified halves")
box(3.65, 3.1, 1.6, H, "Fit class-balanced\nsurrogate on half 1")
box(5.5, 3.1, 1.6, H, "Explain half 2\nwith TreeSHAP")
box(3.65, 2.44, 1.6, H, "Fit class-balanced\nsurrogate on half 2")
box(5.5, 2.44, 1.6, H, "Explain half 1\nwith TreeSHAP")
box(5.5, 1.75, 1.6, H, "Class contrast for\nevery class and feature")
box(3.65, 1.75, 1.6, H, "Class relevance R$_{j,k}$,\naveraged over halves")
box(2.5, 1.75, .95, H, "Equal-weight\nscore over\nclasses")
box(1.25, 1.75, 1.05, H, "Hit if above the\nr-th largest\nshadow score")
box(1.25, .7, 1.3, H, "Hit counts give\nbinomial tail scores")
box(2.75, .7, 1.3, H, "BH adjustment, keep\nadjusted scores ≤ q")
box(4.25, .7, .85, H, "Subset S", fc=CS, ec=CS, color="white", weight="bold")
box(5.4, .7, 1.7, H, "Per-class subsets S$_k$\n(interpretation only;\nthey do not affect S)", ls=(0, (3, 2)))
ax.text(1.25, .55, "A stopping rule at a user-set nominal level q", fontsize=6.6, color=MUTED, va="center")

arrow((.95, 3.03), (1.25, 3.03)); arrow((2.3, 3.03), (2.5, 3.03))
arrow((3.45, 3.13), (3.65, 3.36)); arrow((3.45, 2.93), (3.65, 2.7))
arrow((5.25, 3.36), (5.5, 3.36)); arrow((5.25, 2.7), (5.5, 2.7))
ax.plot([7.1, 7.2, 7.2], [3.36, 3.36, 2.01], color=MUTED, lw=.9, zorder=1)
ax.plot([7.1, 7.2], [2.7, 2.7], color=MUTED, lw=.9, zorder=1)
arrow((7.2, 2.01), (7.1, 2.01))
arrow((5.5, 2.01), (5.25, 2.01)); arrow((3.65, 2.01), (3.45, 2.01)); arrow((2.5, 2.01), (2.3, 2.01))
arrow((1.77, 1.75), (1.77, 1.22)); arrow((2.55, .96), (2.75, .96)); arrow((4.05, .96), (4.25, .96))
ax.plot([5.2, 5.2], [1.75, .96], color=MUTED, lw=.9, ls=(0, (3, 2)), zorder=1)
arrow((5.2, .96), (5.4, .96), ls=(0, (3, 2)))
fig.savefig(OUT / "figure1_method.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure1_method.png", dpi=300, bbox_inches="tight")
