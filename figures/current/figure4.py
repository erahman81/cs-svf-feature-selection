"""Figure 4: values as printed in Supplement Table S19a / analysis_final_v2/section6_values.csv (means over 360 cells)."""
from pathlib import Path
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
CS,SHAP,INK,MUTED,GRID="#1f5fae","#d9541e","#0b0b0b","#52514e","#e4e3df"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans"],"font.size":8,"axes.labelsize":8,"axes.titlesize":8.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7.5,"legend.frameon":False,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":MUTED,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":INK,"axes.titleweight":"bold","axes.titlelocation":"left","pdf.fonttype":42,"axes.axisbelow":True})
P=[("a  Global subset:\nsmallest class's own block",(.461,.505,.608),(.244,.283,.393),3,"Recovery"),
("b  Per-class union:\nsmallest class's own block",(.498,.581,.704),(.319,.378,.492),3,"Recovery"),
("c  Global subset:\nnoise features selected",(1.18,1.81,4.52),(.33,.78,2.93),2,"Noise features")]
f,ax=plt.subplots(1,3,figsize=(7.48,2.75),gridspec_kw=dict(wspace=.33))
for a,(t,c,r,n,yl) in zip(ax,P):
    top=.8 if n==3 else 5
    fm=(lambda v:f"{v:.3f}".lstrip("0")) if n==3 else (lambda v:f"{v:.2f}")
    for i,(u,v) in enumerate(zip(c,r)):
        a.plot([i-.12,i+.12],[u,v],color=MUTED,lw=.9,zorder=2)
        a.scatter([i-.12],[u],s=30,color=CS,zorder=3,lw=0);a.scatter([i+.12],[v],s=30,color=SHAP,marker="D",zorder=3,lw=0)
        a.annotate(fm(u),(i-.12,u),(-5,4),textcoords="offset points",ha="right",fontsize=7.5)
        a.annotate(fm(v),(i+.12,v),(6,-7),textcoords="offset points",ha="left",fontsize=7.5)
    a.set_xlim(-.85,2.75);a.set_ylim(0,top);a.set_xticks(range(3));a.set_xticklabels(["q = .01","q = .05","q = .20"]);a.tick_params(axis="x",length=0)
    if n==3: a.set_yticks([0,.2,.4,.6,.8]);a.set_yticklabels(["0",".2",".4",".6",".8"])
    a.grid(axis="y",color=GRID,lw=.6);a.set_ylabel(yl);a.set_title(t)
f.legend(handles=[Line2D([],[],color=CS,marker="o",ls="",ms=5.5,label="Class contrast (CS-SVF)"),Line2D([],[],color=SHAP,marker="D",ls="",ms=5,label="Raw per-class SHAP")],loc="upper center",ncol=2,bbox_to_anchor=(.5,1.13))
for e in("pdf","png"): f.savefig(Path(__file__).resolve().parent/("Figure_4."+e),bbox_inches="tight",dpi=130)
