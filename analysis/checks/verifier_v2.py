import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
# repo root: first argument, or derived from this file's location (analysis/checks/)
R = str(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2])
for ds in [1466, 35, 40682, 40707, 2]:
    x=pd.read_csv(fr"{R}\results_full\{ds}\cs_svf_global__xgb.csv"); a=pd.read_csv(fr"{R}\results_full\{ds}\all__xgb.csv")
    print(ds, "global F1", round(x.macro_f1.mean(),4), "all F1", round(a.macro_f1.mean(),4), "union sets fold0-2", x.selected_union_json.head(3).tolist()[:3] if ds==1466 else "")
# exact Wilcoxon after dropping zeros (as in final_analysis.py) for lr relieff and rf boruta
cols=["dataset_id","selector","classifier","mode","macro_f1","status"]
d=pd.concat([pd.read_csv(f,usecols=cols) for f in glob.glob(R+r"\results_full\*\*.csv") if "raw" not in f])
d["lab"]=np.where(d["mode"]=="global",d.selector,d.selector+" "+d["mode"].astype(str))
g=d.groupby(["lab","dataset_id","classifier"]).macro_f1.mean()
for c,s in [("lr","relieff@eq"),("rf","boruta"),("xgb","mrmr@eq")]:
    x=(g.loc["cs_svf_global",:,c]-g.loc[s,:,c]).to_numpy(); nz=x[np.abs(x)>1e-12]
    print(c,s,"nz",len(nz),"exact",stats.wilcoxon(nz,method="exact").pvalue,"approx",stats.wilcoxon(nz,method="approx").pvalue,"approx w/zeros",stats.wilcoxon(x,method="approx").pvalue)
import scipy; print(scipy.__version__)
