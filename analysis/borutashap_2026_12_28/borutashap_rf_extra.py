"""Paired summaries for the random-forest arm (Supplement Table S17g) on the datasets it finished.
Usage (repo root): python analysis/borutashap_2026_12_28/borutashap_rf_extra.py analysis/borutashap_2026_12_28/out"""
import pandas as pd,numpy as np,sys
from scipy.stats import wilcoxon
O=sys.argv[1]
r=pd.read_csv(O+'/borutashap_rf_stability_per_dataset.csv').set_index('ds');m=pd.read_csv(O+'/borutashap_stability_per_dataset.csv').set_index('ds')
ar=pd.read_csv(O+'/borutashap_rf_accuracy_per_dataset.csv');am=pd.read_csv(O+'/borutashap_accuracy_per_dataset.csv')
t=pd.read_csv('analysis_final_v2/stability_per_dataset.csv');print(sorted(t.sel.unique()))
def pr(d,n):
  d=d.dropna();z=d[d.abs()>1e-12];print(n,'n',len(d),'med',round(d.median(),4),'+',(d>1e-12).sum(),'-',(d<-1e-12).sum(),'p',wilcoxon(z).pvalue)
j=r.join(m[['nog_borutashap','jac_borutashap','k_borutashap']])
for x in('nog','jac'):
  pr(j[f'{x}_cs_svf_global']-j[f'{x}_borutashap_rf'],x+' CS-RF');pr((j[f'{x}_cs_svf_global']-j[f'{x}_borutashap_rf']).drop('GCM'),x+' CS-RF noGCM')
  pr(j[f'{x}_cs_svf_global']-j[f'{x}_borutashap'],x+' CS-main same17');pr(j[f'{x}_borutashap_rf']-j[f'{x}_borutashap'],x+' RF-main')
  for s in [s for s in t.sel.unique() if 'shap_topk' in s]:
    q=t[t.sel==s].set_index('ds')[{'nog':'nogueira','jac':'jaccard'}[x]];pr(j[f'{x}_borutashap_rf']-q.reindex(j.index),x+' RF-'+s)
for s in('cs_svf_global','borutashap_rf','borutashap'): print(s,'retained med',(j['k_'+s]/j.p).median())
a=ar.merge(am[['id','classifier','macro_f1_borutashap','balanced_acc_borutashap']],on=['id','classifier'])
for me in('macro_f1','balanced_acc'):
  for c in('xgb','rf','lr'):
    q=a[a.classifier==c].set_index('ds');pr(q[f'{me}_cs_svf_global']-q[f'{me}_borutashap_rf'],f'{me} {c} CS-RF');pr(q[f'{me}_borutashap_rf']-q[f'{me}_borutashap'],f'{me} {c} RF-main')
f=lambda v:'—' if pd.isna(v) else ('%+.3f'%v if 0 else '%.3f'%v).replace('0.','.',1)
p=ar.assign(d=ar.macro_f1_cs_svf_global-ar.macro_f1_borutashap_rf).pivot(index='ds',columns='classifier',values='d')
g=lambda v:'.000' if abs(v)<.0005 else ('%+.3f'%v).replace('0.','.',1).replace('-','−')
out=['| Dataset | Nogueira CS | Nogueira RF | Jaccard CS | Jaccard RF | k CS | k RF | XGB | RF | LR |','|'+'---|'*10]
for d in sorted(m.index,key=str.lower):
  if d in r.index:
    w=r.loc[d];out.append('| '+' | '.join([d,f(w.nog_cs_svf_global),f(w.nog_borutashap_rf),f(w.jac_cs_svf_global),f(w.jac_borutashap_rf),'%g'%w.k_cs_svf_global,'%g'%w.k_borutashap_rf]+[g(p.loc[d,c]) for c in('xgb','rf','lr')])+' |')
  else: out.append(f'| {d} | '+' | '.join(['did not finish']+['']*8)+' |')
open(O+'/borutashap_rf_table.md','w').write('\n'.join(out));print('\n'.join(out))
