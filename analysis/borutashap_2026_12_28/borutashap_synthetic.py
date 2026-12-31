"""Synthetic main design: BorutaShap against the stored CS-SVF, pooled-SHAP and baseline rows (Supplement Table S17h).
Usage (repo root, results archive unpacked): python analysis/borutashap_2026_12_28/borutashap_synthetic.py"""
import pandas as pd,numpy as np
from scipy.stats import wilcoxon
U=''
k=['delta','K','ir','n_noise','rep']
m=['min_class_own_recall','mean_own_recall','shared_recall','signal_recall','n_noise_selected','n_selected']
b=pd.read_csv(U+'results_borutashap_2026_12_28/synthetic/borutashap_main.csv')
c=pd.read_csv(U+'results/synthetic/d013_ablations_synthetic_cpu.csv')
print(c.groupby(['variant','method','q','design','sign_flip']).size().to_string()[:1500])
c=c[(c.variant=='default_cpu')&(c.method=='global')&(c.q==.05)&(c.design=='main')]
p=pd.read_csv(U+'results_review_2026_11_18/synthetic/pooled_shadow_main.csv');print(p.groupby(['method','q','design']).size())
bl=pd.read_csv(U+'results/synthetic/baselines_main.csv');print(bl.groupby(['selector','size_rule','design']).size())
print(len(b),b.status.value_counts().to_dict(),b.fallback.sum(),b.design.unique(),b.sign_flip.unique(),b.duplicated(k).sum(),len(c),c.duplicated(k).sum())
j=b.merge(c,on=k,suffixes=('_b','_c'));print('n',len(j),'seed eq',(j.seed_b==j.seed_c).all())
def cmp(j):
  for x in m:
    d=j[x+'_c']-j[x+'_b'];cd=d.groupby([j[q] for q in k[:4]]).mean()
    nz=cd[cd.abs()>1e-12]
    print(f"{x:22s} CS {j[x+'_c'].mean():.3f} B {j[x+'_b'].mean():.3f} diff {d.mean():+.3f} cells CS>B {(cd>1e-12).sum()} < {(cd<-1e-12).sum()} = {(cd.abs()<=1e-12).sum()} p {wilcoxon(nz).pvalue if len(nz) else 1:.2g}")
cmp(j)
for q in k[:4]:
  g=j.groupby(q)[[x+s for x in ['min_class_own_recall','signal_recall','n_noise_selected','n_selected'] for s in ('_c','_b')]].mean().round(3);print(g.to_string())
print(b.groupby(['delta','ir']).fallback.mean().unstack())
nf=j[~j.fallback];print('no fallback');cmp(nf)
for n,d in [('pooled',p[(p.q==.05)]),*[(s+'/'+r,g) for (s,r),g in bl.groupby(['selector','size_rule'])]]:
  d=d[d.design=='main']
  for me,g in (d.groupby('method') if 'method' in d else [('',d)]): print(n,me,len(g),g[m].mean().round(3).to_dict())
