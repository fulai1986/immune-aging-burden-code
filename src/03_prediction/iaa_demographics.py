from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
FIG=OUT.parents[1]/'03_figures/iaa_high_low_demographics';FIG.mkdir(parents=True,exist_ok=True)
BASE=Path('__WORK__/onek/results/aucell_l2/age_prediction_12composition_9state')
a=BASE/'xgboost_acceleration/donor_xgboost_immune_age_acceleration.tsv';b=BASE/'model_input.tsv'
d=pd.read_csv(a,sep='\t');meta=pd.read_csv(b,sep='\t',usecols=['donor_id','age','sex','pool'])
assert d.donor_id.is_unique and meta.donor_id.is_unique
d=d.merge(meta,on='donor_id',validate='one_to_one',suffixes=('','_metadata'));assert len(d)==981 and (d.age==d.age_metadata).all()
d=d[d.acceleration_group.isin(['High 20%','Low 20%'])].copy();assert len(d)==394
assert d[['age','sex']].notna().all().all() and set(d.sex)=={'female','male'}
d['group']=d.acceleration_group.map({'High 20%':'High IAA','Low 20%':'Low IAA'})
d[['donor_id','group','age','sex','pool','immune_age_acceleration']].to_csv(OUT/'donor_demographics.tsv',sep='\t',index=False)
order=['High IAA','Low IAA'];arr=[d.loc[d.group==g,'age'].to_numpy() for g in order]
ct=pd.crosstab(d.group,d.sex).reindex(index=order,columns=['female','male']);assert (ct.sum(axis=1)==197).all()
fisher=stats.fisher_exact(ct.to_numpy(),alternative='two-sided');mw=stats.mannwhitneyu(*arr,alternative='two-sided',method='asymptotic');ks=stats.ks_2samp(*arr,alternative='two-sided',method='exact')
rows=[]
for g,v in zip(order,arr):
 rows.append(dict(group=g,n=len(v),age_mean=np.mean(v),age_sd=np.std(v,ddof=1),age_median=np.median(v),age_q1=np.quantile(v,.25),age_q3=np.quantile(v,.75),age_min=min(v),age_max=max(v),female_n=int(ct.loc[g,'female']),male_n=int(ct.loc[g,'male']),female_pct=100*ct.loc[g,'female']/len(v),age_missing_n=0,sex_missing_n=0))
s=pd.DataFrame(rows);s.to_csv(OUT/'group_summary.tsv',sep='\t',index=False)
t=pd.DataFrame([dict(comparison='Age',test='Two-sided Mann–Whitney U (asymptotic, tie corrected)',statistic=mw.statistic,p_value=mw.pvalue,role='Primary',effect_name='Rank-biserial correlation (High minus Low)',effect=2*mw.statistic/(197**2)-1),dict(comparison='Sex',test='Two-sided Fisher exact',statistic=fisher.statistic,p_value=fisher.pvalue,role='Primary',effect_name='Female odds ratio (High vs Low)',effect=fisher.statistic),dict(comparison='Age distribution',test='Two-sided Kolmogorov–Smirnov (continuous-null exact)',statistic=ks.statistic,p_value=ks.pvalue,role='Secondary; ages have ties',effect_name='Maximum ECDF difference',effect=ks.statistic)])
primary=t.loc[:1,'p_value'].to_numpy();ix=np.argsort(primary);q=np.empty(2);q[ix]=np.minimum.accumulate((primary[ix]*2/np.arange(1,3))[::-1])[::-1];t['bh_fdr_primary_two']=np.nan;t.loc[:1,'bh_fdr_primary_two']=np.minimum(q,1);t.to_csv(OUT/'demographic_tests.tsv',sep='\t',index=False)
