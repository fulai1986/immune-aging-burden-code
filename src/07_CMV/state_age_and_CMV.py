from pathlib import Path
import pandas as pd,numpy as np,statsmodels.formula.api as sm
from statsmodels.stats.multitest import multipletests
s=Path('../../supplementary_data')
v=s/'S_ALLEN_VALIDATION'
d=Path('../../revision_2026-12-04/02_analysis/allen_depthmatched_full')
def source(root,prefix):return pd.read_table(next(root.glob(prefix+'*.tsv')))
def save(t,name):t.to_csv(name+'.tsv',sep='\t',index=False)
f=source(v,'F_').set_index('donor_id',verify_integrity=True)
f=f[f.age_years.between(40,89)].copy()
f['decade']=f.age_years/10
f['cmv_positive']=f.cmv.map({'Positive':1.,'Negative':0.})
def get(k):return source(d,'allen_depthmatched_'+k).set_index('donor_id',verify_integrity=True).loc[f.index]
z=get('21_onek');a=get('donor_raw_auc').where(get('donor_cell_counts')>=20)
assert len(f)==225 and z.shape==(225,21) and a.shape==(225,9)
assert a.isna().equals(z[a.columns].isna())
assert np.allclose(z.mean(axis=1),f.depthmatched_global_burden)
assert np.allclose(z[a.columns].mean(axis=1),f.depthmatched_state_burden)
assert np.allclose(z.iloc[:,:12],f[z.columns[:12]],equal_nan=True)
m=source(s/'S_ALLEN_CMV','B_')
m=m[m['class']=='composition'].copy().reset_index(drop=True)
r=source(v,'G_').set_index('feature')
t=source(v,'C_');t=t[t.feature_class=='State']
one=t[t.cohort=='OneK1K'].copy()
al=t[t.cohort=='Allen'].copy()
for i,row in al.iterrows():
 k=row.feature
 j=sm.ols('y ~ decade + C(sex) + C(pool)',f.assign(y=a[k]).dropna(subset=['y','pool','sex'])).fit(cov_type='HC3')
 assert j.nobs==row.n
 al.loc[i,['beta_per_10y','ci95_low','ci95_high','p_value']]=[j.params.decade,j.params.decade-1.96*j.bse.decade,j.params.decade+1.96*j.bse.decade,j.pvalues.decade]
 sub=f.assign(y=z[k]).dropna(subset=['y','pool','sex','cmv_positive'])
 j=sm.ols('y ~ decade + cmv_positive + C(sex) + C(pool)',sub).fit(cov_type='HC3')
 sign=r.loc[k,'age_direction']
 for term,fac in [('decade','Age'),('cmv_positive','CMV+')]:
  b=j.params[term];l,h=j.conf_int().loc[term];pos=int(sub.cmv_positive.sum())
  m.loc[len(m)]=[k,'state',fac,len(sub),pos,len(sub)-pos,sign,b,l,h,j.pvalues[term],'up' if sign*b>0 else 'down',0,False,b*sign,min(l*sign,h*sign),max(l*sign,h*sign)]
assert len(m)==42 and not m.duplicated(['feature','factor']).any()
for fac in ['Age','CMV+']:
 ix=m.factor==fac
 m.loc[ix,'fdr_bh_21']=multipletests(m.loc[ix,'p_value'],method='fdr_bh')[1]
m['fdr_significant']=m.fdr_bh_21<.05
save(m,'Fig6E_all21')
al.fdr=multipletests(al.p_value,method='fdr_bh')[1]
for t in [al,one]:t['same_direction']=t.feature.map((al.set_index('feature').beta_per_10y*one.set_index('feature').beta_per_10y)>0)
save(pd.concat([one,al]),'FigS7B')
