from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm, statsmodels.formula.api as smf
from scipy.stats import t
import statsmodels
base=Path('../../../supplementary_data')
d=pd.read_table(next(base.glob('S_ALLEN_VALIDATION/F*')))
a=pd.read_table(next(base.glob('S_ALLEN_CMV/A*')))
f=pd.read_table(next(base.glob('S_ALLEN_VALIDATION/G*'))).query('source=="composition"').feature.tolist()
d=d[d.included_age_40_89].copy()
assert len(d)==225 and d.donor_id.is_unique
d=d[d.cmv.isin(['Positive','Negative'])].copy()
d['positive']=(d.cmv=='Positive').astype(int)
assert (len(d),d.positive.sum())==(223,127)
assert not d[f+['age_years','sex','pool','depthmatched_state_burden','depthmatched_composition_burden']].isna().any().any()
d['composition_burden']=d.depthmatched_composition_burden
assert np.allclose(d.composition_burden,d[f].mean(axis=1))
print('statsmodels',statsmodels.__version__,d.pool.nunique(),d.n_state_features.value_counts())
comp='composition_burden';cd8=['CD8_T_per_PBMC','CD8_Naive_within_CD8_T']
spec={'composition':[comp],'CD8':cd8,'composition_CD8':[comp]+cd8,'joint_fractions':[x for x in f if x!='Monocytes_per_PBMC'],'age_spline':[comp]}
def fit(y,k,data):
 age='bs(age_years, df=4)' if k=='age_spline' else 'age_years'
 form=y+' ~ positive + '+age+' + C(sex) + C(pool) + '+' + '.join(spec[k])
 m=smf.ols(form,data).fit(cov_type='HC3')
 X=m.model.exog; h=m.get_influence().hat_matrix_diag
 assert m.nobs==len(data) and m.model.rank==X.shape[1] and max(h)<.999999
 v=sm.OLS(data.positive.to_numpy(),np.delete(X,m.model.exog_names.index('positive'),1)).fit()
 b=m.params.positive;se=m.bse.positive
 return dict(input=y,adjustment=k,n=len(data),n_pos=int(data.positive.sum()),b=b,se=se,lo=b-1.96*se,hi=b+1.96*se,p=2*t.sf(abs(b/se),m.df_resid),partial_R2=1-m.ssr/smf.ols(form.replace('positive + ',''),data).fit().ssr,vif_CMV=1/(1-v.rsquared),max_h=max(h),df=m.df_resid,formula=form)
out=[]
for y,ver in [('depthmatched_state_burden','depthmatched_single_seed')]:
 r=a[(a.input_version==ver)&(a.outcome=='state_burden')].iloc[0]
 out.append(dict(input=y,adjustment='published_base',n=len(d),n_pos=127,b=r.beta_positive_vs_negative,lo=r.ci_low,hi=r.ci_high,p=r.p_value,formula=r.formula))
 for k in spec:out.append(fit(y,k,d))
res=pd.DataFrame(out)
res.to_csv('allen_models.tsv',sep='\t',index=False)
print(res.iloc[:,:12].to_string(index=False))
pools=pd.DataFrame([dict(excluded_pool=x,**fit('depthmatched_state_burden','composition',d[d.pool!=x].copy())) for x in sorted(d.pool.unique())])
pools.to_csv('allen_pool.tsv',sep='\t',index=False)
print(pools.b.min(),pools.b.max())
