from pathlib import Path
import pandas as pd,numpy as np, statsmodels.formula.api as smf
from scipy.stats import fisher_exact,chi2_contingency,norm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import Table2x2
from patsy import build_design_matrices
O=Path(__file__).resolve().parent; R=O.parents[2]
A=R
B=R/'revision_2026-12-04/02_analysis/allen_depthmatched_full'
def read(p):return pd.read_csv(p,sep='\t').set_index('donor_id',verify_integrity=True)
def save(d,n):
 d.to_csv(O/(n+'.tsv'),sep='\t',index=False)
 if len(d)<10:print(n,d.to_string(index=False))
f=read(A/'supplementary_data/S_ALLEN_VALIDATION/F_donor_features_burdens_predictions_CMV.tsv')
b=read(B/'allen_depthmatched_burdens.tsv')
p=read(B/'allen_depthmatched_predictions.tsv')
f=f[f.included_age_40_89.eq(True)].copy()
assert len(f)==len(p)==225 and set(f.index)==set(p.index)
d=p[['actual_age','Combined_predicted_age']].join(b).join(f[['cmv']]).rename(columns={'Combined_predicted_age':'pred','actual_age':'age'})
assert np.allclose(d.pred,f.loc[d.index,'depthmatched_Combined_predicted_age'])
assert (d.age==d.age_years).all() and d.age.between(40,89).all()
assert np.allclose(d.composition_burden,f.loc[d.index,'depthmatched_composition_burden'])
for k in ['pool','sex']:assert d[k].fillna('?').equals(f.loc[d.index,k].fillna('?'))
d['positive']=d.cmv.map({'Negative':0,'Positive':1})
assert d.positive.value_counts().to_dict()=={0:96,1:127}
cov='age + C(sex) + C(pool)'
cal=smf.ols('pred ~ age',d).fit()
d['IAA']=cal.resid
lo,hi=d.IAA.quantile([.2,.8])
d['group']=np.select([d.IAA<=lo,d.IAA>=hi],['Low','High'],default='Middle')
save(pd.DataFrame([dict(n=len(d),intercept=cal.params.Intercept,slope=cal.params.age,low=lo,high=hi)]),'IAA_rule')
for k in ['composition','state','global']:
 fit=smf.ols(k+'_burden ~ '+cov,d).fit()
 assert fit.nobs==224
 d[k+'_residual']=fit.resid
assert np.allclose(d.composition_residual.loc[d.cmv.notna()],f.loc[d.index[d.cmv.notna()],'depthmatched_composition_residual'],atol=1e-7)
u=d.composition_residual.ge(0);v=d.state_residual.ge(0)
d['quadrant']=np.select([u&v,u, v],['Both high','Composition high','State high'],default='Both low')
d.loc[d.state_residual.isna(),'quadrant']=None
z=d.dropna(subset=['positive','sex','pool','quadrant']).copy()
assert len(z)==223
def model(y,x,data):
 fit=smf.ols(y+' ~ '+x+' + '+cov,data).fit(cov_type='HC3')
 assert fit.model.rank==fit.model.exog.shape[1] and fit.nobs==len(data)
 ci=fit.conf_int().loc[x]
 return dict(outcome=y,n=len(data),beta=fit.params[x],low=ci.iloc[0],high=ci.iloc[1],p=fit.pvalues[x]),fit
results=[]
for y in ['pred','composition_burden','state_burden','global_burden']:
 row,fit=model(y,'positive',z)
 if y=='pred':
  means=[]
  for j in (0,1):
   X=build_design_matrices([fit.model.data.design_info],z.assign(positive=j))[0].mean(axis=0)
   avg=fit.t_test(X).summary_frame().iloc[0]
   means.append([j,avg.iloc[0],avg.iloc[-2],avg.iloc[-1]])
  save(pd.DataFrame(means,columns=['positive','mean','low','high']),'Fig6C_means')
 else:
  # Original Fig. 6D uses lmtest t tests and beta +/- 1.96 HC3 SE.
  from scipy.stats import t
  se=fit.bse['positive']
  row.update(p=2*t.sf(abs(row['beta']/se),fit.df_resid),low=row['beta']-1.96*se,high=row['beta']+1.96*se)
 results.append(row)
res=pd.DataFrame(results)
res.loc[1:,'BH']=multipletests(res.p.iloc[1:],method='fdr_bh')[1]
assert np.isclose(res.beta.iloc[1],.1456024344)
assert np.isclose(res.p.iloc[1],0.0139764651279236)
save(res,'Fig6CD_effects')
q=pd.crosstab(z.quadrant,z.cmv)
qp=chi2_contingency(q)[1]
save(q.reset_index(),'Fig6D_quadrants')
summ=[]
for g in ['Low','Middle','High']:
 t=z[z.group==g];n=len(t);pos=int(t.positive.sum())
 summ.append([g,(d.group==g).sum(),n,pos,n-pos,pos/n,*proportion_confint(pos,n,method='wilson')])
save(pd.DataFrame(summ,columns=['group','total','known','pos','neg','fraction','low','high']),'S5C_groups')
e=z[z.group!='Middle'].copy();e['high']=e.group.eq('High').astype(int)
tab=pd.crosstab(e.high,e.positive).loc[[1,0],[1,0]].to_numpy()
odds,pval=fisher_exact(tab,alternative='two-sided')
ci=Table2x2(tab).oddsratio_confint()
save(pd.DataFrame([dict(OR=odds,OR_low=ci[0],OR_high=ci[1],Fisher_P=pval,quadrant_chi2_P=qp)]),'tests')
# A singleton pool has unit leverage and undefined HC3. Fisher uses all 88.
multi=e[e.groupby('pool').pool.transform('size')>1].copy()
adj,fit=model('positive','high',multi)
assert fit.get_influence().hat_matrix_diag.max()<.99999
print('max leverage',fit.get_influence().hat_matrix_diag.max())
save(pd.DataFrame([adj]),'S5C_adjusted')
save(d.reset_index(),'analysis_donors')
