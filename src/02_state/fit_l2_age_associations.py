from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from scipy.stats import spearmanr
P=Path(__file__).resolve().parent
x=pd.read_csv(P/'donor_l2_auc_primary_min20.tsv',sep='\t');c=pd.read_csv(P/'candidate_pairs.tsv',sep='\t')
rows=[]
for r in c.itertuples():
 z=x[x.candidate_id==r.candidate_id].copy();row=dict(candidate_id=r.candidate_id,lineage=r.lineage,subtype=r.subtype,module_id=r.module_id,n_donors=len(z),count_eligible=bool(r.cell_count_eligible))
 if len(z)<50:row['status']='insufficient_donors';rows.append(row);continue
 if z.mean_AUCell_z.std()==0:row['status']='zero_variance';rows.append(row);continue
 rho,p=spearmanr(z.age,z.mean_AUCell_z);row.update(spearman_rho=rho,spearman_p=p)
 z['age10']=z.age/10;z['log10_l2_cells']=np.log10(z.n_cells)
 Z=pd.get_dummies(z[['age10','sex','pool','log10_l2_cells']],columns=['sex','pool'],drop_first=True,dtype=float)
 Z=sm.add_constant(Z)
 if np.linalg.matrix_rank(Z.to_numpy())<Z.shape[1]:row['status']='rank_deficient';rows.append(row);continue
 fit=sm.OLS(z.mean_AUCell_z,Z).fit(cov_type='HC3');ci=fit.conf_int().loc['age10']
 row.update(status='tested',age_beta_per_decade=fit.params['age10'],age_se=fit.bse['age10'],age_ci_low=ci.iloc[0],age_ci_high=ci.iloc[1],age_p=fit.pvalues['age10'],model_rank=fit.df_model+1)
 rows.append(row)
y=pd.DataFrame(rows)
for pc,fc in [('spearman_p','spearman_fdr'),('age_p','age_fdr')]:
 mask=y.status.eq('tested')&y[pc].notna();y.loc[mask,fc]=multipletests(y.loc[mask,pc],method='fdr_bh')[1]
y['passes_positive_fdr']=y.status.eq('tested')&(y.age_beta_per_decade>0)&(y.age_fdr<.05)
y.to_csv(P/'l2_age_associations.tsv',sep='\t',index=False)
print(y.status.value_counts().to_dict(),int(y.passes_positive_fdr.sum()))
