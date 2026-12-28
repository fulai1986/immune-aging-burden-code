from pathlib import Path
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parent;chunks=BASE/'full_l2_auc_chunks'
files=sorted(chunks.glob('chunk_*.tsv'))
if len(files)!=63:raise RuntimeError(f'Expected 63 chunks, found {len(files)}')
mod=[];don=[]
for f in files:
 x=pd.read_csv(f,sep='\t');x['square']=x.AUCell_raw**2
 mod.append(x.groupby('original_feature_id',as_index=False).agg(n=('AUCell_raw','size'),raw_sum=('AUCell_raw','sum'),raw_sumsq=('square','sum')))
 don.append(x.groupby(['donor_id','subtype','original_feature_id'],as_index=False).agg(n_cells=('AUCell_raw','size'),raw_sum=('AUCell_raw','sum')))
 if len(mod)%50==0:print('aggregate',len(mod),flush=True)
m=pd.concat(mod).groupby('original_feature_id',as_index=False)[['n','raw_sum','raw_sumsq']].sum()
m['cell_auc_mean']=m.raw_sum/m.n;m['cell_auc_sd']=np.sqrt((m.raw_sumsq-m.raw_sum**2/m.n)/(m.n-1));assert (m.cell_auc_sd>0).all()
m.to_csv(BASE/'full_l2_cell_normalization_moments.tsv',sep='\t',index=False)
d=pd.concat(don).groupby(['donor_id','subtype','original_feature_id'],as_index=False)[['n_cells','raw_sum']].sum()
g=pd.read_csv(BASE/'geneset_manifest.tsv',sep='\t')[['original_feature_id','lineage','direction','module_id']]
d=d.merge(m[['original_feature_id','cell_auc_mean','cell_auc_sd']],on='original_feature_id').merge(g,on='original_feature_id')
d['mean_AUCell_raw']=d.raw_sum/d.n_cells
d['mean_AUCell_z']=d.direction*(d.mean_AUCell_raw-d.cell_auc_mean)/d.cell_auc_sd
d['candidate_id']=d.subtype.str.replace(' ','_',regex=False)+'__'+d.module_id
counts=pd.read_csv(BASE.parents[1]/'oneK1K_19_subtypes_donor_counts.tsv',sep='\t')
counts['donor_id']=counts.donor_id.astype(str);d['donor_id']=d.donor_id.astype(str)
d=d.merge(counts[['donor_id','subtype','age','sex','pool','subtype_cells']],on=['donor_id','subtype'],how='left',validate='many_to_one')
assert (d.n_cells==d.subtype_cells).all()
d['primary_pass_min20']=d.n_cells>=20;d['sensitivity_pass_min10']=d.n_cells>=10;d['sensitivity_pass_min30']=d.n_cells>=30
out=d[['donor_id','age','sex','pool','lineage','subtype','candidate_id','original_feature_id','n_cells','mean_AUCell_raw','mean_AUCell_z','primary_pass_min20','sensitivity_pass_min10','sensitivity_pass_min30']]
out.to_csv(BASE/'donor_l2_auc_all.tsv',sep='\t',index=False)
out[out.primary_pass_min20].to_csv(BASE/'donor_l2_auc_primary_min20.tsv',sep='\t',index=False)
print('donor rows',len(out),'primary',out.primary_pass_min20.sum(),'features',out[out.primary_pass_min20].candidate_id.nunique(),flush=True)
