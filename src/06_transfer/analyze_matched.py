"""Donor-level sensitivity from all matched Allen cells, frozen OneK1K transforms/models."""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, spearmanr

ROOT = Path('__WORK__/project')
BASE = ROOT / 'aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/02_allen_feature_construction'
MODEL = BASE.parent / '03_allen_xgboost_external_validation'
OUT = ROOT / 'aging/revision_2026-12-04/02_analysis/allen_depthmatched_full'
SCORES = OUT / 'scores'
definition = pd.read_csv(BASE / 'allen_state_9_locked_definition.tsv',sep='\t')
features = definition.candidate_id.tolist()
direction = dict(zip(features,definition.oneK1K_age_direction.map({'increase':1,'decrease':-1})))
donor_meta = pd.read_csv(BASE / 'allen_locked_12_9_21_burdens.tsv',sep='\t').set_index('donor_id')
baseline_z = pd.read_csv(BASE / 'allen_locked_21_oriented_z.tsv',sep='\t').set_index('donor_id')
cell_ref = pd.read_csv(BASE / 'onek_state_9_cell_reference_parameters.tsv',sep='\t').set_index('feature')
donor_ref = pd.read_csv(BASE / 'onek_locked_21_reference_parameters.tsv',sep='\t').set_index('feature')
assert len(donor_meta)==234 and len(features)==9 and list(baseline_z.columns[12:])==features

files = sorted(SCORES.glob('scores_*.tsv.gz'))
expected_blocks = list((OUT/'blocks').glob('block_*.mtx'))
assert len(files)==len(expected_blocks)>2800, (len(files),len(expected_blocks))
frames = [pd.read_csv(f,sep='\t') for f in files]
scores = pd.concat(frames,ignore_index=True)
del frames
assert len(scores)==2512933 and scores.row_index.is_unique
assert scores.donor_id.nunique()==234
assert (scores[features].notna().sum(axis=1)>=1).all()
assert (scores[features].notna().sum(axis=1)<=4).all()
raw_sum = scores.groupby('donor_id')[features].sum(min_count=1).reindex(donor_meta.index)
raw_n = scores.groupby('donor_id')[features].count().reindex(donor_meta.index).fillna(0).astype(int)
raw_auc = raw_sum / raw_n.replace(0,np.nan)
assert raw_n.gt(0).sum().min()>=233
baseline_raw = pd.read_csv(BASE/'allen_donor_state_9_raw_AUCell.tsv',sep='\t')
for row in baseline_raw.itertuples(index=False):
    assert int(raw_n.loc[row.donor_id,row.feature])==int(row.n_cells)
raw_auc.index.name='donor_id'
raw_auc.to_csv(OUT/'allen_depthmatched_donor_raw_auc.tsv',sep='\t',na_rep='NA')
raw_n.index.name='donor_id'
raw_n.to_csv(OUT/'allen_depthmatched_donor_cell_counts.tsv',sep='\t')

# Audit transfer algebra first, using the frozen original raw AUCell table.
old = baseline_raw.pivot(index='donor_id',columns='feature',values='raw_auc_mean').reindex(index=donor_meta.index,columns=features)
onek_raw=pd.read_csv(BASE/'onek_donor_state_9_raw_AUCell.tsv',sep='\t')
onek_raw=onek_raw.loc[onek_raw.n_cells>=20].groupby('feature').raw_auc_mean.mean()
shift=[]
for feature in features:
    paired=pd.DataFrame({'original':old[feature],'matched':raw_auc[feature]}).dropna()
    reference=float(cell_ref.loc[feature,'cell_mean_auc'])
    onek_donor_mean=float(onek_raw.loc[feature])
    shift.append({'feature':feature,'subtype':definition.set_index('candidate_id').loc[feature,'subtype'],
                  'n_paired_donors':len(paired),'onek_cell_reference_mean_auc':reference,
                  'onek_eligible_donor_mean_auc':onek_donor_mean,
                  'allen_original_mean_donor_auc':float(paired.original.mean()),
                  'allen_matched_mean_donor_auc':float(paired.matched.mean()),
                  'abs_gap_original_vs_onek_donor_mean':abs(float(paired.original.mean())-onek_donor_mean),
                  'abs_gap_matched_vs_onek_donor_mean':abs(float(paired.matched.mean())-onek_donor_mean),
                  'mean_paired_delta_matched_minus_original':float((paired.matched-paired.original).mean()),
                  'fraction_donors_closer_to_onek_cell_mean':float(((paired.matched-reference).abs() < (paired.original-reference).abs()).mean())})
pd.DataFrame(shift).to_csv(OUT/'module_donor_auc_shift.tsv',sep='\t',index=False)
def transfer(raw):
    cellz = raw.sub(cell_ref.loc[features,'cell_mean_auc']).div(cell_ref.loc[features,'cell_sd_auc'])
    oriented = cellz.mul(pd.Series(direction))
    return oriented.sub(donor_ref.loc[features,'oneK1K_donor_mean']).div(donor_ref.loc[features,'oneK1K_donor_sd'])
old_z = transfer(old)
assert np.nanmax(np.abs(old_z.to_numpy()-baseline_z[features].to_numpy()))<1e-10
matched_z = transfer(raw_auc)
matched_z = matched_z.where(raw_n>=20)
matched_z.index.name='donor_id'
matched_z.to_csv(OUT/'allen_depthmatched_state_9_onek_reference_z.tsv',sep='\t',na_rep='NA')
all_z = pd.concat([baseline_z.iloc[:,:12],matched_z],axis=1)
assert list(all_z.columns)==list(baseline_z.columns)
all_z.index.name='donor_id'
all_z.to_csv(OUT/'allen_depthmatched_21_onek_reference_z.tsv',sep='\t',na_rep='NA')
burden = donor_meta[['age_years','sex','pool']].copy()
for name, cols in [('composition',list(all_z.columns[:12])),('state',features),('global',list(all_z.columns))]:
    burden[name+'_burden']=all_z[cols].mean(axis=1,skipna=True)
    burden['n_'+name+'_features']=all_z[cols].notna().sum(axis=1)
assert np.allclose(burden.composition_burden,donor_meta.composition_burden)
burden.index.name='donor_id'
burden.to_csv(OUT/'allen_depthmatched_burdens.tsv',sep='\t',na_rep='NA')

age = burden.loc[burden.age_years.between(40,89) & burden.sex.isin(['Female','Male'])].copy()
assert len(age)==225
models=[]
for name in ['state_burden','global_burden']:
    d=age[['age_years','sex','pool',name]].dropna()
    X=pd.DataFrame({'age_decade':d.age_years/10,'male':d.sex.eq('Male').astype(float)},index=d.index)
    X=sm.add_constant(pd.concat([X,pd.get_dummies(d.pool,prefix='pool',drop_first=True,dtype=float)],axis=1))
    fit=sm.OLS(d[name],X).fit(cov_type='HC3')
    b,se=float(fit.params['age_decade']),float(fit.bse['age_decade'])
    rho,p=spearmanr(age.age_years,age[name],nan_policy='omit')
    models.append({'burden':name,'n_donors':len(d),'age_min':40,'age_max':89,
                   'covariates':'age_decade + sex + pool','se_type':'HC3',
                   'beta_per_10y':b,'ci95_low':b-norm.ppf(.975)*se,
                   'ci95_high':b+norm.ppf(.975)*se,'p_value':float(fit.pvalues['age_decade']),
                   'spearman_rho_unadjusted':float(rho),'spearman_p':float(p)})
pd.DataFrame(models).to_csv(OUT/'allen_depthmatched_burden_age_models.tsv',sep='\t',index=False)

# Cohort-wide module gene detection and number of detected genes below AUCell top rank.
qc_files=sorted((OUT/'blocks').glob('block_*_gene_qc.tsv.gz'))
assert len(qc_files)==len(files)
qc=pd.concat([pd.read_csv(f,sep='\t') for f in qc_files],ignore_index=True)
qc=qc.groupby(['subtype','gene_symbol'],as_index=False)[['n_cells','detected_before','detected_after']].sum()
qc['detection_fraction_before']=qc.detected_before/qc.n_cells
qc['detection_fraction_after']=qc.detected_after/qc.n_cells
qc.to_csv(OUT/'module_gene_detection.tsv',sep='\t',index=False)
meta_files=sorted((OUT/'blocks').glob('block_[0-9][0-9][0-9][0-9].tsv.gz'))
assert len(meta_files)==len(files)
metas=pd.concat([pd.read_csv(f,sep='\t') for f in meta_files],ignore_index=True)
assert len(metas)==len(scores)
rank_qc=metas.groupby('subtype').agg(n_cells=('row_index','size'),
    median_umi_before=('common_umi_before','median'),median_umi_after=('common_umi_after','median'),
    median_detected_before=('n_genes_detected_before','median'),
    median_detected_after=('n_genes_detected_after','median'),
    n_below_rank_before=('n_genes_detected_before',lambda x:int((x<881).sum())),
    n_below_rank_after=('n_genes_detected_after',lambda x:int((x<881).sum()))).reset_index()
rank_qc.to_csv(OUT/'detected_gene_rank_qc.tsv',sep='\t',index=False)
print('n scores',len(scores),'n donors',len(burden))
print('n features',burden.n_state_features.value_counts().to_dict())
print(pd.DataFrame(models).to_string(index=False))
