"""Frozen XGBoost predictions using the original training runtime (XGBoost 3.4.1)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT=Path('__WORK__/project')
BASE=ROOT/'aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/02_allen_feature_construction'
MODEL=BASE.parent/'03_allen_xgboost_external_validation'
OUT=ROOT/'aging/revision_2026-12-04/02_analysis/allen_depthmatched_full'
z=pd.read_csv(OUT/'allen_depthmatched_21_onek_reference_z.tsv',sep='\t').set_index('donor_id')
baseline=pd.read_csv(BASE/'allen_locked_21_oriented_z.tsv',sep='\t').set_index('donor_id')
meta=pd.read_csv(BASE/'allen_locked_12_9_21_burdens.tsv',sep='\t').set_index('donor_id')
ids=meta.index[meta.age_years.between(40,89)]
assert len(ids)==225
expected=pd.read_csv(MODEL/'allen_predictions.tsv',sep='\t').set_index('donor_id')
predout=pd.DataFrame({'actual_age':meta.loc[ids,'age_years']},index=ids)
def metrics(y,p):
    return {'n':len(y),'pearson_r':float(pearsonr(y,p).statistic),
            'spearman_rho':float(spearmanr(y,p).statistic),'r2':float(r2_score(y,p)),
            'mae':float(mean_absolute_error(y,p)),
            'rmse':float(np.sqrt(mean_squared_error(y,p))),'bias':float(np.mean(p-y))}
rows=[]
for label,stem in [('State','state'),('Combined','combined')]:
    median=pd.read_csv(MODEL/f'imputation_{stem}.tsv',sep='\t').set_index('feature')
    cols=median.index.tolist()
    assert cols==list(z.columns[12:] if stem=='state' else z.columns)
    model=XGBRegressor()
    model.load_model(str(MODEL/f'xgboost_{stem}_age_matched.json'))
    old=model.predict(baseline.loc[ids,cols].fillna(median.onek_training_median).to_numpy(dtype=float))
    delta=float(np.max(np.abs(old-expected.loc[ids,label+'_predicted_age'].to_numpy())))
    assert delta<1e-5, (label,delta)
    new=model.predict(z.loc[ids,cols].fillna(median.onek_training_median).to_numpy(dtype=float))
    predout[label+'_predicted_age']=new
    rows.append({'model':label,'dataset':'Allen full-donor depth-matched sensitivity',
                 'baseline_reproduction_max_abs_delta_years':delta,
                 **metrics(predout.actual_age.to_numpy(),new)})
predout.index.name='donor_id'
predout.to_csv(OUT/'allen_depthmatched_predictions.tsv',sep='\t')
pd.DataFrame(rows).to_csv(OUT/'allen_depthmatched_prediction_metrics.tsv',sep='\t',index=False)
print(pd.DataFrame(rows).to_string(index=False))
