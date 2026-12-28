from pathlib import Path
import sys, numpy as np, pandas as pd,sklearn,xgboost
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
sys.dont_write_bytecode=True
base=Path('__WORK__/onek/results/aucell_l2')
sys.path.insert(0,str(base))
import train_age_predictors_12composition_9state as train
import add_xgboost_age_predictor_12composition_9state as add
assert xgboost.__version__=='3.4.1' and sklearn.__version__=='1.8.0'
def save(x,n):x.to_csv(n+'.tsv',sep='\t',index=False)
d,F,_,_=train.load_data()
keep=[f for f in F if not f.startswith('state__CD8_TEM__')]
assert len(keep)==17 and len(d)==981
save(pd.DataFrame({'feature':F,'kept':[f in keep for f in F],'missing':d[F].isna().sum().values}),'features')
read=lambda f:pd.read_table(train.OUT/f)
pd.testing.assert_frame_equal(d[['donor_id','age','sex','pool']+F],read('model_input.tsv')[['donor_id','age','sex','pool']+F],check_dtype=False)
perf=[];o=[];tt=[]
for split in ['age_sex_stratified','pool_grouped']:
 ref=read('xgboost_oof_predictions.tsv').query('split_type==@split')
 pred,fold,summary,tune=train.evaluate(d,keep,{'XGBoost':add.specification()},split)
 tt.append(tune)
 w=ref.merge(pred.query('model=="XGBoost"'),on=['donor_id','age','fold','model','split_type'],suffixes=['21','17'],validate='1:1').merge(d[['donor_id','sex','pool']])
 assert len(w)==981
 for k in ['21','17']:
  y=w.age.to_numpy();p=w['predicted_age'+k].to_numpy()
  A=np.c_[np.ones(len(y)),y];coef=np.linalg.lstsq(A,p,rcond=None)[0];ia=p-A@coef
  l,h=np.quantile(ia,[.2,.8]);w['IAA'+k]=ia;w['group'+k]=np.select([ia<=l,ia>=h],['Low','High'],'Middle')
  perf.append(dict(split=split,features=k,n=len(y),r=np.corrcoef(y,p)[0,1],r2=r2_score(y,p),mae=abs(y-p).mean(),rmse=np.sqrt(np.mean((y-p)**2)),intercept=coef[0],slope=coef[1],low=l,high=h,IAA_rho_vs21=spearmanr(ia,w.IAA21)[0]))
 if split=='age_sex_stratified':
  assert np.isclose(perf[0]['low'],-5.680605438781072)
  save(w,'donors')
 print(pd.crosstab(w.group21,w.group17))
 o.append(w)
 save(pd.DataFrame(perf),'performance');save(pd.concat(tt),'inner_tuning');save(pd.concat(o),'oof')
print(pd.DataFrame(perf))
