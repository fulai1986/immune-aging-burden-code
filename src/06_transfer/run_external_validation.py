"""Age-matched OneK1K-to-Allen external validation for locked 12/9/21 features."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

BASE = Path(__file__).resolve().parent.parent / '02_allen_feature_construction'
OUT = Path(__file__).resolve().parent
SEED = 20261104

def load(prefix):
    x = pd.read_csv(BASE / f'{prefix}_locked_21_oriented_z.tsv', sep='\t')
    meta = pd.read_csv(BASE / f'{prefix}_locked_12_9_21_burdens.tsv', sep='\t', usecols=['donor_id','age_years'])
    out = meta.merge(x, on='donor_id', validate='one_to_one')
    return out.loc[out.age_years.between(40,89)].reset_index(drop=True), list(x.columns[1:])

def model():
    return XGBRegressor(n_estimators=500, max_depth=3, learning_rate=0.03,
                        min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                        reg_lambda=10, objective='reg:squarederror', tree_method='hist',
                        n_jobs=4, random_state=SEED, verbosity=0)

def metrics(y,p):
    return dict(n=len(y), pearson_r=pearsonr(y,p).statistic, spearman_rho=spearmanr(y,p).statistic,
                r2=r2_score(y,p), mae=mean_absolute_error(y,p),
                rmse=np.sqrt(mean_squared_error(y,p)), bias=np.mean(p-y))

def fit_predict(train,test,cols):
    x=train[cols].to_numpy(dtype=float); y=train.age_years.to_numpy(dtype=float)
    xt=test[cols].to_numpy(dtype=float); yt=test.age_years.to_numpy(dtype=float)
    cv=KFold(n_splits=5,shuffle=True,random_state=42)
    oof=np.full(len(y),np.nan); folds=np.full(len(y),-1)
    for k,(i,j) in enumerate(cv.split(x),1):
        im=SimpleImputer(strategy='median').fit(x[i]); reg=model()
        reg.fit(im.transform(x[i]),y[i]);oof[j]=reg.predict(im.transform(x[j]));folds[j]=k
    im=SimpleImputer(strategy='median').fit(x);reg=model();reg.fit(im.transform(x),y)
    pred=reg.predict(im.transform(xt))
    return oof,pred,folds,im,reg

def plot(train,test,preds,metric_frame):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'font.weight':'bold',
                         'axes.labelweight':'bold','axes.titlesize':19,'axes.titleweight':'bold',
                         'xtick.labelsize':13,'ytick.labelsize':13,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(17.2,5.6),sharex=True,sharey=True)
    colors=['#477BA9','#C86B64','#388C83']
    titles=['Composition (12)','State (9)','Combined (21)']
    for ax,(name,title,c) in zip(axs,zip(['Composition','State','Combined'],titles,colors)):
        y=test.age_years.to_numpy(); p=preds[name]
        ax.scatter(y,p,s=37,alpha=.55,c=c,edgecolors='none',rasterized=True)
        ax.plot([38,91],[38,91],ls='--',lw=1.7,c='#525D66')
        ax.set(xlim=(38,91),ylim=(25,98),xlabel='Chronological age (years)',title=title)
        row=metric_frame[(metric_frame.model==name)&(metric_frame.dataset=='Allen external')].iloc[0]
        ax.text(.045,.965,f"Pearson r = {row.pearson_r:.3f}\nMAE = {row.mae:.1f} years\nR² = {row.r2:.3f}",
                ha='left',va='top',transform=ax.transAxes,fontsize=13,fontweight='bold',
                bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=4))
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.15);ax.set_axisbelow(True)
    axs[0].set_ylabel('XGBoost-predicted age (years)')
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT/'allen_external_validation_12_9_21.png',dpi=300,bbox_inches='tight')
    fig.savefig(OUT/'allen_external_validation_12_9_21.pdf',bbox_inches='tight')
    plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train,features=load('onek');test,features2=load('allen')
    assert features==features2 and len(features)==21
    assert len(train)==859 and len(test)==225
    groups={'Composition':features[:12],'State':features[12:],'Combined':features}
    metric_rows=[];predout=test[['donor_id','age_years']].rename(columns={'age_years':'actual_age'}).copy()
    oofout=train[['donor_id','age_years']].rename(columns={'age_years':'actual_age'}).copy()
    preds={}
    for name,cols in groups.items():
        oof,pred,folds,im,reg=fit_predict(train,test,cols)
        preds[name]=pred
        predout[name+'_predicted_age']=pred
        oofout[name+'_oof_predicted_age']=oof
        oofout['cv_fold']=folds
        for dataset,y,p in [('OneK1K 5-fold OOF',train.age_years.to_numpy(),oof),
                            ('Allen external',test.age_years.to_numpy(),pred)]:
            metric_rows.append(dict(model=name,dataset=dataset,**metrics(y,p)))
        reg.save_model(str(OUT/f'xgboost_{name.lower()}_age_matched.json'))
        pd.DataFrame({'feature':cols,'onek_training_median':im.statistics_}).to_csv(
            OUT/f'imputation_{name.lower()}.tsv',sep='\t',index=False)
    m=pd.DataFrame(metric_rows)
    m.to_csv(OUT/'validation_metrics.tsv',sep='\t',index=False)
    predout.to_csv(OUT/'allen_predictions.tsv',sep='\t',index=False)
    oofout.to_csv(OUT/'onek_5fold_oof_predictions.tsv',sep='\t',index=False)
    ages=[(40,59),(60,74),(75,89)]
    bands=[]
    for name,p in preds.items():
        for lo,hi in ages:
            mask=test.age_years.between(lo,hi).to_numpy()
            bands.append(dict(model=name,age_band=f'{lo}-{hi}',**metrics(test.age_years.to_numpy()[mask],p[mask])))
    pd.DataFrame(bands).to_csv(OUT/'allen_age_band_metrics.tsv',sep='\t',index=False)
    plot(train,test,preds,m)
    manifest=dict(training='OneK1K',external='Allen',age_range='40-89 inclusive',
                  n_training=len(train),n_external=len(test),seed=SEED,cv='5-fold shuffled, random_state=42',
                  features=groups,imputation='Training-fold medians for CV; full OneK1K medians for Allen',
                  note='Feature orientation and z-score reference parameters were frozen upstream using OneK1K only. Allen ages were used for evaluation only.')
    (OUT/'model_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(m.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
    print('Allen age bands:\n',pd.DataFrame(bands).to_string(index=False,float_format=lambda v:f'{v:.4f}'))

if __name__=='__main__': main()
