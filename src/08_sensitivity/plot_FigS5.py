from pathlib import Path as P
import pandas as pd,numpy as np,shutil,hashlib,os
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
os.chdir(P(__file__).resolve().parent)
f=P('03_figures')
tables=P('../supplementary_data')
def src(n):
 pattern={'performance':'S_IMMUNE_AGE/IAA17_A*','oof':'S_IMMUNE_AGE/IAA17_B*','highlow_matched':'S_IAA_MOLECULAR/IAA17_D*','continuous_matched':'S_IAA_MOLECULAR/IAA17_E*'}[n]
 return pd.read_table(next(tables.glob(pattern))).rename(columns={'beta21_per_10_IAA_years':'logFC21','beta17_per_10_IAA_years':'logFC17'})
mtr=src('performance').query("split=='age_sex_stratified'").copy()
a=src('oof')[['donor_id','fold','age','predicted_age21','predicted_age17','IAA21','IAA17','group21','group17']].copy()
assert len(a)==a.donor_id.nunique()==981
order=['Low','Middle','High']
b=pd.crosstab(a.group21,a.group17).loc[order,order]
assert b.values.tolist()==[[168,29,0],[29,527,31],[0,31,166]]
def paired(n):
 return src(n+'_matched')[['gene_id','gene_name','logFC21','logFC17']]
c=paired('highlow');e=paired('continuous')
assert len(c)==8759 and len(e)==6849
def pair(df):return df.logFC21,df.logFC17
def rho(x,y):return x.corr(y,method='spearman')
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans','axes.labelweight':'bold','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'text.color':'#162e42','axes.labelcolor':'#162e42'})
fs=[plt.figure(figsize=(7.5,6.5)) for _ in range(4)]
ax=[fig.add_axes([.16,.15,.79,.74]) for fig in fs]
def scatter(i,x,y,xlab,ylab):
 u=ax[i];lo=min(x.min(),y.min());hi=max(x.max(),y.max());pad=(hi-lo)*.09
 u.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),xlabel=xlab,ylabel=ylab)
 u.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',c='#597183',lw=1.3)
 assert np.isfinite(x).all() and np.isfinite(y).all()
 u.scatter(x,y,s=22 if i==0 else 13,c='#186caa' if i==0 else '#127e83',alpha=.54 if i==0 else .32,edgecolors='none',rasterized=True)
 u.text(.035,.94,f'Spearman ρ = {rho(x,y):.3f}',transform=u.transAxes,va='top',weight='bold')
scatter(0,a.IAA21,a.IAA17,'21 features · IAA (years)','17 features · IAA (years)')
u=ax[1];u.imshow(b,cmap='Blues',vmin=0,vmax=550,aspect='auto')
u.set(xticks=range(3),yticks=range(3),xticklabels=order,yticklabels=order,xlabel='17 features · IAA group',ylabel='21 features · IAA group')
for i,j in np.ndindex(3,3):u.text(j,i,b.iloc[i,j],ha='center',va='center',weight='bold',fontsize=21,color='white' if b.iloc[i,j]>300 else '#102f4a')
for j,row in enumerate(mtr.itertuples()):ax[0].text(.97,.12-.078*j,f'{row.features} features    R² {row.r2:.3f}    MAE {row.mae:.2f} y',ha='right',fontsize=12,transform=ax[0].transAxes,weight='bold')
scatter(2,*pair(c),'21 features · log₂ fold change','17 features · log₂ fold change')
scatter(3,*pair(e),'21 features · β per 10 IAA years','17 features · β per 10 IAA years')
out=f/'FigS5';out.mkdir(parents=True,exist_ok=True)
for i,(fig,u,title) in enumerate(zip(fs,ax,['IAA estimates (981 donors)','IAA group overlap','High vs low IAA','Continuous IAA'])):
 letter='ABCD'[i]
 u.set_title(title,fontsize=18,weight='bold',pad=16)
 fig.text(.025,.93,letter,fontsize=24,weight='bold')
 u.tick_params(labelsize=13)
 for lab in [u.xaxis.label,u.yaxis.label]:lab.set_fontsize(15)
 if i!=1:
  assert len(u.collections[0].get_offsets())==[981,0,8759,6849][i]
  u.texts[0].set_fontsize(15)
 for ext,dpi in [('png',600),('pdf',500),('svg',500)]:
  fig.savefig(out/f'FigS5{letter}.{ext}',dpi=dpi,facecolor='white')
 fig.savefig(out/f'FigS5{letter}_preview.png',dpi=80)
 plt.close(fig)
