import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd,numpy as np
from PIL import Image
out=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1,'axes.labelweight':'bold','mathtext.default':'regular','axes.unicode_minus':True})
ink='#172c3e';navy='#193D59'
def export(fig,name):
 for ext in ['pdf','svg','png']:
  fig.savefig(out/f'{name}.{ext}',dpi=600,facecolor='white')
 fig.savefig(out/f'{name}_preview.png',dpi=122,facecolor='white')
 with Image.open(out/f'{name}.png') as im:
  assert abs(im.info['dpi'][0]-600)<.1
  print(name,im.size)
 plt.close(fig)
def signed(x,n=3):return f'{x:+.{n}f}'.replace('-','−')
def prob(x):
 if x>=.001:return f'{x:.3g}'
 m,e=f'{x:.2e}'.split('e')
 return m+' × 10$^{'+str(int(e))+'}$'
tables=Path('__WORK__/project/aging/supplementary_data')
m=pd.read_table(tables/'S_ALLEN_CMV/B_all_feature_joint_models.tsv')
labels={'CD8_T_per_PBMC':'CD8 T / PBMC','CD4_CTL_within_CD4_T':'CD4 CTL / CD4 T','CD8_Naive_within_CD8_T':'CD8 Naive / CD8 T','B_memory_within_B_lineage':'B memory / B lineage','CD8_TEM__cytotoxicity':'CD8 TEM cytotoxicity','CD8_TEM__naive_lymphoid_quiescence':'CD8 TEM naive quiescence','CD8_TEM__exhaustion_checkpoint':'CD8 TEM checkpoint'}
assert set(m[(m.factor=='CMV+')&(m.fdr_bh_21<.05)].feature)==set(labels)
assert len(m)==42 and not m.duplicated(['feature','factor']).any()
fig=plt.figure(figsize=(5.65,4.48));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,fc,r=.009):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor='none'))
def txt(x,y,string,fs=10.5,color=ink,ha='center',bold=True,rot=0):
 ax.text(x,y,string,fontsize=fs,color=color,weight='bold' if bold else 'normal',ha=ha,va='center',rotation=rot,linespacing=1.03)
box(.005,.882,.99,.111,navy,.014)
for x,v in zip([.255,.551,.727,.906],['Feature','Age\nper decade','CMV+\nvs CMV−','Direction']):txt(x,.937,v,10.6,'white')
box(.005,.442,.057,.424,'#e0edf8');txt(.0335,.654,'Composition',10,navy,rot=90)
box(.005,.097,.057,.318,'#ffedde');txt(.0335,.256,'State',10,navy,rot=90)
for i,(key,name) in enumerate(labels.items()):
 y=.816-i*.108-(.02 if i>=4 else 0)
 if i!=0:ax.plot([.074,.994],[y+.054+(i==4)*.01]*2,color='#b8cad6' if i==4 else '#e4ebef',lw=1 if i==4 else .55)
 txt(.076,y,name,9.5 if i==5 else 10,ha='left')
 vals=[]
 for x,fac in zip([.551,.727],['Age','CMV+']):
  r=m[(m.feature==key)&(m.factor==fac)].iloc[0]
  assert r.n==223
  v=r.beta_raw_direction_z;vals.append(v)
  box(x-.084,y-.047,.168,.094,'#fbe8dc' if v>0 else '#e3eff9')
  txt(x,y,signed(v,5 if abs(v)<.01 else 3)+('*' if r.fdr_bh_21<.05 else ''),10.7,'#953812' if v>0 else '#154e7d',bold=r.fdr_bh_21<.05)
 same=vals[0]*vals[1]>0
 box(.82,y-.047,.175,.094,'#e8f4ef' if same else '#f1edf7')
 txt(.907,y,'Same' if same else 'Opposite',9.9,'#166246' if same else '#624286')
txt(.006,.044,'β in OneK1K reference SD units',9.7,ha='left')
txt(.994,.044,'* BH FDR < 0.05',9.7,ha='right')
export(fig,'Fig6E')
import statsmodels.api as sm
data=Path('../../supplementary_data/S_ALLEN_VALIDATION')
import sys
if '--aggregate-only' not in sys.argv:
    f=pd.read_table(next(data.glob('F_*')))
    f=f[f.age_years.between(40,89)]
    fig,axs=plt.subplots(1,3,figsize=(13.6,4.12))
    fig.subplots_adjust(left=.035,right=.989,top=.75,bottom=.14,wspace=.18)
    effects=pd.read_table(data/'D_burden_age_models.tsv').query("cohort=='allen'").reset_index(drop=True)
    effects['burden']+='_burden'
    effects=effects.rename(columns={'adjusted_beta_per_10y':'beta_per_10y','adjusted_ci_low':'ci95_low','adjusted_ci_high':'ci95_high','adjusted_p':'p_value','n_adjusted':'n_donors'})
    for i,r in effects.iterrows():
     ax=axs[i];k='depthmatched_'+r.burden
     ax.set_title(r.burden.replace('_',' ').capitalize(),loc='left',fontsize=15,pad=36,weight='bold',color=ink,bbox=dict(boxstyle='round,pad=.23',fc='#e1edf7',ec='none'))
     ax.text(0,1.04,f'Adjusted β/10 y = {r.beta_per_10y:.3f}  (95% CI {r.ci95_low:.3f}–{r.ci95_high:.3f})',transform=ax.transAxes,fontsize=10.4,color=ink)
     ax.axhline(0,color='#91a3b0',ls=(0,(4,4)),lw=1,zorder=0)
     for sex,col in [('Female','#d9516b'),('Male','#0873ae')]:
      g=f[f.sex==sex];x=g.age_years;y=g[k]; assert y.notna().all()
      xx=np.linspace(x.min(),x.max(),120)
      pr=sm.OLS(y,sm.add_constant(x)).fit().get_prediction(sm.add_constant(xx)).summary_frame()
      ax.fill_between(xx,pr.mean_ci_lower.to_numpy(),pr.mean_ci_upper.to_numpy(),color=col,alpha=.13,lw=0)
      ax.scatter(x,y,s=17,color=col,alpha=.52,edgecolor='none')
      ax.plot(xx,pr['mean'],lw=2.4,color=col,label=sex)
     lo,hi=ax.get_ylim();ax.set_ylim(lo,hi+.18*(hi-lo))
     ax.text(.02,.93,'P = '+prob(r.p_value),transform=ax.transAxes,fontsize=11,color=ink)
     ax.legend(loc='upper right',fontsize=9,ncol=2,frameon=False,columnspacing=1,handlelength=1.5)
     ax.set(xlim=(39,91),xlabel='Age (years)');ax.tick_params(labelsize=10)
    export(fig,'Fig6A')
s=pd.read_table(data/'C_feature_age_associations.tsv').query("feature_class=='State'").copy()
assert len(s)==18 and not s.duplicated(['cohort','feature']).any()
s['same_direction']=s.groupby('feature').beta_per_10y.transform('prod')>0
fig,ax=plt.subplots(figsize=(9.5,5.35))
fig.subplots_adjust(left=.405,right=.94,top=.81,bottom=.13)
fig.text(.02,.935,'State features (9)',weight='bold',size=16,color=navy)
fig.text(.975,.936,f'Direction concordance  {s.same_direction.sum()//2} / 9',ha='right',size=13,weight='bold',color='#196440')
ax.axvline(0,color='#627487',ls='--',lw=1.25);ax.grid(axis='x',color='#dde5ec',lw=.6)
names=['CD4 Naive — naive quiescence','CD4 TCM — naive quiescence','Treg — checkpoint','CD8 Naive — SASP-like','CD8 TEM — naive quiescence','CD8 TEM — cytotoxicity','CD8 TEM — checkpoint','CD8 TEM — cell cycle','NK — cell cycle']
for cohort,marker,col,dy in [('OneK1K','o','#126fae',-.15),('Allen','s','#e78210',.15)]:
 sub=s[s.cohort==cohort]
 ax.errorbar(sub.beta_per_10y,np.arange(9)+dy,xerr=[sub.beta_per_10y-sub.ci95_low,sub.ci95_high-sub.beta_per_10y],fmt=marker,capsize=4,capthick=1.5,color=col,lw=1.9,ms=7,label=cohort)
ax.set(ylim=(8.5,-.5),xlim=(-.014,.016),yticks=range(9),yticklabels=names)
ax.tick_params(axis='y',length=0,pad=8)
for lab in ax.get_yticklabels():lab.set_weight('bold');lab.set_fontsize(11.5)
for i,b in enumerate(sub.same_direction):ax.text(1.025,i,'✓' if b else '×',transform=ax.get_yaxis_transform(),fontfamily='DejaVu Sans',va='center',fontsize=15,color='#197440' if b else '#be4040')
ax.spines['left'].set_visible(False)
ax.set_xlabel('Age effect β per 10 years (mean AUCell)',size=12,labelpad=8)
ax.legend(loc='lower center',bbox_to_anchor=(.46,1.01),ncol=2,frameon=False,fontsize=11)
export(fig,'FigS7B')

# S7A uses the matching composition rows from the same published table.
comp=pd.read_table(data/'C_feature_age_associations.tsv').query("feature_class=='Composition'")
a=comp[comp.cohort=='OneK1K'].set_index('feature')
b=comp[comp.cohort=='Allen'].set_index('feature').loc[a.index]
assert len(a)==len(b)==12 and a.index.is_unique and b.index.is_unique
concordant=(a.beta_per_10y*b.beta_per_10y)>0
fig,ax=plt.subplots(figsize=(10,6))
fig.subplots_adjust(left=.39,right=.94,top=.83,bottom=.13)
ax.set_title('Composition features (12)',loc='left',weight='bold',fontsize=16,pad=36,color=navy)
ax.set_title(f'Direction concordance  {concordant.sum()} / 12',loc='right',fontsize=12,pad=36,color='#196440')
ax.axvline(0,color='#627487',ls='--',lw=1.25)
ax.grid(axis='x',color='#dde5ec',lw=.6)
for cohort,sub,marker,col,dy in [('OneK1K',a,'o','#126fae',-.15),('Allen',b,'s','#e78210',.15)]:
 ax.errorbar(sub.beta_per_10y,np.arange(12)+dy,xerr=[sub.beta_per_10y-sub.ci95_low,sub.ci95_high-sub.beta_per_10y],fmt=marker,capsize=4,capthick=1.5,color=col,lw=1.9,ms=7,label=cohort)
ax.set(ylim=(11.5,-.5),yticks=range(12),yticklabels=[x.replace('_per_', ' / ').replace('_within_', ' / ').replace('_',' ') for x in a.index])
ax.tick_params(axis='y',length=0,pad=8,labelsize=12)
ax.set_xlabel('Age effect β per 10 years (empirical logit proportion)',fontsize=12)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
for i,ok in enumerate(concordant):
 ax.text(1.025,i,'✓' if ok else '×',transform=ax.get_yaxis_transform(),fontfamily='DejaVu Sans',va='center',fontsize=15,color='#197440' if ok else '#be4040')
export(fig,'FigS7A')
