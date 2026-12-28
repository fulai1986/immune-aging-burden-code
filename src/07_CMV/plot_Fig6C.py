# -*- coding: utf-8 -*-
"""Allen CMV prediction scatter, with covariate-adjusted predicted-age means."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT=Path(__file__).resolve().parent
src=OUT.parent
d=pd.read_csv(src/'analysis_donors.tsv',sep='\t').dropna(subset=['cmv']).rename(columns={'age':'actual_age','pred':'Combined_predicted_age'})
assert d.donor_id.is_unique and d.cmv.value_counts().to_dict()=={'Positive':127,'Negative':96}
means=pd.read_csv(src/'Fig6C_means.tsv',sep='\t').set_index('positive')
summaries={name:(sum(d.cmv==name),*means.loc[i,['mean','low','high']]) for i,name in enumerate(['Negative','Positive'])}
eff=pd.read_csv(src/'Fig6CD_effects.tsv',sep='\t').set_index('outcome')
beta,diff_lo,diff_hi,pv=eff.loc['pred',['beta','low','high','p']]
print(d.query('actual_age<83').Combined_predicted_age.max())
assert abs(summaries['Positive'][1]-summaries['Negative'][1]-beta)<1e-10

blue,orange='#176DB3','#F47519'

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,
                     'svg.fonttype':'none','figure.constrained_layout.use':False})
fig,ax=plt.subplots(figsize=(8.0,6.6),facecolor='white')
fig.subplots_adjust(left=.115,right=.975,bottom=.14,top=.96)
age_grid=np.linspace(40,89,150)
for name,color,marker in [('Negative',blue,'o'),('Positive',orange,'^')]:
    sub=d[d.cmv==name]
    x=sub.actual_age.to_numpy()
    y=sub.Combined_predicted_age.to_numpy()
    ax.scatter(x,y,s=34 if marker=='o' else 43,color=color,marker=marker,
               alpha=.58 if marker=='o' else .76,edgecolors='none',zorder=2)
    reg=sm.OLS(y,sm.add_constant(x)).fit(cov_type='HC3')
    pred=reg.get_prediction(sm.add_constant(age_grid)).summary_frame(alpha=.05)
    ax.fill_between(age_grid,pred.mean_ci_lower.to_numpy(),pred.mean_ci_upper.to_numpy(),
                    color=color,alpha=.16,zorder=1)
    ax.plot(age_grid,pred['mean'],color=color,lw=2.8,zorder=3)

ax.set(xlim=(38.5,91.5),ylim=(36,105),xticks=[40,50,60,70,80,90],yticks=[40,50,60,70,80,90,100])
ax.set_xlabel('Chronological age (years)',fontsize=16,fontweight='bold',labelpad=8)
ax.set_ylabel('Predicted immune age (years)',fontsize=16,fontweight='bold',labelpad=9)
ax.tick_params(labelsize=11)
ax.grid(color='#DFE5E9',lw=.8)
ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)

# Inset whiskers are HC3 95% CIs for adjusted, standardized group means.
inset=ax.inset_axes([.065,.72,.77,.25],facecolor='white',zorder=8)
inset.patch.set_alpha(.97)
for y,name,color in [(1,'Negative',blue),(0,'Positive',orange)]:
    n,mean,lo,hi=summaries[name]
    inset.barh(y,mean,height=.43,color=color,alpha=.78,zorder=2)
    inset.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt='none',ecolor='#263744',
                   elinewidth=.8,capsize=2.2,capthick=.8,zorder=3)
    inset.text(-25,y,f'CMV{"−" if name=="Negative" else "+"}  (n = {int(n)})',
               fontsize=9.2,va='center')
    inset.text(hi+1.2,y,f'{mean:.2f} y',fontsize=9.4,va='center')
inset.set_yticks([])
inset.set_xlim(-27,90)
inset.set_ylim(-.6,2.65)
inset.set_xticks([0,20,40,60,80])
inset.tick_params(axis='x',labelsize=8.8,length=2)
inset.text(-25,1.88,f'CMV+ − CMV−: +{beta:.2f} y  (95% CI {diff_lo:.2f}–{diff_hi:.2f}); P = {pv:.3g}',
           fontsize=9.2,va='center',color='#263744')
inset.text(-25,2.42,'Adjusted predicted immune age (years)',
           fontsize=11.5,va='center')
for spine in inset.spines.values():
    spine.set_visible(False)
inset.spines['bottom'].set_visible(True)
inset.spines['bottom'].set_linewidth(.8)

ax.legend(handles=[Line2D([0],[0],color=blue,marker='o',lw=2.4,label='CMV− (n = 96)'),
                   Line2D([0],[0],color=orange,marker='^',lw=2.4,label='CMV+ (n = 127)'),
                   Line2D([0],[0],color='#758A99',lw=6,alpha=.25,label='95% CI of fitted mean')],
          loc='lower right',frameon=True,facecolor='white',edgecolor='#C8D0D5',fontsize=10.2)

for ext in ['png','pdf','svg']:
    fig.savefig(OUT/('Fig6C_depthmatched.'+ext),dpi=600,bbox_inches='tight',pad_inches=.08)
fig.savefig(OUT/'preview.png',dpi=100,bbox_inches='tight',pad_inches=.08)
