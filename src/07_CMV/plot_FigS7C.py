from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde,fisher_exact
from statsmodels.stats.proportion import proportion_confint
O=Path(__file__).resolve().parent;d=pd.read_csv(O.parent/'analysis_donors.tsv',sep='\t')
d=d[d.group.isin(['Low','High']) & d.cmv.notna()].rename(columns={'group':'allen_age_residual_group'})
assert len(d)==88
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})
colors={'Low':'#2878B5','High':'#E47721'}
fig,(ax,bar)=plt.subplots(1,2,figsize=(13,6.8),gridspec_kw={'width_ratios':[1.65,1]});fig.subplots_adjust(left=.08,right=.98,top=.94,bottom=.23,wspace=.32)
# Integrated 75% probability contours on a grid broad enough to capture KDE tails.
values=d[['composition_residual','state_residual']].to_numpy()
span=np.ptp(values,axis=0);low=values.min(axis=0)-2*span;high=values.max(axis=0)+2*span
xx,yy=np.meshgrid(np.linspace(low[0],high[0],650),np.linspace(low[1],high[1],650));grid=np.vstack([xx.ravel(),yy.ravel()]);audit=[]
for group in ['Low','High']:
 sub=d[d.allen_age_residual_group.eq(group)];v=sub[['composition_residual','state_residual']].to_numpy().T
 density=gaussian_kde(v)(grid).reshape(xx.shape);ordered=np.sort(density.ravel())[::-1];threshold=ordered[np.searchsorted(np.cumsum(ordered),.75*ordered.sum())]
 audit.append({'IAA_group':group,'n':len(sub),'KDE_mass':.75,'threshold':threshold,'bandwidth':'scott'})
 ax.contourf(xx,yy,density,levels=[threshold,density.max()*1.001],colors=[colors[group]],alpha=.08,zorder=1)
 ax.contour(xx,yy,density,levels=[threshold],colors=[colors[group]],linewidths=2.5,linestyles='dashed' if group=='Low' else 'solid',zorder=4)
 for cmv,marker in [('Negative','o'),('Positive','^')]:
  z=sub[sub.cmv.eq(cmv)];ax.scatter(z.composition_residual,z.state_residual,s=90 if cmv=='Positive' else 65,marker=marker,facecolors=colors[group] if cmv=='Positive' else 'white',edgecolors=colors[group],linewidths=1.7,alpha=1,zorder=5)
ax.axhline(0,color='#7B858C',lw=1,ls=(0,(5,4)));ax.axvline(0,color='#7B858C',lw=1,ls=(0,(5,4)))
ax.set_xlim(values[:,0].min()-.35,values[:,0].max()+.35);ax.set_ylim(values[:,1].min()-.35,values[:,1].max()+.35)
ax.set_xlabel('Composition burden residual',fontsize=16);ax.set_ylabel('State burden residual',fontsize=16)
counts=[]
for j,group in enumerate(['Low','High']):
 s=d[d.allen_age_residual_group.eq(group)];n=len(s);p=int(s.cmv.eq('Positive').sum());counts.append([p,n-p]);ci=proportion_confint(p,n,method='wilson');v=p/n*100
 bar.bar(j,v,width=.57,color=colors[group],alpha=.9)
 bar.errorbar(j,v,yerr=[[v-ci[0]*100],[ci[1]*100-v]],fmt='none',color='#29343D',capsize=5,lw=1.7)
 bar.text(j,2,f'{p}/{n}\n{v:.1f}%',ha='center',va='bottom',color='white',fontweight='bold',fontsize=14)
od,pv=fisher_exact(counts)
# Low/High row order => invert to report High versus Low odds ratio.
od=1/od
bar.plot([0,0,1,1],[91,94,94,91],color='#29343D',lw=1.2)
bar.text(.5,97,f'P = {pv:.3g}',ha='center',va='bottom',fontsize=13,fontweight='bold')
bar.set_ylim(0,113);bar.set_yticks([0,25,50,75,100]);bar.set_xticks([0,1],['Low IAA\n(n = 44)','High IAA\n(n = 44)']);bar.set_ylabel('CMV-positive donors (%)',fontsize=16);bar.set_xlim(-.6,1.6)
for a in [ax,bar]:a.spines[['top','right']].set_visible(False)
handles=[Line2D([],[],color=colors['Low'],ls='--',lw=2.5,label='Low IAA (n = 44)'),Line2D([],[],color=colors['High'],lw=2.5,label='High IAA (n = 44)'),Line2D([],[],ls='none',marker='^',color='#59656F',markersize=11,markeredgewidth=1.7,label='CMV+'),Line2D([],[],ls='none',marker='o',markerfacecolor='white',markeredgecolor='#59656F',markersize=11,markeredgewidth=1.7,label='CMV−')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=4,frameon=False,fontsize=12)
for ext in ['png','pdf','svg']:fig.savefig(O/f'FigS7C_depthmatched.{ext}',dpi=350,bbox_inches='tight')
pd.DataFrame(audit).to_csv(O/'KDE_contour_parameters_v2.tsv',sep='\t',index=False)
fig.savefig(O/'preview.png',dpi=75,bbox_inches='tight')
