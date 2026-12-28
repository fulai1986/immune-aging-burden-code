from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
ROOT=Path('__WORK__/onek/results/aucell_l2/global_burden_12composition_9state')
d=pd.read_csv(ROOT/'iaa_stratified_composition_state_residual_quadrants_donors.tsv',sep='\t')
s=pd.read_csv(ROOT/'iaa_stratified_composition_state_residual_quadrants_quadrant_counts.tsv',sep='\t')
# Keep only the requested extreme IAA groups; omit the middle 60%.
d=d[d.acceleration_group.isin(['High 20%','Low 20%'])].copy()
colors={'High 20%':'#D55E00','Low 20%':'#0072B2'}
quadrants=['State high / Composition low','Both high','Both low','Composition high / State low']
conditions=[(d.composition_burden_residual<0)&(d.state_burden_residual>=0),(d.composition_burden_residual>=0)&(d.state_burden_residual>=0),(d.composition_burden_residual<0)&(d.state_burden_residual<0),(d.composition_burden_residual>=0)&(d.state_burden_residual<0)]
d['quadrant']=np.select(conditions,quadrants,default='')
fig,ax=plt.subplots(figsize=(9.2,7.4))
lim=max(float(np.abs(d[['composition_burden_residual','state_burden_residual']].to_numpy()).max())*1.08,1.12)
ax.axhline(0,color='#596873',lw=1.5,ls=(0,(5,4)),zorder=1); ax.axvline(0,color='#596873',lw=1.5,ls=(0,(5,4)),zorder=1)
for g in ['Low 20%','High 20%']:
 sub=d[d.acceleration_group.eq(g)]
 ax.scatter(sub.composition_burden_residual,sub.state_burden_residual,s=30,c=colors[g],alpha=.62,edgecolors='white',linewidths=.3,rasterized=True,zorder=2,label=f'{g} IAA (n = {len(sub)})')
# Add a smooth 90% highest-density contour around each group's main point cloud.
xx, yy = np.meshgrid(np.linspace(-lim, lim, 240), np.linspace(-lim, lim, 240))
contour_styles = {'High 20%': '-', 'Low 20%': (0, (5, 2))}
for g in ['High 20%', 'Low 20%']:
 sub = d[d.acceleration_group.eq(g)]
 vals = np.vstack([sub.composition_burden_residual, sub.state_burden_residual])
 kde = gaussian_kde(vals, bw_method='scott')
 zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
 order = np.argsort(zz.ravel())[::-1]
 mass = np.cumsum(zz.ravel()[order]); mass /= mass[-1]
 level = zz.ravel()[order[np.searchsorted(mass, .90)]]
 ax.contour(xx, yy, zz, levels=[level], colors=[colors[g]], linewidths=2.6,
            linestyles=[contour_styles[g]], alpha=.98, zorder=3)
ax.set(xlim=(-lim,lim),ylim=(-lim,lim)); ax.set_aspect('equal',adjustable='box')
ax.grid(color='#E9EDEF',lw=.75,zorder=0); ax.set_axisbelow(True)
ax.set_xlabel('Composition burden residual',fontsize=17,fontweight='bold',labelpad=10)
ax.set_ylabel('State burden residual',fontsize=17,fontweight='bold',labelpad=10)
ax.tick_params(labelsize=13,width=1.1,length=4,colors='#26343D')
ax.spines[['top','right']].set_visible(False); ax.spines[['left','bottom']].set_color('#66737C')
# Each quadrant label reports High IAA then Low IAA donor count and within-group percentage.
anchors=[(.025,.975,quadrants[0],'left','top'),(.975,.975,quadrants[1],'right','top'),(.025,.025,quadrants[2],'left','bottom'),(.975,.025,quadrants[3],'right','bottom')]
for x,y,q,ha,va in anchors:
 lines=[q]
 for g in ['High 20%','Low 20%']:
  row=s[(s.acceleration_group==g)&(s.quadrant==q)].iloc[0]
  tag='High' if g=='High 20%' else 'Low'
  lines.append(f'{tag}: {int(row.n_donors)} ({row.percent_within_group:.1f}%)')
 ax.text(x,y,'\n'.join(lines),transform=ax.transAxes,ha=ha,va=va,fontsize=11.5,fontweight='bold',color='#26343D',linespacing=1.2,bbox=dict(boxstyle='round,pad=.28',facecolor='white',edgecolor='none',alpha=.86),zorder=4)
handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=colors[g],markeredgecolor='white',markersize=9,label=f'{g} IAA (n = {int((d.acceleration_group==g).sum())})') for g in ['High 20%','Low 20%']]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.56,.015),ncol=2,frameon=False,fontsize=12.5,labelspacing=.65,handletextpad=.5)
fig.subplots_adjust(left=.16,right=.98,bottom=.19,top=.97)
out=ROOT/'iaa_high_low_composition_state_residual_quadrants_combined'
for ext in ['png','pdf','svg']: fig.savefig(out.with_suffix('.'+ext),dpi=350,facecolor='white',bbox_inches='tight',pad_inches=.12)
plt.close(fig)
print(out.with_suffix('.png'))
