import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd,numpy as np
from PIL import Image
out=Path(__file__).resolve().parent
archive=out.parents[2]/'revision_2026-11-30/02_analysis/continuous_iaa_all_donors/continuous_IAA_concordance/ID2_case_study'
plt.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1,'axes.labelweight':'bold','mathtext.default':'regular','axes.unicode_minus':True})
ink='#172c3e';navy='#193D59'
def export(fig,name):
 for ext in ['pdf','svg','png']:
  fig.savefig(out/f'{name}.{ext}',dpi=600,facecolor='white')
 fig.savefig(out/f'{name}_preview.png',dpi=158,facecolor='white')
 with Image.open(out/f'{name}.png') as im:
  assert abs(im.info['dpi'][0]-600)<.1
  print(name,im.size)
 plt.close(fig)
def signed(x,n=3):return f'{x:+.{n}f}'.replace('-','−')
def prob(x):
 if x>=.001:return f'{x:.3g}'
 m,e=f'{x:.2e}'.split('e')
 return m+' × 10$^{'+str(int(e))+'}$'
d=pd.read_table(archive/'ID2_donor_level_plot_data.tsv')
q=pd.read_table(archive/'ID2_model_prediction_data.tsv')
stats=pd.read_table(out.parents[2]/'supplementary_data/S_IAA_MOLECULAR/IAA_TRANSCRIPTOME_F_ID2_effects.tsv').set_index('subtype')
fig,axes=plt.subplots(1,2,figsize=(7.1,4.02))
fig.subplots_adjust(left=.09,right=.986,bottom=.305,top=.88,wspace=.16)
for ax,s,col in zip(axes,['CD8 Naive','CD8 TEM'],['#2866a5','#be3d48']):
 t=d[d.subtype==s];u=q[q.subtype==s].sort_values('IAA_years');r=stats.loc[s]
 assert t.donor_id.nunique()==len(t)==r.n_donors and t.n_cells.sum()==r.n_cells
 x,y,l,h=u[['IAA_years','adjusted_response_fit','adjusted_response_lower','adjusted_response_upper']].to_numpy().T
 assert np.allclose(np.diff(y)/np.diff(x)*10,r.continuous_beta_IAA10) and np.allclose([x.min(),x.max()],[t.IAA_years.min(),t.IAA_years.max()])
 assert np.isfinite(t.ID2_covariate_adjusted_log2_CPM).all() and (l<=y).all() and (h>=y).all()
 print(s,len(t),r.continuous_beta_IAA10,r.continuous_PValue,r.continuous_FDR_global)
 ax.scatter(t.IAA_years,t.ID2_covariate_adjusted_log2_CPM,s=9,facecolors='#526679',edgecolors='#374c60',linewidth=.4,alpha=.23)
 ax.fill_between(x,l,h,color=col,alpha=.18,lw=0)
 ax.plot(x,y,color=col,lw=2.2)
 ax.set_xlim(-38,37);ax.set_xticks([-30,-15,0,15,30])
 ax.set_ylim(t.ID2_covariate_adjusted_log2_CPM.min()-.17,t.ID2_covariate_adjusted_log2_CPM.max()+.17)
 ax.yaxis.set_major_locator(plt.MultipleLocator(1))
 ax.tick_params(labelsize=10,width=1,length=3.4)
 ax.set_title(s,fontsize=14,weight='bold',pad=11,color=ink)
 b=ax.get_position();cx=(b.x0+b.x1)/2
 fig.add_artist(FancyBboxPatch((b.x0,.017),b.width,.155,boxstyle='round,pad=0.003,rounding_size=.011',transform=fig.transFigure,fc=col,alpha=.075,ec='none'))
 ci=f'{r.continuous_CI_lower:.3f} to {r.continuous_CI_upper:.3f}'.replace('-','−')
 label=fig.text(cx,.129,f'β / 10 IAA years = {signed(r.continuous_beta_IAA10)}   (95% CI {ci})',ha='center',va='center',fontsize=8.55,color=col,weight='bold')
 assert label.get_window_extent(fig.canvas.get_renderer()).width < b.width * fig.bbox.width
 fig.text(cx,.062,f'P = {prob(r.continuous_PValue)}    FDR = {prob(r.continuous_FDR_global)}',ha='center',va='center',color=ink,fontsize=9.65)
axes[0].set_ylabel(r'Adjusted $\it{ID2}$ expression (log$_2$ CPM)',size=11,color=ink,labelpad=7)
fig.text(.536,.218,'Immune age acceleration (years)',ha='center',va='center',fontsize=12.4,weight='bold',color=ink)
export(fig,'Fig5D')
