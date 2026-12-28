from pathlib import Path
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
src=Path('../../../revision_2026-12-12/02_analysis/iaa_high_low_demographics')
def read(n):return pd.read_csv(src/(n+'.tsv'),sep='\t')
s=read('group_summary');d=read('donor_demographics');p=read('demographic_tests').set_index('comparison').p_value
assert d.donor_id.is_unique and len(d)==394 and s.group.tolist()==['High IAA','Low IAA']
mpl.rcParams.update({'font.family':'Arial','font.size':15,'axes.labelsize':18,'axes.labelweight':'bold','xtick.labelsize':16,'ytick.labelsize':14,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(10.735,5.10),dpi=400)
a,b=[fig.add_axes([x,.22,.365,.726]) for x in [.101,.605]]
fig.text(.016,.947,'C',fontsize=20,va='top')
for ax in (a,b):
 ax.set_xticks([0,1],[f'{r.group}\n(n = {r.n})' for r in s.itertuples()]);ax.set_xlim(-.65,1.65)
bot=np.zeros(2);checks=[]
for sex,col in [('female','#CC79A7'),('male','#0072B2')]:
 counts=s[sex+'_n'].values
 h=100*counts/s.n.values
 bars=a.bar([0,1],h,bottom=bot,width=.67,color=col,edgecolor='white',linewidth=1.2,label=sex.title())
 for i,bar in enumerate(bars):
  assert sum((d.group==s.group[i])&(d.sex==sex))==counts[i]
  label=a.text(i,bot[i]+h[i]/2,f'{counts[i]}\n({h[i]:.1f}%)',ha='center',va='center',color='white' if sex=='male' else '#211022',fontsize=15,fontweight='bold')
  checks.append((bar,label))
 bot+=h
a.set_ylim(0,118);a.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%']);a.set_ylabel('Proportion of donors')
a.legend(loc='lower center',bbox_to_anchor=(.5,-.30),ncol=2,frameon=False,fontsize=14,borderaxespad=0)
rng=np.random.default_rng(20261212)
for i,c in enumerate(['#D55E00','#0072B2']):
 v=d.age[d.group==s.group[i]].values
 assert len(v)==197 and np.isfinite(v).all()
 b.scatter(i+rng.uniform(-.20,.20,len(v)),v,s=17,c=c,alpha=.4,edgecolors='none',zorder=2)
 b.boxplot(v,positions=[i],widths=.48,manage_ticks=False,patch_artist=True,showfliers=False,boxprops=dict(facecolor='white',alpha=.75,edgecolor=c,linewidth=1.7),medianprops=dict(color='black',linewidth=2),whiskerprops=dict(color=c,linewidth=1.5),capprops=dict(color=c,linewidth=1.5),zorder=3)
b.set_ylim(15,112);b.set_yticks([20,40,60,80,100]);b.set_ylabel('Age (years)')
for ax,t,k in [(a,'Fisher exact','Sex'),(b,'Mann–Whitney','Age')]:
 ax.text(.5,.953,f'{t} P = {p[k]:.3f}',transform=ax.transAxes,ha='center',va='center')
fig.canvas.draw()
for bar,label in checks:
 r=bar.get_window_extent();q=label.get_window_extent()
 assert r.contains(q.x0-20,q.y0) and r.contains(q.x1+20,q.y1)
for ext in ['pdf','png','svg']:fig.savefig('FigS3C.'+ext,dpi=400)
fig.savefig('preview.png',dpi=105)
