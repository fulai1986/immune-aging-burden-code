from pathlib import Path
from collections import defaultdict
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from matplotlib.patches import Patch
aging = Path('__WORK__') / 'project/aging'
src = aging / 'supplementary_data/S_IAA_MOLECULAR/IAA_TRANSCRIPTOME_D_nonstate_DEG_and_shared_gene_annotations.tsv'
if not src.exists():
    src = aging / 'revision_2026-11-30/02_analysis/global_globin_exclusion/strict_nonstate_global_fdr_hits.tsv'
out=Path(__file__).resolve().parent
d=pd.read_csv(src,sep='\t');assert len(d)==352 and d.gene_id.nunique()==326 and not d.duplicated(['gene_id','subtype']).any()
low='#4F82BD'; high='#D65D66'; mixed='#8170AE';ink='#20252A'
order=d.groupby('subtype').size().sort_values(ascending=False).index.tolist();sizes=d.pivot_table(index='subtype',columns='direction',values='gene_id',aggfunc='nunique',fill_value=0).reindex(order)
for c in ['higher_in_low_IAA','higher_in_high_IAA']:
 if c not in sizes:sizes[c]=0
records=[]
for gid,x in d.groupby('gene_id'):
 pattern=tuple(sorted(x.subtype)); dirs=set(x.direction);cl='mixed' if len(dirs)>1 else ('high' if 'higher_in_high_IAA' in dirs else 'low');records.append((gid,x.gene_name.iloc[0],pattern,cl))
shared=[r for r in records if len(r[2])>1]; groups=defaultdict(list)
for r in shared:groups[r[2]].append(r)
patterns=sorted(groups,key=lambda k:(-len(groups[k]),[-order.index(z) for z in k],k))
assert len(shared) == 22 and len(patterns) == 11
assert set(d.direction) == {'higher_in_low_IAA', 'higher_in_high_IAA'}
assert ((d.logFC > 0) == d.direction.eq('higher_in_high_IAA')).all()
summary=[]
for rank,pat in enumerate(patterns,1):
 items=groups[pat];row={'rank':rank,'n_genes':len(items),'subtypes':';'.join(pat),'genes':';'.join(sorted(f'{x[1]} ({x[3]})' for x in items))}
 for typ in ['low','high','mixed']:row[typ]=sum(x[3]==typ for x in items)
 summary.append(row)
pd.DataFrame(summary).to_csv(out/'intersection_details.tsv',sep='\t',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,'axes.labelweight':'bold'})
fig=plt.figure(figsize=(9.6,6.8),facecolor='white');gs=fig.add_gridspec(2,2,left=.22,right=.98,bottom=.12,top=.84,width_ratios=[1.15,2.1],height_ratios=[.86,1.45],wspace=.07,hspace=.10)
ax_top=fig.add_subplot(gs[0,1]);ax_left=fig.add_subplot(gs[1,0]);ax_mat=fig.add_subplot(gs[1,1])
x=np.arange(len(patterns));bottom=np.zeros(len(x))
for typ,col in [('low',low),('high',high),('mixed',mixed)]:
 vals=np.array([s[typ] for s in summary]);ax_top.bar(x,vals,bottom=bottom,width=.7,color=col);bottom+=vals
for i,v in enumerate(bottom):ax_top.text(i,v+.14,str(int(v)),ha='center',fontsize=11)
ax_top.set_xlim(-.65,len(x)-.35);ax_top.set_ylim(0,max(bottom)+1.1);ax_top.set_ylabel('Shared genes',fontsize=12);ax_top.set_xticks([]);ax_top.grid(axis='y',color='#E2E7EB');ax_top.set_axisbelow(True);ax_top.spines[['top','right','bottom']].set_visible(False)
y=np.arange(len(order));a=sizes.higher_in_low_IAA.to_numpy();b=sizes.higher_in_high_IAA.to_numpy();ax_left.barh(y,a,color=low,height=.68);ax_left.barh(y,b,left=a,color=high,height=.68)
for i,v in enumerate(a+b):ax_left.text(v+1.6,i,str(int(v)),va='center',fontsize=11)
ax_left.set_yticks(y,order,fontsize=12);ax_left.invert_yaxis();ax_left.set_xlim(0,max(a+b)*1.20);ax_left.set_xlabel('DEG set size',fontsize=12);ax_left.tick_params(axis='y',length=0,pad=6);ax_left.spines[['top','right','left']].set_visible(False);ax_left.grid(axis='x',color='#E2E7EB');ax_left.set_axisbelow(True)
ax_mat.set_xlim(-.65,len(x)-.35);ax_mat.set_ylim(len(order)-.5,-.5);ax_mat.set_yticks([]);ax_mat.set_xticks(x,[str(i+1) for i in x],fontsize=11);ax_mat.set_xlabel('Exact shared intersections (ranked by size)',fontsize=12);ax_mat.tick_params(length=0)
for i in range(len(order)):
 if i%2==0:ax_mat.axhspan(i-.45,i+.45,color='#F3F5F6',zorder=0)
for xi,pat in enumerate(patterns):
 yy=[order.index(s) for s in pat];ax_mat.scatter([xi]*len(order),y,s=38,color='#D9DDDF',zorder=1,linewidths=0)
 ax_mat.plot([xi,xi],[min(yy),max(yy)],color='#303438',lw=1.9,zorder=2)
 ax_mat.scatter([xi]*len(yy),yy,s=65,color='#303438',zorder=3)
ax_mat.spines[['top','right','left']].set_visible(False)
fig.legend(handles=[Patch(facecolor=high,label='Higher in high IAA'),Patch(facecolor=low,label='Higher in low IAA'),Patch(facecolor=mixed,label='Opposite directions')],loc='upper left',bbox_to_anchor=(.18,.79),frameon=False,ncol=1,fontsize=10)
for ext in ['png','pdf']:fig.savefig(out/f'nonstate_globins_excluded_upset.{ext}',dpi=300,bbox_inches='tight',pad_inches=.1)
print('shared',len(shared),'patterns',len(groups),'plotted',len(patterns),'top counts',[s['n_genes'] for s in summary])
