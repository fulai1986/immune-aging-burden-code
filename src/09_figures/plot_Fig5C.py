from pathlib import Path
import os,hashlib,json
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
os.chdir(Path(__file__).resolve().parent)
m=Path('../../..')
p=Path('supplementary_data/S_IAA_MOLECULAR/IAA_TRANSCRIPTOME_C_matched_effects.tsv.gz')
sha=hashlib.sha256((m/p).read_bytes()).hexdigest()
assert sha==pd.read_table(m/'TABLE_MANIFEST.tsv').set_index('file').loc[str(p),'sha256']
d=pd.read_table(m/p)
x,y=d.logFC_hl,d.beta_IAA10
assert len(d)==62729 and not d.duplicated(['gene_id','subtype']).any()
assert (d.same_direction==(x*y>0)).all()
both=d.highlow_sig & d.continuous_sig
assert (both==((d.FDR_global_cont<.05)&(d.FDR_global_hl<.05))).all()
rho=x.corr(y,method='spearman')
groups=[(d.same_direction&~both,'#87949e',.38,10,'Other concordant'),(~d.same_direction,'#8751ad',.47,11,'Discordant'),(both,'#142d43',.94,24,'Significant in both')]
assert [int(g.sum()) for g,*_ in groups]==[49352,13104,273] and (sum(g.astype(int) for g,*_ in groups)==1).all()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.labelsize':18,'axes.labelweight':'bold','pdf.fonttype':42,'svg.fonttype':'none','text.color':'#15293a','axes.labelcolor':'#15293a','axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(11,7.5));fig.subplots_adjust(left=.145,right=.98,bottom=.14,top=.85)
ax.set(xlim=(-2.8,2.8),ylim=(-.72,.72),xticks=range(-2,3),yticks=np.arange(-3,4)*.2,xlabel='High vs low IAA (log₂ fold change)',ylabel='Continuous IAA β\n(log₂ fold change per 10 IAA years)')
ax.tick_params(pad=6)
ax.xaxis.labelpad=9
for f in [ax.axvline,ax.axhline]:f(0,color='#657989',ls=(0,(5,4)),lw=1,zorder=0)
handles=[]
for g,col,alpha,size,label in groups:
 ax.scatter(x[g],y[g],color=col,s=size,alpha=alpha,lw=0,rasterized=True,zorder=2)
 handles.append(Line2D([],[],marker='o',ms=10,color=col,lw=0,label=f'{label}\n(n = {g.sum():,})'))
fig.legend(handles=[handles[i] for i in [2,0,1]],loc='upper center',bbox_to_anchor=(.54,.995),frameon=False,ncol=3,handlelength=1,handletextpad=.48,columnspacing=1.9,prop={'weight':'bold','size':14})
ax.text(.025,.958,f'Spearman ρ = {rho:.3f}\n{d.same_direction.mean():.1%} concordance\n62,729 gene–subtype pairs',transform=ax.transAxes,ha='left',va='top',weight='bold',fontsize=15,linespacing=1.35)
labels=[('SOX4','CD4 Naive',(-1.32,-.655)),('PLAAT2','CD8 TEM',(-2.55,-.155)),('ID2','CD8 Naive',(-2.55,.115)),('ID2','CD8 TEM',(.67,-.21)),('GZMH','CD8 TEM',(1.38,.10)),('CES1','NK',(.13,.565))]
for gene,sub,xy in labels:
 i,=d.index[(d.gene_name==gene)&(d.subtype==sub)]
 assert both[i]
 color='#ab4228' if y[i]>0 else '#17669c'
 ax.annotate(gene+' · '+sub,xy=(x[i],y[i]),xytext=xy,color=color,fontsize=13.5,weight='bold',va='center',arrowprops=dict(arrowstyle='-',lw=1.25,color=color,shrinkB=3))
fig.canvas.draw()
assert sum(len(c.get_offsets()) for c in ax.collections)==62729
for c in ax.collections:
 pts=ax.transData.transform(c.get_offsets())
 assert np.all(pts>ax.bbox.min+4) and np.all(pts<ax.bbox.max-4)
for name,dpi in [('Fig5C_preview.png',100),('Fig5C.png',600),('Fig5C.pdf',600),('Fig5C.svg',600)]:
 fig.savefig(name,dpi=dpi,facecolor='white')
report=dict(source=str(p),sha256=sha,points=len(d),plotted=sum(len(c.get_offsets()) for c in ax.collections),outside=0,concordant=int(d.same_direction.sum()),discordant=int((~d.same_direction).sum()),significant_both=int(both.sum()),rho=rho,matplotlib=mpl.__version__)
print(report)
Path('check.json').write_text(json.dumps(report,indent=2))
