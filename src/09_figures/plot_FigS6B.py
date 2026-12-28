from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
OUT=Path(__file__).resolve().parent
SRC=Path('__WORK__/project/aging/supplementary_data/S_ALLEN_VALIDATION/B_mapping_similarity.tsv')
d=pd.read_csv(SRC,sep='\t');shutil.copy2(SRC,OUT/'source_correlations.tsv')
labels=list(dict.fromkeys(d.allen_label));assert len(labels)==19 and len(d)==81
m=d.pivot(index='allen_label',columns='onek_label',values='spearman_specificity').reindex(index=labels,columns=labels)
assert m.notna().sum().sum()==81
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(12.6,12))
fig.subplots_adjust(left=.23,right=.83,bottom=.24,top=.88)
cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#EEEEEE')
im=ax.imshow(np.ma.masked_invalid(m.values),cmap=cmap,vmin=-1,vmax=1,interpolation='none')
ax.set_xticks(range(19),labels,rotation=55,ha='right',fontsize=11,fontweight='bold')
ax.set_yticks(range(19),labels,fontsize=11,fontweight='bold')
ax.set_xlabel('OneK1K reference',fontsize=20,labelpad=17)
ax.set_ylabel('Mapped Allen',fontsize=20,labelpad=17)
ax.tick_params(length=0,pad=7)
for k in range(19):ax.add_patch(Rectangle((k-.5,k-.5),1,1,fill=False,edgecolor='#DB9900',linewidth=1.7))
for k in range(20):
 ax.axhline(k-.5,color='white',lw=.35);ax.axvline(k-.5,color='white',lw=.35)
for k in [6,10,14,17]:
 ax.axhline(k-.5,color='white',lw=2);ax.axvline(k-.5,color='white',lw=2)
for name,start,end in [('CD4 T',0,6),('CD8 T',6,10),('B',10,14),('NK',14,17),('Mono.',17,19)]:
 ax.text((start+end-1)/2,-1.0,name,ha='center',va='bottom',fontsize=12,fontweight='bold',clip_on=False)
for sp in ax.spines.values():sp.set_visible(False)
cax=fig.add_axes([.865,.38,.018,.25]);cb=fig.colorbar(im,cax=cax,ticks=[-1,-.5,0,.5,1]);cb.ax.set_title('Spearman ρ',fontsize=12,fontweight='bold',pad=12)
fig.legend(handles=[Patch(facecolor='none',edgecolor='#DB9900',linewidth=1.7,label='Same-name subtype'),Patch(facecolor='#EEEEEE',edgecolor='none',label='Not evaluated')],loc='lower center',bbox_to_anchor=(.52,.035),frameon=False,ncol=2,fontsize=12)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'allen_onek1k_training_similarity_unified.{ext}',dpi=350,bbox_inches='tight',facecolor='white')
(OUT / 'README_FigS6B.md').write_text('''# Allen and OneK1K subtype similarity

The 19 × 19 matrix shows mapped Allen subtypes in rows and OneK1K reference
subtypes in columns. The 81 within-lineage comparisons use the Spearman
correlations in Table S8B. Light gray marks the 280 cross-lineage pairs
that were not evaluated. Gold outlines mark subtypes with matching names.
The color scale ranges from −1 to 1.

This figure assesses the consistency of expression specificity across
2,000 SingleR training genes. It cannot establish independent classification
accuracy. The script uses existing correlations and subtype assignments.

The output directory contains the PNG, PDF and SVG files and a copy of
the input table named source_correlations.tsv.
''', encoding='utf-8')
print(OUT/'allen_onek1k_training_similarity_unified.png')
