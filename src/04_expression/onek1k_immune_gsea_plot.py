from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P=Path('__WORK__/project')
OUT=Path(__file__).parent
def save_publication_figure(fig, stem, formats, dpi):
    for ext in formats:
        fig.savefig(stem.with_suffix("."+ext), dpi=dpi, bbox_inches="tight")
data=pd.read_csv(P/'aging/revision_2026-11-30/02_analysis/global_globin_exclusion/hallmark_gsea_all_results.tsv',sep='\t')
de=pd.read_csv('__WORK__/onek/results/muscat_xgboost_iaa_high_vs_low/step03_muscat_all_de_results.tsv.gz',sep='\t')
state=set(pd.read_csv(P/'aging/revision_2026-11-29/02_analysis/nonstate_audit/state_gene_union.tsv',sep='\t').gene_name.dropna())
excluded=state|set(['HBA1','HBA2','HBB','HBD','HBG2','HBM','HBQ1'])
gmt={}
for line in Path('__WORK__/onek/results/muscat_state_vs_composition/step04_cd4_naive_hallmark/MSigDB_Hallmark_2020.enrichr.gmt').read_text().splitlines():
 f=line.split('\t');gmt[f[0]]=set(f[2:])
subtypes=['B naive','CD8 Naive','Treg','NK','CD14 Mono','CD16 Mono']
spec=[('Interferon Gamma Response','IFN-γ response','#C72F43'),('Interferon Alpha Response','IFN-α response','#E87722'),('TNF-alpha Signaling via NF-kB','TNF-α / NF-κB','#3B954E')]
d=data[data.subtype.isin(subtypes)&data.pathway.isin([x[0] for x in spec])].copy()
assert len(d)==18 and d[['subtype','pathway']].duplicated().sum()==0
d.to_csv(OUT/'plot_data.tsv',sep='\t',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none','figure.constrained_layout.use':False})
fig,ax=plt.subplots(figsize=(7.6,5.6))
for j,(path,name,col) in enumerate(spec):
 for i,cell in enumerate(subtypes):
  row=d[(d.pathway==path)&(d.subtype==cell)].iloc[0];y=5-i+(1-j)*.22
  ax.plot([0,row.NES],[y,y],color=col,lw=2)
  ax.scatter(row.NES,y,s=100,edgecolor=col,facecolor=col if row.padj_all_subtypes<.05 else 'white',linewidth=1.8,zorder=3)
ax.axvline(0,color='#8A969E',ls='--',lw=1);ax.set_yticks(range(6),subtypes[::-1]);ax.set_xlim(-1.55,2.65)
ax.set_xlabel('Normalized enrichment score (NES)',fontweight='bold',fontsize=13)
ax.set_xticks([-1,0,1,2]);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0,labelsize=12)
ax.text(.02,1.02,'← Low IAA enriched',transform=ax.transAxes,fontsize=10);ax.text(.58,1.02,'High IAA enriched →',transform=ax.transAxes,fontsize=10)
h=[Line2D([0],[0],marker='o',ls='',color=c,label=n,markersize=7) for _,n,c in spec]+[Line2D([0],[0],marker='o',ls='',color='#555',label='FDR < 0.05',markersize=7),Line2D([0],[0],marker='o',ls='',color='#555',markerfacecolor='white',label='FDR ≥ 0.05',markersize=7)]
ax.legend(handles=h,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3,frameon=False,fontsize=9)
fig.subplots_adjust(left=.24,right=.98,top=.92,bottom=.25)
save_publication_figure(fig,OUT/'01_nes_lollipop',formats=['png','pdf','svg'],dpi=450);plt.close(fig)

fig,axes=plt.subplots(3,1,figsize=(9,9),sharex=False)
qc=[]
for ax,(path,name,col) in zip(axes,spec):
 selected=d[(d.pathway==path)&(d.padj_all_subtypes<.05)].sort_values('NES',ascending=False)
 shades=plt.get_cmap({'IFN-γ response':'Reds','IFN-α response':'Oranges','TNF-α / NF-κB':'Greens'}[name])(np.linspace(.9,.48,len(selected)))
 for (_,row),color in zip(selected.iterrows(),shades):
  z=de[(de.subtype==row.subtype)&de.gene_name.notna()&~de.gene_name.isin(excluded)].copy()
  z=z.sort_values('logFC',key=lambda s:s.abs(),ascending=False).drop_duplicates('gene_name').sort_values('logFC',ascending=False).reset_index(drop=True)
  hits=z.gene_name.isin(gmt[path]).to_numpy();w=np.abs(z.logFC.to_numpy(float))
  walk=np.cumsum(np.where(hits,w/w[hits].sum(),-1/(len(z)-hits.sum())))
  es=walk.max() if abs(walk.max())>=abs(walk.min()) else walk.min()
  if not np.isclose(es,row.ES,atol=1e-7): raise ValueError(f'{row.subtype} {path}: ES mismatch {es} {row.ES}')
  ax.plot(np.arange(1,len(z)+1),walk,color=color,lw=2,label=f'{row.subtype}  (NES {row.NES:.2f}; FDR {row.padj_all_subtypes:.2g})')
  qc.append([row.subtype,path,len(z),es,row.ES,row.NES,row.padj_all_subtypes])
 ax.axhline(0,color='#9AA2A9',lw=.8,ls='--');ax.set_title(name,loc='left',fontweight='bold',color=col,fontsize=14)
 ax.set_ylabel('Enrichment score',fontsize=11);ax.set_xlabel('Ranked genes',fontsize=10)
 ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper right',fontsize=8,frameon=True)
fig.subplots_adjust(left=.10,right=.98,top=.95,bottom=.07,hspace=.63)
save_publication_figure(fig,OUT/'02_significant_gsea_curves',formats=['png','pdf','svg'],dpi=450);plt.close(fig)
pd.DataFrame(qc,columns=['subtype','pathway','ranked_genes','reconstructed_ES','saved_ES','NES','cross_subtype_FDR']).to_csv(OUT/'curve_qc.tsv',sep='\t',index=False)
