#!/usr/bin/env python3
"""Reference-style canonical-marker concordance figures for mapped L2 subtypes."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

root=Path(__file__).resolve().parent
out=root/'subtype_canonical_marker_2026-11-12'
assert not out.exists()
out.mkdir()
data=pd.read_csv(root/'canonical_marker_expression_by_subtype.tsv',sep='\t')
assert set(data.cohort)=={'OneK1K','Allen'}

groups={
 'CD4_T':{
  'CD4 Naive':['TCF7','SELL','CCR7'],
  'CD4 TCM':['CCR7','IL7R','TCF7'],
  'CD4 TEM':['GZMK','IL7R'],
  'CD4 CTL':['GZMB','PRF1','NKG7'],
  'CD4 Proliferating':['MKI67','TOP2A'],
  'Treg':['FOXP3','IL2RA','CTLA4','IKZF2']},
 'CD8_T':{
  'CD8 Naive':['TCF7','SELL','CCR7'],
  'CD8 TCM':['CCR7','IL7R','TCF7'],
  'CD8 TEM':['NKG7','GZMB','PRF1'],
  'CD8 Proliferating':['MKI67','TOP2A']},
 'B':{
  'B naive':['IGHD','TCL1A'],
  'B intermediate':['CD24','TNFRSF13B'],
  'B memory':['CD27','TNFRSF13B'],
  'Plasmablast':['MZB1','XBP1','JCHAIN']},
 'NK':{
  'NK':['KLRD1','FCGR3A'],
  'NK_CD56bright':['NCAM1'],
  'NK Proliferating':['MKI67','TOP2A']},
 'Monocyte':{
  'CD14 Mono':['CD14','S100A8','S100A9'],
  'CD16 Mono':['FCGR3A','MS4A7','LST1']}}

palette=['#4c83b7','#e28c51','#2e9a80','#9275b8','#cf5b98','#63a6b9']
panels=[]; concord=[]
for lineage,panel in groups.items():
    names=list(panel); markers=list(dict.fromkeys(g for v in panel.values() for g in v))
    m={}; raw={}
    for cohort in ('OneK1K','Allen'):
        x=data[(data.cohort==cohort)&data.label.isin(names)]
        tab=x.pivot(index='gene',columns='label',values='mean_logcp10k').loc[markers,names]
        raw[cohort]=tab
        score=np.array([tab.loc[v].mean(axis=0).to_numpy() for v in panel.values()])
        center=score.mean(axis=1,keepdims=True)
        sd=np.maximum(score.std(axis=1,keepdims=True),0.05)
        m[cohort]=(score-center)/sd
        for i,(target,gs) in enumerate(panel.items()):
            for j,query in enumerate(names):
                panels.append({'lineage':lineage,'cohort':cohort,'marker_set':target,
                               'mapped_subtype':query,'mean_logcp10k':score[i,j],
                               'row_z':m[cohort][i,j],'n_markers':len(gs)})
    for name in names:
        r=raw['OneK1K'][name].to_numpy()
        q=raw['Allen'][name].to_numpy()
        rho=float(spearmanr(r,q).statistic)
        concord.append({'lineage':lineage,'subtype':name,'spearman_rho':rho,
                        'n_distinct_markers':len(markers),
                        'n_cells_onek':int(data[(data.cohort=='OneK1K')&(data.label==name)].sampled_cells.iloc[0]),
                        'n_cells_allen':int(data[(data.cohort=='Allen')&(data.label==name)].sampled_cells.iloc[0])})

    n=len(names)
    fig=plt.figure(figsize=(max(14,n*2.5),max(8,4.6+n*0.58)),layout='constrained')
    gs=GridSpec(2,3,figure=fig,height_ratios=[1.1,max(2.3,n*0.5)],
                width_ratios=[1.15,1.15,0.95])
    ax_table=fig.add_subplot(gs[0,:])
    ax_table.axis('off')
    cell_text=[[k,', '.join(v)] for k,v in panel.items()]
    tab=ax_table.table(cellText=cell_text,colLabels=['Mapped subtype','Canonical marker set'],
                       colWidths=[0.24,0.74],cellLoc='left',loc='center')
    tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.24)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('#dddddd');cell.set_linewidth(0.5)
        if i==0: cell.set_facecolor('#eaeaea');cell.set_text_props(weight='bold')
        elif j==0: cell.set_facecolor(palette[(i-1)%len(palette)]+'33')
    ax_table.set_title('A  Shared canonical marker panel',loc='left',fontweight='bold',pad=7)
    axes=[fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])]
    for ax,cohort,letter in zip(axes,('OneK1K','Allen'),('B','C')):
        mat=m[cohort]
        im=ax.imshow(mat,cmap='RdBu_r',vmin=-1.7,vmax=1.7,aspect='auto')
        ax.set_xticks(range(n),names,rotation=48,ha='right',fontsize=9)
        ax.set_yticks(range(n),names,fontsize=9)
        ax.set_xlabel('Mapped subtype');ax.set_ylabel('Canonical marker set')
        ax.set_title(f'{letter}  {cohort} mapped subtypes',loc='left',fontweight='bold')
        ax.set_xticks(np.arange(-.5,n,1),minor=True)
        ax.set_yticks(np.arange(-.5,n,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1)
        ax.tick_params(which='minor',bottom=False,left=False)
        for i in range(n): ax.add_patch(Rectangle((i-.5,i-.5),1,1,fill=False,ec='#555',lw=1.1))
    cb=fig.colorbar(im,ax=axes,location='right',fraction=0.025,shrink=0.55)
    cb.set_label('Marker-set z score within cohort')
    ax=fig.add_subplot(gs[1,2]);co=pd.DataFrame([x for x in concord if x['lineage']==lineage])
    ax.barh(np.arange(n),co.spearman_rho,color=palette[:n],height=0.62)
    ax.set_yticks(range(n),names,fontsize=9)
    ax.invert_yaxis();ax.set_xlim(-1,1.05);ax.axvline(0,color='#888',lw=0.8)
    ax.set_xlabel('Spearman ρ across marker genes')
    ax.set_title('D  Same-subtype marker profile',loc='left',fontweight='bold')
    for i,v in enumerate(co.spearman_rho): ax.text(max(v,0)+0.03,i,f'{v:.2f}',va='center',fontsize=9)
    fig.suptitle(f'Canonical-marker concordance of {lineage.replace("_"," ")} subtypes',fontsize=16,fontweight='bold')
    fig.text(0.5,-0.005,'Up to 1,000 sampled cells per subtype per cohort. Heatmaps are row-standardized separately within each cohort; bars compare raw gene-level subtype profiles.',ha='center',fontsize=8)
    fig.savefig(out/f'canonical_marker_concordance_{lineage}.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

pd.DataFrame(panels).to_csv(out/'marker_set_heatmap_values.tsv',sep='\t',index=False)
pd.DataFrame(concord).to_csv(out/'subtype_marker_profile_spearman.tsv',sep='\t',index=False)
pd.DataFrame([{'lineage':lin,'subtype':sub,'marker_genes':', '.join(v)}
              for lin,panel in groups.items() for sub,v in panel.items()]).to_csv(
                  out/'canonical_marker_sets.tsv',sep='\t',index=False)
print(pd.DataFrame(concord).to_string(index=False,float_format=lambda x:f'{x:.3f}'))
