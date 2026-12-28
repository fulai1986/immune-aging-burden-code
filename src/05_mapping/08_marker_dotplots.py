#!/usr/bin/env python3
"""Matched OneK1K/Allen canonical-marker dotplots after hierarchical mapping."""
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent
stage=out.parent/'singler_l2_19_2026-11-12'
onek=Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
allen=Path('__WORK__/project/aging/revision_2026-10-14/02_analysis/scphase_immune_aging_2026-10-26/CD8_T/allen_external/raw/cellxgene_mirror/imm-of-aging_all_cells.cellxgene.h5ad')
groups={
 'CD4_T':(['CD4 Naive','CD4 TCM','CD4 TEM','CD4 CTL','CD4 Proliferating','Treg'],
          ['TCF7','SELL','CCR7','IL7R','GZMK','GZMB','PRF1','FOXP3','IL2RA','CTLA4','IKZF2','MKI67','TOP2A']),
 'CD8_T':(['CD8 Naive','CD8 TCM','CD8 TEM','CD8 Proliferating'],
          ['TCF7','SELL','CCR7','IL7R','GZMK','NKG7','GZMB','PRF1','MKI67','TOP2A']),
 'B':(['B naive','B intermediate','B memory','Plasmablast'],
      ['IGHD','TCL1A','CD24','CD27','TNFRSF13B','CXCR5','MZB1','XBP1','JCHAIN']),
 'NK':(['NK','NK_CD56bright','NK Proliferating'],
       ['KLRD1','FCGR3A','NCAM1','MKI67','TOP2A']),
 'Monocyte':(['CD14 Mono','CD16 Mono'],
             ['CD14','S100A8','S100A9','LST1','FCGR3A','MS4A7'])}
markers=list(dict.fromkeys(g for _,v in groups.values() for g in v))
training=set(pd.read_csv(stage/'genes.tsv',sep='\t').gene.astype(str))
ref=pd.read_csv(stage/'reference_metadata.tsv.gz',sep='\t',usecols=['row_index','donor_id','label'],dtype={'donor_id':str})
query=pd.read_csv(out/'complete_per_cell_singleR_fine_v2.tsv.gz',sep='\t',
                  usecols=['row_index','donor_id','singleR_fine_label'],dtype={'donor_id':str})
query=query.rename(columns={'singleR_fine_label':'label'})
labels=list(dict.fromkeys(x for names,_ in groups.values() for x in names))

def chosen(meta):
    res={}
    for lab in labels:
        x=meta.loc[meta.label.eq(lab),['row_index','donor_id']]
        x=x.groupby('donor_id',sort=False,group_keys=False).head(5)
        if len(x)>1000: x=x.sample(n=1000,random_state=20261112)
        res[lab]=np.sort(x.row_index.to_numpy(dtype=np.int64))
    return res

def summarize(source,meta,use_raw,cohort):
    a=ad.read_h5ad(source,backed='r')
    sym=pd.Index((a.raw.var.gene_symbols if use_raw else a.var.feature_name).astype(str))
    first=~sym.duplicated(keep='first')
    loc=pd.Series(np.flatnonzero(first),index=sym[first])
    assert set(markers).issubset(set(loc.index))
    cols=loc.loc[markers].to_numpy()
    data=[]
    for lab,rows in chosen(meta).items():
        sums=np.zeros(len(markers)); detect=np.zeros(len(markers)); n=0
        for start in range(0,len(rows),250):
            selected=rows[start:start+250]
            x=(a.raw.X if use_raw else a.X)[selected,:].tocsr()
            lib=np.asarray(x.sum(axis=1)).ravel()
            y=x[:,cols].multiply((10000/np.maximum(lib,1))[:,None]).tocsr()
            detect+=np.asarray((y>0).sum(axis=0)).ravel()
            y.data=np.log1p(y.data)
            sums+=np.asarray(y.sum(axis=0)).ravel()
            n+=len(selected)
        for k,g in enumerate(markers):
            data.append({'cohort':cohort,'label':lab,'gene':g,'sampled_cells':n,
                         'mean_logcp10k':sums[k]/n,'pct_expressing':detect[k]/n*100,
                         'used_in_SingleR':g in training})
        print(cohort,lab,n,flush=True)
    a.file.close()
    return pd.DataFrame(data)

data=pd.concat([summarize(onek,ref,False,'OneK1K'),
                summarize(allen,query,True,'Allen')],ignore_index=True)
p=out/'canonical_marker_expression_by_subtype.tsv'
assert not p.exists()
data.to_csv(p,sep='\t',index=False)

for lin,(names,gs) in groups.items():
    fig,ax=plt.subplots(1,2,figsize=(max(11,len(names)*2.2),max(5,len(gs)*0.47+2)),
                       sharey=True,layout='constrained')
    for k,cohort in enumerate(['OneK1K','Allen']):
        x=data.loc[data.cohort.eq(cohort)&data.label.isin(names)&data.gene.isin(gs)].copy()
        x['ix']=pd.Categorical(x.label,categories=names,ordered=True).codes
        x['iy']=pd.Categorical(x.gene,categories=gs[::-1],ordered=True).codes
        # Mean-centered by gene within this lineage and cohort; color shows subtype enrichment.
        x['relative_z']=x.groupby('gene').mean_logcp10k.transform(
            lambda v:(v-v.mean())/max(v.std(ddof=0),0.05))
        scat=ax[k].scatter(x.ix,x.iy,s=12+x.pct_expressing*4,
                           c=x.relative_z,cmap='RdBu_r',vmin=-1.8,vmax=1.8,
                           edgecolors='#555555',linewidths=0.2)
        ax[k].set_xticks(range(len(names)),names,rotation=55,ha='right')
        ax[k].set_yticks(range(len(gs)),gs[::-1])
        ax[k].set_xlim(-0.6,len(names)-0.4);ax[k].set_ylim(-0.7,len(gs)-0.3)
        ax[k].grid(alpha=0.15);ax[k].set_axisbelow(True)
        ax[k].set_title(cohort,fontsize=15)
    ax[0].set_ylabel('Marker gene  (* = not used for SingleR)')
    ax[0].set_yticklabels([g+('*' if g not in training else '') for g in gs[::-1]])
    fig.colorbar(scat,ax=ax,shrink=0.65,label='Relative expression within lineage (z)')
    fig.suptitle(f'{lin.replace("_"," ")} marker patterns: OneK1K vs mapped Allen',fontsize=17)
    fig.text(0.5,0.005,'Dot size = percentage of sampled cells expressing marker; color = within-cohort, within-lineage relative mean log1p(CP10K). Up to 1,000 cells per subtype per cohort.',ha='center',fontsize=8)
    path=out/f'marker_dotplot_{lin}.png'
    assert not path.exists()
    fig.savefig(path,dpi=190,bbox_inches='tight')
    plt.close(fig)

print('MARKER_DOTPLOTS_COMPLETE',flush=True)
