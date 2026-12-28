#!/usr/bin/env python3
"""Summarize continuous IAA fits and compare with frozen High-vs-Low muscat."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parent
OLD = Path('__WORK__/project/aging/revision_2026-11-30/02_analysis/global_globin_exclusion/all_tested_globins_excluded.tsv.gz')
STATE = Path('__WORK__/project/aging/revision_2026-11-29/02_analysis/nonstate_audit/state_gene_union.tsv')
HB = {'HBA1','HBA2','HBB','HBD','HBE1','HBG1','HBG2','HBM','HBQ1','HBZ'}
REPS = ['HLA-DRB1','HLA-C','CES1','GZMH','CD52','DSTN','B2M','SOX4','KLRK1','PLAAT2','ID2','LSP1','PRSS2']
RED, BLUE, PURPLE = '#d85c64', '#4d83bd', '#8170b2'

def main():
    cont = pd.read_csv(ROOT/'continuous_iaa_all_tested_results.tsv.gz', sep='\t')
    old = pd.read_csv(OLD, sep='\t')
    state = set(pd.read_csv(STATE, sep='\t')['gene_name'].dropna().astype(str))
    cont = cont.loc[~cont['gene_name'].isin(state|HB)].copy()
    old = old.loc[~old['gene_name'].isin(state|HB)].copy()
    cont['continuous_sig'] = cont.FDR_global < 0.05
    keys=['subtype','gene_id']
    m=cont.merge(old[keys+['logFC','FDR_global']],on=keys,how='inner',suffixes=('_cont','_hl'),validate='one_to_one')
    m['same_direction']=(np.sign(m.beta_IAA10)==np.sign(m.logFC_hl)) & (m.beta_IAA10!=0) & (m.logFC_hl!=0)
    m['continuous_sig']=m.FDR_global_cont<0.05
    m['highlow_sig']=m.FDR_global_hl<0.05
    m.to_csv(ROOT/'continuous_vs_highlow_matched_gene_subtype.tsv.gz',sep='\t',index=False,compression='gzip')
    shared=cont[cont.continuous_sig].groupby('gene_name').agg(n_subtypes=('subtype','nunique'),subtypes=('subtype',lambda x:'; '.join(sorted(set(x)))),directions=('direction',lambda x:'; '.join(sorted(set(x))))).reset_index()
    shared=shared[shared.n_subtypes>=2].sort_values(['n_subtypes','gene_name'],ascending=[False,True])
    shared.to_csv(ROOT/'continuous_nonstate_shared_genes.tsv',sep='\t',index=False)
    rep=cont[cont.gene_name.isin(REPS)].copy()
    rep.to_csv(ROOT/'continuous_13_representative_genes.tsv',sep='\t',index=False)
    ct=pd.crosstab(m.highlow_sig,m.continuous_sig).reindex(index=[False,True],columns=[False,True],fill_value=0)
    metrics={
      'matched_nonstate_gene_subtype_pairs':len(m),
      'direction_agreement_all_matched_n':int(m.same_direction.sum()),
      'direction_agreement_all_matched_fraction':float(m.same_direction.mean()) if len(m) else np.nan,
      'direction_agreement_both_significant_n':int(m.loc[m.continuous_sig & m.highlow_sig,'same_direction'].sum()),
      'both_significant_pairs':int((m.continuous_sig & m.highlow_sig).sum()),
      'highlow_only_significant_pairs':int((m.highlow_sig & ~m.continuous_sig).sum()),
      'continuous_only_significant_pairs':int((m.continuous_sig & ~m.highlow_sig).sum()),
      'neither_significant_pairs':int((~m.continuous_sig & ~m.highlow_sig).sum()),
      'continuous_global_fdr_hits_nonstate_pairs':int(cont.continuous_sig.sum()),
      'shared_nonstate_genes_in_2plus_subtypes':len(shared),
      'shared_gene_subtype_pairs':int(cont.loc[cont.continuous_sig,'gene_name'].isin(shared.gene_name).sum()),
    }
    pd.DataFrame([metrics]).to_csv(ROOT/'continuous_vs_highlow_metrics.tsv',sep='\t',index=False)
    ct.to_csv(ROOT/'continuous_vs_highlow_significance_crosstab.tsv',sep='\t')
    # Compact bubble charts: significant gene-subtype pairs only; sign=color, |beta|=area.
    def bubble(data, genes, filename, label):
        sts=list(pd.read_csv(ROOT/'edgeR_QL_subtype_qc.tsv',sep='\t').subtype)
        if label=='all shared genes': genes=list(shared.gene_name)
        dd=data[data.gene_name.isin(genes) & data.continuous_sig].copy()
        if not genes: return
        gorder=genes[::-1]
        fig_h=max(4.0,0.30*len(genes)+1.5)
        fig,ax=plt.subplots(figsize=(max(7,0.70*len(sts)+3),fig_h), constrained_layout=True)
        ax.set_facecolor('#fbfbfc')
        for y in range(len(genes)):
            ax.axhline(y,color='#e7e9ec',lw=.8,zorder=0)
        for x in range(len(sts)):
            ax.axvline(x,color='#f0f1f3',lw=.7,zorder=0)
        yy={g:i for i,g in enumerate(gorder)}; xx={s:i for i,s in enumerate(sts)}
        for _,r in dd.iterrows():
            if r.subtype not in xx: continue
            col=RED if r.beta_IAA10>0 else BLUE
            size=35+min(abs(r.beta_IAA10),1.5)*190
            ax.scatter(xx[r.subtype],yy[r.gene_name],s=size,c=col,edgecolors='white',linewidths=.6,zorder=2)
        ax.set_xticks(range(len(sts)),sts,rotation=45,ha='left',rotation_mode='anchor',fontsize=9)
        ax.xaxis.tick_top(); ax.tick_params(axis='x',pad=8,length=0)
        ax.set_yticks(range(len(gorder)),gorder,fontsize=9)
        ax.tick_params(axis='y',length=0)
        ax.set_xlim(-.5,len(sts)-.5); ax.set_ylim(-.5,len(genes)-.5)
        for side in ['top','right','bottom','left']: ax.spines[side].set_visible(False)
        direction_handles = [
            ax.scatter([],[],s=100,c=RED,label='Positive beta: higher as IAA increases'),
            ax.scatter([],[],s=100,c=BLUE,label='Negative beta: lower as IAA increases'),
        ]
        direction_legend = ax.legend(handles=direction_handles,loc='lower center',
                                     bbox_to_anchor=(.5,-.08),ncol=2,frameon=False,fontsize=9)
        ax.add_artist(direction_legend)
        size_values = [0.1, 0.5, 1.0]
        size_handles = [ax.scatter([],[],s=35+v*190,facecolors='none',edgecolors='#58616b',
                                   linewidths=.9,label=f'{v:.1f}') for v in size_values]
        ax.legend(handles=size_handles,title='|beta per 10 IAA units|',loc='lower center',
                  bbox_to_anchor=(.5,-.17),ncol=3,frameon=False,fontsize=8,title_fontsize=8,
                  handletextpad=.8,columnspacing=1.5)
        fig.savefig(ROOT/filename,dpi=300,bbox_inches='tight'); fig.savefig(ROOT/filename.replace('.png','.pdf'),bbox_inches='tight')
        plt.close(fig)
    bubble(cont,REPS,'continuous_13_representative_bubble.png','13 representative genes')
    bubble(cont,list(shared.gene_name),'continuous_all_shared_genes_bubble.png','all shared genes')
    print(metrics)
    print('All shared genes:',len(shared),'representative genes with tested pairs:',rep.gene_name.nunique())

if __name__=='__main__': main()
