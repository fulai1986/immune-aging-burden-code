#!/usr/bin/env python3
"""Compact publication-style OneK1K vs mapped Allen canonical marker overview."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

root = Path('__WORK__/project/aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12')
out = Path(__file__).resolve().parent
out.mkdir(exist_ok=True)
data = pd.read_table('__WORK__/project/aging/supplementary_data/S_ALLEN_VALIDATION/A_marker_expression.tsv')

panels = {
    'CD4 T': {
        'subtypes': ['CD4 Naive','CD4 TCM','CD4 TEM','CD4 CTL','CD4 Proliferating','Treg'],
        'genes': ['TCF7','SELL','CCR7','IL7R','GZMK','GZMB','PRF1','NKG7','MKI67','TOP2A','FOXP3','IL2RA','CTLA4','IKZF2']},
    'CD8 T': {
        'subtypes': ['CD8 Naive','CD8 TCM','CD8 TEM','CD8 Proliferating'],
        'genes': ['TCF7','SELL','CCR7','IL7R','NKG7','GZMB','PRF1','MKI67','TOP2A']},
    'B lineage': {
        'subtypes': ['B naive','B intermediate','B memory','Plasmablast'],
        'genes': ['IGHD','TCL1A','CD24','TNFRSF13B','CD27','MZB1','XBP1','JCHAIN']},
    'NK': {
        'subtypes': ['NK','NK_CD56bright','NK Proliferating'],
        'genes': ['KLRD1','FCGR3A','NCAM1','MKI67','TOP2A']},
    'Monocytes': {
        'subtypes': ['CD14 Mono','CD16 Mono'],
        'genes': ['CD14','S100A8','S100A9','FCGR3A','MS4A7','LST1']},
}
cohorts = ['OneK1K','Allen']
cohort_colors = {'OneK1K':'#2878B5','Allen':'#D55E00'}
markers_used = data.groupby('gene').used_in_SingleR.first().astype(bool).to_dict()

plt.rcParams.update({
    'font.family':'Arial', 'font.size':16, 'font.weight':'bold',
    'axes.labelweight':'bold', 'axes.titleweight':'bold',
    'xtick.labelsize':15, 'ytick.labelsize':16,
    'pdf.fonttype':42, 'ps.fonttype':42,
})
fig = plt.figure(figsize=(18, 15), facecolor='white')
gs = fig.add_gridspec(3, 2, left=0.08, right=0.98, top=0.94, bottom=0.12,
                      wspace=0.34, hspace=0.50, height_ratios=[1.15,0.95,0.8])
positions = {'CD4 T':(0,0), 'CD8 T':(0,1), 'B lineage':(1,0), 'NK':(1,1), 'Monocytes':(2,0)}

for lineage, spec in panels.items():
    row,col = positions[lineage]
    ax = fig.add_subplot(gs[row,col])
    subtypes, genes = spec['subtypes'], spec['genes']
    xloc = np.arange(len(subtypes))
    # Within each cohort and marker, standardize mean expression across the displayed mapped subtypes.
    z_by = {}
    for cohort in cohorts:
        dat = data[(data.cohort==cohort)&data.label.isin(subtypes)&data.gene.isin(genes)]
        means = dat.pivot(index='gene',columns='label',values='mean_logcp10k').reindex(index=genes,columns=subtypes)
        mu = means.mean(axis=1)
        sd = means.std(axis=1).replace(0,np.nan).fillna(1)
        z_by[cohort] = means.sub(mu,axis=0).div(sd,axis=0).clip(-2,2)
    for yi,gene in enumerate(genes):
        for cohort, offset, marker in [('OneK1K',-0.16,'o'),('Allen',0.16,'D')]:
            for xi,subtype in enumerate(subtypes):
                rec = data[(data.cohort==cohort)&(data.label==subtype)&(data.gene==gene)]
                if rec.empty: continue
                pct = float(rec.pct_expressing.iloc[0])
                z = float(z_by[cohort].loc[gene,subtype])
                size = 24 + 2.1*pct
                ax.scatter(xi+offset, yi, s=size, c=[z], cmap='RdBu_r', vmin=-2, vmax=2,
                           marker=marker, edgecolors=cohort_colors[cohort], linewidths=1.15,
                           zorder=3, alpha=0.95)
    # grid and labels
    ax.set_xlim(-0.52,len(subtypes)-0.48)
    ax.set_ylim(len(genes)-0.5,-0.5)
    ax.set_xticks(xloc, [s.replace(' Proliferating',' Prolif.').replace('_',' ') for s in subtypes], rotation=28,ha='right')
    ax.set_yticks(np.arange(len(genes)),genes)
    ax.set_title(lineage, loc='left', fontsize=21, pad=12, color='#243746')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#E6EAEE', linewidth=0.8)
    ax.set_xticks(np.arange(-.5,len(subtypes),1),minor=True)
    ax.grid(which='minor',axis='x',color='#F0F2F4',linewidth=0.6)
    ax.tick_params(axis='both',length=0,pad=5)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_facecolor('white')

# Reserved bottom-right panel for shared keys and concise interpretation.
axkey = fig.add_subplot(gs[2,1]); axkey.axis('off')
axkey.text(0.00,0.92,'Cohort',fontsize=18,fontweight='bold',color='#243746',transform=axkey.transAxes)
handles=[Line2D([0],[0],marker='o',linestyle='None',markerfacecolor='white',markeredgecolor=cohort_colors['OneK1K'],markersize=9,label='OneK1K'),
         Line2D([0],[0],marker='D',linestyle='None',markerfacecolor='white',markeredgecolor=cohort_colors['Allen'],markersize=8,label='Mapped Allen')]
leg=axkey.legend(handles=handles,loc='upper left',bbox_to_anchor=(0,0.84),frameon=False,ncol=2,fontsize=16,handletextpad=0.5,columnspacing=1.4)
axkey.add_artist(leg)
axkey.text(0.00,0.59,'Dot size',fontsize=18,fontweight='bold',color='#243746',transform=axkey.transAxes)
for pct,x in [(10,0.08),(50,0.23),(90,0.42)]:
    axkey.scatter([x],[0.48],s=24+2.1*pct,color='#7C8791',transform=axkey.transAxes,clip_on=False)
    axkey.text(x+0.055,0.48,f'{pct}%',va='center',fontsize=15,transform=axkey.transAxes,color='#243746')

# Shared expression z-score color scale; shown in the otherwise empty lower-right key panel.
sm=plt.cm.ScalarMappable(cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-2,vcenter=0,vmax=2)); sm.set_array([])
cax=fig.add_axes([0.60,0.16,0.32,0.018])
cb=fig.colorbar(sm,cax=cax,orientation='horizontal',ticks=[-2,-1,0,1,2])
cb.set_label('Relative expression\n(within-cohort gene-wise z score)',fontsize=15,fontweight='bold',labelpad=5)
cb.ax.tick_params(labelsize=14,length=0)

png=out/'canonical_marker_comparison_Allen_OneK1K.png'
pdf=out/'canonical_marker_comparison_Allen_OneK1K.pdf'
svg=out/'canonical_marker_comparison_Allen_OneK1K.svg'
fig.savefig(png,dpi=300,bbox_inches='tight',facecolor='white')
fig.savefig(pdf,bbox_inches='tight',facecolor='white')
fig.savefig(svg,bbox_inches='tight',facecolor='white')
plt.close(fig)
print(png)
print(pdf)
print(svg)
