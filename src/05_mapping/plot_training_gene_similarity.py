from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec

ROOT = Path('__WORK__/project')
SOURCE = ROOT / 'aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/onek_allen_specificity_cross_2k.tsv'
OUT = ROOT / 'aging/revision_2026-12-03/03_figures/Allen_OneK1K_training_gene_similarity'
OUT.mkdir(parents=True, exist_ok=True)

# Only compare subtypes within the same lineage; cross-lineage entries remain blank.
lineage_order = ['CD4 T', 'CD8 T', 'B', 'NK', 'Monocyte']
d = pd.read_csv(SOURCE, sep='\t')
assert len(d) == 81 and d['spearman_specificity'].notna().all()
d.to_csv(ROOT / 'aging/revision_2026-12-03/02_analysis/allen_onek1k_training_gene_similarity/plot_data_81_correlations.tsv', sep='\t', index=False)
labels = {lin: list(dict.fromkeys(d.loc[d.lineage.eq(lin), 'allen_label'])) for lin in lineage_order}
all_labels = [(lin, label) for lin in lineage_order for label in labels[lin]]
n = len(all_labels)
mat = np.full((n, n), np.nan)
lookup = {item: i for i, item in enumerate(all_labels)}
for r in d.itertuples(index=False):
    i = lookup[(r.lineage, r.allen_label)]
    j = lookup[(r.lineage, r.onek_label)]
    mat[i, j] = r.spearman_specificity
assert n == 19 and np.isfinite(mat).sum() == 81

pretty = {
    'CD4 Naive':'CD4 Naive', 'CD4 TCM':'CD4 TCM', 'CD4 TEM':'CD4 TEM',
    'CD4 CTL':'CD4 CTL', 'CD4 Proliferating':'CD4 Prolif.', 'Treg':'Treg',
    'CD8 Naive':'CD8 Naive', 'CD8 TCM':'CD8 TCM', 'CD8 TEM':'CD8 TEM',
    'CD8 Proliferating':'CD8 Prolif.', 'B naive':'B naive',
    'B intermediate':'B intermediate', 'B memory':'B memory',
    'Plasmablast':'Plasmablast', 'NK':'NK', 'NK_CD56bright':'NK CD56bright',
    'NK Proliferating':'NK Prolif.', 'CD14 Mono':'CD14 Mono', 'CD16 Mono':'CD16 Mono'
}
short = {'CD4 Naive':'Naive','CD4 TCM':'TCM','CD4 TEM':'TEM','CD4 CTL':'CTL','CD4 Proliferating':'Prolif.','Treg':'Treg',
         'CD8 Naive':'Naive','CD8 TCM':'TCM','CD8 TEM':'TEM','CD8 Proliferating':'Prolif.','B naive':'Naive','B intermediate':'Intermediate',
         'B memory':'Memory','Plasmablast':'Plasmablast','NK':'NK','NK_CD56bright':'CD56bright','NK Proliferating':'Prolif.',
         'CD14 Mono':'CD14 Mono','CD16 Mono':'CD16 Mono'}
fig = plt.figure(figsize=(17, 10.5), constrained_layout=False)
gs = GridSpec(2, 3, figure=fig, left=.055, right=.985, bottom=.12, top=.93,
              wspace=.34, hspace=.48, width_ratios=[1.55, 1.25, 1.15])
cmap = plt.get_cmap('RdBu_r').copy()  # positive/high = red; negative/low = blue
norm = TwoSlopeNorm(vmin=-0.85, vcenter=0, vmax=0.85)
panel_axes = {}
panel_positions = {'CD4 T':(0,0), 'CD8 T':(0,1), 'B':(0,2), 'NK':(1,0), 'Monocyte':(1,1)}

for lin in lineage_order:
    subset = labels[lin]
    idxs = [lookup[(lin, label)] for label in subset]
    submat = mat[np.ix_(idxs, idxs)]
    row, col = panel_positions[lin]
    ax = fig.add_subplot(gs[row, col])
    panel_axes[lin] = ax
    im = ax.imshow(submat, cmap=cmap, norm=norm, aspect='equal', interpolation='none')
    ax.set_title(lin, fontsize=18, fontweight='bold', color='#263746', pad=17)
    ticklabels = [short[label] for label in subset]
    ax.set_xticks(range(len(subset)), ticklabels, rotation=45, ha='left',
                  rotation_mode='anchor', fontsize=12)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(subset)), ticklabels, fontsize=12)
    ax.tick_params(length=0, pad=7)
    ax.set_xlim(-.5, len(subset)-.5)
    ax.set_ylim(len(subset)-.5, -.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, label in enumerate(subset):
        for j, _ in enumerate(subset):
            value = submat[i, j]
            color = 'white' if abs(value) >= .43 else '#17212B'
            ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                    fontsize=11 if len(subset) <= 4 else 10, color=color,
                    fontweight='bold' if i == j else 'normal', zorder=5)
        ax.add_patch(Rectangle((i-.48, i-.48), .96, .96, fill=False,
                               edgecolor='#E3A52D', linewidth=2.2, zorder=6))

# Compact key occupies the final lower-right panel; explanatory footnotes are omitted.
key_ax = fig.add_subplot(gs[1, 2])
key_ax.axis('off')
key_ax.text(.02, .83, 'Spearman ρ', transform=key_ax.transAxes,
            ha='left', va='center', fontsize=14, fontweight='bold', color='#263746')
cax = key_ax.inset_axes([.02, .56, .93, .09])
cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-.8, -.4, 0, .4, .8])
cb.ax.tick_params(labelsize=11, length=4, pad=5)
key_ax.add_patch(Rectangle((.02, .31), .11, .11, transform=key_ax.transAxes,
                           fill=False, edgecolor='#E3A52D', linewidth=2.2, clip_on=False))
key_ax.text(.18, .365, 'Same-name L2 match', transform=key_ax.transAxes,
            ha='left', va='center', fontsize=12, color='#263746')

for ext in ['png', 'pdf', 'svg']:
    fig.savefig(OUT / f'allen_onek1k_training_gene_similarity.{ext}', dpi=400,
                bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'Wrote training-gene figure from {SOURCE}; n={n} subtypes, {np.isfinite(mat).sum()} within-lineage correlations.')
