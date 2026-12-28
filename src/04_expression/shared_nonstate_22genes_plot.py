import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

parser = argparse.ArgumentParser(description="Shared DEGs in Figure 5B or Figure S4A")
parser.add_argument("--panel", choices=["5B", "S4A"], default="S4A")
main_panel = parser.parse_args().panel == "5B"
aging = Path('__WORK__') / 'project/aging'
SOURCE = aging / 'supplementary_data/S_IAA_MOLECULAR/IAA_TRANSCRIPTOME_D_nonstate_DEG_and_shared_gene_annotations.tsv'
if not SOURCE.exists():
    SOURCE = aging / 'revision_2026-11-30/02_analysis/global_globin_exclusion/strict_nonstate_global_fdr_hits.tsv'

OUT = Path(__file__).resolve().parent
SUBTYPES = ['CD4 Naive', 'CD4 TCM', 'CD4 TEM', 'Treg', 'CD8 Naive', 'CD8 TEM', 'NK', 'B naive']
SECTIONS = [
    ('Concordant high', ['HLA-DRB1','HLA-C','CES1','CD52','GZMH','DSTN','B2M','HLA-DRB5','CST7','ENSG00000271204','ARID5B'], '#D65D62', '#FDF8F8'),
    ('Concordant low', ['SOX4','KLRK1','PLAAT2','CD8B','CD8A','LINC02446','LDHB','RPS24'], '#4F82BD', '#F7F9FC'),
    ('Discordant', ['ID2','LSP1','PRSS2'], '#8170AE', '#FAF9FC'),
]
GENES = [g for _, gs, _, _ in SECTIONS for g in gs]
df = pd.read_csv(SOURCE, sep='\t')
df = df[df.gene_name.isin(GENES) & df.subtype.isin(SUBTYPES)].copy()
assert df.gene_name.nunique() == 22
assert len(df) == 48
assert not df.duplicated(['gene_name', 'subtype']).any()
assert (df.FDR_global < 0.05).all()
for label, genes, _, _ in SECTIONS[:2]:
    sign = 1 if label == 'Concordant high' else -1
    assert (df[df.gene_name.isin(genes)].logFC * sign > 0).all()
for gene in SECTIONS[2][1]:
    vals = df[df.gene_name.eq(gene)].logFC
    assert vals.min() < 0 < vals.max()

if main_panel:
    if 'shown_in_Fig5B' not in df:
        parser.error("Stage the S7D workbook data with tools/workspace.py --tables for Figure 5B.")
    selected = df.shown_in_Fig5B.astype(str).str.lower().eq('true')
    df = df.loc[selected].copy()
    # Keep the ordering of the main figure within each direction class.
    order = ['HLA-DRB1', 'HLA-C', 'CES1', 'GZMH', 'CD52', 'DSTN', 'B2M',
             'SOX4', 'KLRK1', 'PLAAT2', 'ID2', 'LSP1', 'PRSS2']
    assert set(df.gene_name) == set(order)
    assert df.groupby('gene_id').size().eq(df.groupby('gene_id').shared_subtype_count.first()).all()
    SECTIONS = [(label, [g for g in order if g in genes], color, bg)
                for label, genes, color, bg in SECTIONS]
    GENES = order

plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
fig = plt.figure(figsize=(9.2, 6.8 if main_panel else 10.8), facecolor='white')
ax = fig.add_axes([0.265, 0.205, 0.705, 0.68])
ax.set_xlim(-0.5, len(SUBTYPES)-0.5)
ax.set_ylim(len(GENES)-0.5, -0.5)
ax.set_xticks(range(len(SUBTYPES)), SUBTYPES, rotation=54, ha='left', va='bottom', fontsize=12.2)
ax.xaxis.tick_top()
ax.tick_params(axis='x', length=0, pad=8)
display_genes = ['ENSG…71204' if g == 'ENSG00000271204' else g for g in GENES]
ax.set_yticks(range(len(GENES)), display_genes, fontsize=12.3, fontstyle='italic')
ax.tick_params(axis='y', length=0, pad=7)
for spine in ax.spines.values(): spine.set_visible(False)

start = 0
for label, genes, color, bg in SECTIONS:
    end = start + len(genes)
    ax.axhspan(start-0.5, end-0.5, color=bg, zorder=0)
    ax.add_patch(Rectangle((-0.215, start-0.44), 0.013, end-start-0.12,
                           transform=ax.get_yaxis_transform(), clip_on=False,
                           facecolor=color, edgecolor='none'))
    ax.text(-0.185, (start+end-1)/2, label, transform=ax.get_yaxis_transform(),
            rotation=90, ha='center', va='center', fontsize=8.7 if main_panel else 11.8,
            fontweight='bold', color=color, clip_on=False)
    if end < len(GENES):
        ax.axhline(end-0.5, color='#B8B8B8', lw=1.1, ls=(0,(4,3)), zorder=1)
    start = end
for yi in range(len(GENES)+1):
    ax.axhline(yi-0.5, color='#E9EAEC', lw=0.75, zorder=1)

lookup = {(r.gene_name,r.subtype):float(r.logFC) for r in df.itertuples(index=False)}
for yi,gene in enumerate(GENES):
    for xi,subtype in enumerate(SUBTYPES):
        value = lookup.get((gene,subtype))
        if value is not None:
            ax.scatter(xi,yi-0.08,s=32+360*abs(value),
                       color='#D65D62' if value>0 else '#4F82BD',
                       edgecolors='white',linewidths=0.65,zorder=3)

leg = fig.add_axes([0.34,0.085,0.44,0.07])
leg.set_xlim(0,4.1); leg.set_ylim(0,1); leg.axis('off')
leg.text(0,0.58,'|log₂FC|',fontsize=11,ha='left',va='center')
for x,v in [(1.15,0.1),(1.85,0.5),(2.55,1.0),(3.35,1.5 if main_panel else 1.7)]:
    leg.scatter(x,0.62,s=32+360*v,facecolors='none',edgecolors='#27313A',linewidths=1)
    leg.text(x,0.03,f'{v:.1f}',ha='center',va='center',fontsize=9.5)
fig.text(0.32,0.045,'●  Higher in High IAA',color='#D65D62',fontsize=10.5,ha='center')
fig.text(0.67,0.045,'●  Higher in Low IAA',color='#4F82BD',fontsize=10.5,ha='center')

stem = OUT / ('Fig5B' if main_panel else 'strict_nonstate_shared_genes_22')
for ext in ('png','pdf','svg'):
    fig.savefig(stem.with_suffix('.'+ext),dpi=350,facecolor='white',bbox_inches='tight')
plt.close(fig)
print(f'Created {stem}: {len(GENES)} shared genes, {len(df)} significant gene-subtype pairs')
