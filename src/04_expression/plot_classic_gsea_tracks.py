from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

PROJECT = Path('__WORK__/project')
BASE = PROJECT / 'aging/revision_2026-11-30'
DE_FILE = Path('__WORK__/onek/results/muscat_xgboost_iaa_high_vs_low/step03_muscat_all_de_results.tsv.gz')
STATE_FILE = PROJECT / 'aging/revision_2026-11-29/02_analysis/nonstate_audit/state_gene_union.tsv'
GMT_FILE = Path('__WORK__/onek/results/muscat_state_vs_composition/step04_cd4_naive_hallmark/MSigDB_Hallmark_2020.enrichr.gmt')
GSEA_FILE = BASE / '02_analysis/global_globin_exclusion/hallmark_gsea_all_results.tsv'
OUT = Path(__file__).resolve().parent

# Reuse the frozen full-rank OneK1K differential-expression results and the
# corresponding saved fgsea results; this script does not rerun differential testing or GSEA.
de = pd.read_csv(DE_FILE, sep='\t')
state = set(pd.read_csv(STATE_FILE, sep='\t')['gene_name'].dropna().astype(str))
excluded = state | {'HBA1', 'HBA2', 'HBB', 'HBD', 'HBG2', 'HBM', 'HBQ1'}
gmt = {}
for line in GMT_FILE.read_text().splitlines():
    fields = line.split('\t')
    gmt[fields[0]] = set(fields[2:])
results = pd.read_csv(GSEA_FILE, sep='\t')

panels = [
    {'subtype': 'CD14 Mono', 'pathway': 'Interferon Gamma Response',
     'title': 'IFN-γ response · CD14 Mono', 'color': '#C94F58'},
    {'subtype': 'CD16 Mono', 'pathway': 'TNF-alpha Signaling via NF-kB',
     'title': 'TNF-α / NF-κB · CD16 Mono', 'color': '#E47B43'},
]
selected_effects = []
for spec in panels:
    result_row = results[(results['subtype'] == spec['subtype']) &
                         (results['pathway'] == spec['pathway'])].iloc[0]
    selected = str(result_row['leadingEdge']).split(';')[:10]
    vals = de[(de['subtype'] == spec['subtype']) & de['gene_name'].isin(selected) &
              ~de['gene_name'].isin(excluded)]['logFC'].dropna().tolist()
    selected_effects.extend(vals)
shared_gene_xlim = (min(-0.08, min(selected_effects) - 0.12),
                    max(selected_effects) + 0.12)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.labelsize': 14, 'axes.titlesize': 17,
    'xtick.labelsize': 11, 'ytick.labelsize': 12,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})
fig = plt.figure(figsize=(15, 9.0), constrained_layout=False)
outer = GridSpec(1, 2, figure=fig, wspace=0.22, left=0.075, right=0.985,
                 top=0.88, bottom=0.12)
qc = []

for j, spec in enumerate(panels):
    z = de[(de['subtype'] == spec['subtype']) & de['gene_name'].notna() &
           ~de['gene_name'].astype(str).isin(excluded)].copy()
    # Match the established rank universe exactly: absolute-effect tie ordering,
    # one row per gene symbol, then descending signed logFC.
    z = (z.sort_values('logFC', key=lambda s: s.abs(), ascending=False)
          .drop_duplicates('gene_name')
          .sort_values('logFC', ascending=False).reset_index(drop=True))
    pathway_genes = gmt[spec['pathway']]
    hits = z['gene_name'].isin(pathway_genes).to_numpy()
    row = results[(results['subtype'] == spec['subtype']) &
                  (results['pathway'] == spec['pathway'])].iloc[0]
    leading = set(str(row['leadingEdge']).split(';'))
    lead_hits = z['gene_name'].isin(leading).to_numpy()
    if hits.sum() == 0 or not np.all(lead_hits <= hits):
        raise ValueError(f'Invalid hit/leading-edge mapping for {spec["subtype"]}')

    logfc = z['logFC'].to_numpy(dtype=float)
    weights = np.abs(logfc)
    # Weighted running-sum statistic used by the saved fgsea run.
    increments = np.where(hits, weights / weights[hits].sum(), -1.0 / (len(z) - hits.sum()))
    running = np.cumsum(increments)
    peak = int(np.argmax(running))
    if not np.isclose(running.max(), row['ES'], atol=1e-7):
        raise AssertionError(f'Reconstructed ES differs from saved ES: {spec["subtype"]}: {running.max()} vs {row["ES"]}')

    gs = outer[j].subgridspec(2, 1, height_ratios=[1.08, 0.92], hspace=0.42)
    ax_es = fig.add_subplot(gs[0])
    ax_gene = fig.add_subplot(gs[1])
    x = np.arange(1, len(z) + 1)

    ax_es.plot(x, running, color=spec['color'], lw=2.2, solid_capstyle='round')
    ax_es.fill_between(x, 0, running, where=(running >= 0), color=spec['color'], alpha=0.09, linewidth=0)
    ax_es.axhline(0, color='#687681', lw=0.8, ls=(0, (3, 3)))
    ax_es.set_ylabel('Enrichment score')
    ax_es.text(0.985, 0.96,
               f'NES = {row["NES"]:.2f}\nFDR = {row["padj_all_subtypes"]:.1e}',
               transform=ax_es.transAxes, ha='right', va='top', fontsize=12,
               weight='semibold', color='#26343F',
               bbox={'boxstyle': 'round,pad=0.36', 'facecolor': 'white', 'edgecolor': '#747B80', 'lw': 0.9})
    ax_es.set_xlim(1, len(z))
    ax_es.set_ylim(min(-0.12, float(running.min()) - 0.02), float(running.max()) * 1.18)
    barcode_y = min(-0.075, float(running.min()) - 0.005)
    ax_es.vlines(x[hits], barcode_y, barcode_y + 0.075, color='#33383D', linewidth=0.55, alpha=0.95)
    ax_es.set_xlabel('Ranked genes')
    ax_es.spines[['top', 'right']].set_visible(False)
    ax_es.tick_params(axis='both', labelsize=11)

    # Plot observed gene-level log2 fold changes for the ten leading-edge genes.
    top_leading = str(row['leadingEdge']).split(';')[:10]
    gene_df = z.set_index('gene_name').loc[top_leading].reset_index()[['gene_name', 'logFC']]
    gene_df = gene_df.sort_values('logFC', ascending=False).reset_index(drop=True)
    yy = np.arange(len(gene_df))[::-1]
    ax_gene.hlines(yy, 0, gene_df['logFC'], color=spec['color'], linewidth=1.8, alpha=0.9)
    ax_gene.scatter(gene_df['logFC'], yy, s=78, color=spec['color'], edgecolor='white', linewidth=0.8, zorder=3)
    ax_gene.axvline(0, color='#70777D', lw=1.0, ls=(0, (3, 3)))
    ax_gene.set_yticks(yy, gene_df['gene_name'])
    ax_gene.set_xlabel('log₂FC (High IAA vs Low IAA)')
    ax_gene.set_xlim(*shared_gene_xlim)
    ax_gene.set_ylim(-0.6, len(gene_df) - 0.4)
    ax_gene.grid(axis='x', color='#E7EAED', lw=0.75)
    ax_gene.set_axisbelow(True)
    ax_gene.spines[['top', 'right', 'left']].set_visible(False)
    ax_gene.tick_params(axis='y', length=0, labelsize=13)
    ax_gene.tick_params(axis='x', labelsize=11)
    ax_gene.text(0.5, 1.04, 'Leading-edge genes (10)', transform=ax_gene.transAxes,
                 ha='center', va='bottom', fontsize=14, weight='semibold', color='#26343F')

    pos = ax_es.get_position()
    title_y = pos.y1 + 0.018
    title_h = 0.043
    title_box = FancyBboxPatch((pos.x0, title_y), pos.width, title_h,
                               boxstyle='round,pad=0.008,rounding_size=0.012',
                               transform=fig.transFigure, linewidth=0,
                               facecolor=spec['color'], clip_on=False)
    fig.add_artist(title_box)
    panel_title = ('IFN-γ response (CD14 Mono)' if j == 0 else 'TNF-α / NF-κB (CD16 Mono)')
    fig.text(pos.x0 + pos.width / 2, title_y + title_h / 2, panel_title,
             ha='center', va='center', fontsize=17, weight='bold', color='white')

    qc.append({
        'subtype': spec['subtype'], 'pathway': spec['pathway'],
        'ranked_genes': len(z), 'pathway_hits_in_rank': int(hits.sum()),
        'leading_edge_hits': int(lead_hits.sum()), 'reconstructed_ES_max': float(running.max()),
        'reported_ES': float(row['ES']), 'NES': float(row['NES']), 'P': float(row['pval']),
        'cross_L2_FDR': float(row['padj_all_subtypes']),
        'leading_edge_peak_rank': peak + 1,
    })

fig.savefig(OUT / 'onek1k_monocyte_hallmark_classic_tracks.png', dpi=600, bbox_inches='tight', pad_inches=0.08)
fig.savefig(OUT / 'onek1k_monocyte_hallmark_classic_tracks.pdf', bbox_inches='tight', pad_inches=0.08)
fig.savefig(OUT / 'onek1k_monocyte_hallmark_classic_tracks.svg', bbox_inches='tight', pad_inches=0.08)
plt.close(fig)
pd.DataFrame(qc).to_csv(OUT / 'track_reconstruction_qc.tsv', sep='\t', index=False)
(OUT / 'README.md').write_text(
    '# Classic GSEA tracks\n\n'
    'Two OneK1K CD8 TEM Hallmark pathways redrawn to match the supplied reference: running enrichment score and hit barcode above; below, horizontal lollipop plots show observed log2 fold changes for the ten leading-edge genes. Statistics show NES and cross-L2 FDR.\n\n'
    'All ranked genes come from the established OneK1K muscat high-IAA vs low-IAA DE table after exclusion of the locked State-gene union and seven hemoglobin genes. Rankings are ordered by signed logFC, high-IAA-associated genes first. The ES curve is reconstructed from these ranks and asserted against the reported ES before plotting. P, NES, and cross-L2 FDR are reused from the saved Hallmark GSEA results; no DE or GSEA tests were rerun. FDR is BH adjusted across the 628 subtype-pathway tests.\n\n'
    'Inputs: `'+str(DE_FILE)+'`; `'+str(GSEA_FILE)+'`; `'+str(STATE_FILE)+'`; `'+str(GMT_FILE)+'`.\n'
)
print(pd.DataFrame(qc).to_string(index=False))
print(OUT)
