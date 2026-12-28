#!/usr/bin/env python3
"""Plot the provided OneK1K UMAP for 19 L2 immune subtypes plus Others."""

from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path('__WORK__/onek')
H5AD = Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
SEED = 20261115
MAX_PER_LABEL = 25000

GROUPS = {
    'CD4+ T': ['CD4 Naive', 'CD4 TCM', 'CD4 TEM', 'CD4 CTL', 'CD4 Proliferating', 'Treg'],
    'CD8+ T': ['CD8 Naive', 'CD8 TCM', 'CD8 TEM', 'CD8 Proliferating'],
    'NK': ['NK', 'NK_CD56bright', 'NK Proliferating'],
    'B lineage': ['B naive', 'B intermediate', 'B memory', 'Plasmablast'],
    'Monocytes': ['CD14 Mono', 'CD16 Mono'],
    'Others': ['cDC1', 'cDC2', 'pDC', 'ASDC', 'MAIT', 'gdT', 'dnT', 'ILC', 'HSPC', 'Platelet'],
}
ORDER = [x for xs in GROUPS.values() for x in xs]
DISPLAY = {
    'CD4 Naive': 'Naive', 'CD4 TCM': 'TCM', 'CD4 TEM': 'TEM',
    'CD4 CTL': 'CTL', 'CD4 Proliferating': 'CD4 Proliferating', 'Treg': 'Treg',
    'CD8 Naive': 'Naive', 'CD8 TCM': 'TCM', 'CD8 TEM': 'TEM',
    'CD8 Proliferating': 'CD8 Proliferating',
    'NK': 'NK', 'NK_CD56bright': 'CD56bright',
    'NK Proliferating': 'NK Proliferating',
    'B naive': 'Naive', 'B intermediate': 'Intermediate',
    'B memory': 'Memory', 'Plasmablast': 'Plasmablast',
    'CD14 Mono': 'CD14+', 'CD16 Mono': 'CD16+',
    'Others': 'Others',
}
COLORS = {
    'CD4 Naive': '#A6C8E3', 'CD4 TCM': '#64A9D3', 'CD4 TEM': '#2F83B8',
    'CD4 CTL': '#105C99', 'CD4 Proliferating': '#1D3F6E', 'Treg': '#49B6BA',
    'CD8 Naive': '#F5A696', 'CD8 TCM': '#EA746E', 'CD8 TEM': '#D84A58',
    'CD8 Proliferating': '#9E263D',
    'NK': '#61AD64', 'NK_CD56bright': '#91C47A', 'NK Proliferating': '#287A50',
    'B naive': '#CDA2C5', 'B intermediate': '#A977A8',
    'B memory': '#7A4F92', 'Plasmablast': '#50316F',
    'CD14 Mono': '#F4A247', 'CD16 Mono': '#B96322',
    'Others': '#A9ADB4',
}


def main():
    with h5py.File(H5AD) as f:
        xy = f['obsm']['X_umap'][:]
        annotation = f['obs']['predicted.celltype.l2']
        categories = [x.decode() if isinstance(x, bytes) else str(x)
                      for x in annotation['categories'][:]]
        codes = annotation['codes'][:]

    category_code = {label: categories.index(label) for label in ORDER}
    code_to_label = {category_code[label]: ('Others' if label in GROUPS['Others'] else label)
                     for label in ORDER}
    mapped = np.full(len(codes), -1, dtype=np.int16)
    plot_order = [x for x in ORDER if x not in GROUPS['Others']] + ['Others']
    label_id = {label: i for i, label in enumerate(plot_order)}
    for code, label in code_to_label.items():
        mapped[codes == code] = label_id[label]

    rng = np.random.default_rng(SEED)
    sampled = {}
    counts = []
    for label in plot_order:
        idx = np.flatnonzero(mapped == label_id[label])
        keep = rng.choice(idx, min(len(idx), MAX_PER_LABEL), replace=False)
        sampled[label] = keep
        counts.append({'subtype': label, 'n_cells_full': len(idx), 'n_cells_plotted': len(keep)})
    pd.DataFrame(counts).to_csv(ROOT / 'oneK1K_l2_umap_cell_counts.tsv', sep='\t', index=False)

    mpl.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(14.5, 10.0), facecolor='white')
    ax = fig.add_axes([0.045, 0.085, 0.68, 0.87])

    # Draw the broad background first and small classes last so rare groups remain visible.
    draw_order = sorted(plot_order, key=lambda label: len(sampled[label]), reverse=True)
    if 'Others' in draw_order:
        draw_order.remove('Others')
        draw_order.insert(0, 'Others')
    for label in draw_order:
        idx = sampled[label]
        ax.scatter(xy[idx, 0], xy[idx, 1], s=3.8, c=COLORS[label],
                   alpha=0.80, linewidths=0, rasterized=True)
    ax.set_xlim(xy[:, 0].min() - 0.7, xy[:, 0].max() + 0.7)
    ax.set_ylim(xy[:, 1].min() - 0.7, xy[:, 1].max() + 0.7)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('UMAP 1', fontsize=21, fontweight='bold', labelpad=12)
    ax.set_ylabel('UMAP 2', fontsize=21, fontweight='bold', labelpad=12)
    ax.xaxis.set_label_coords(0.16, -0.055)
    ax.yaxis.set_label_coords(-0.06, 0.16)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set_linewidth(1.4)
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    ax.spines['bottom'].set_bounds(xlo, xlo + 0.32 * (xhi - xlo))
    ax.spines['left'].set_bounds(ylo, ylo + 0.32 * (yhi - ylo))

    # One compact legend column beside the larger UMAP panel.
    x, y = 0.755, 0.96
    for group in GROUPS:
        if group == 'Others':
            fig.text(x + 0.004, y, '●', fontsize=22, fontweight='bold',
                     color=COLORS['Others'], va='center')
            fig.text(x + 0.037, y, 'Others', fontsize=17.5, fontweight='bold',
                     va='center', color='#27303B')
            continue
        fig.text(x, y, group, fontsize=20, fontweight='bold', va='top', color='#202631')
        y -= 0.038
        for label in GROUPS[group]:
            fig.text(x + 0.004, y, '●', fontsize=22, fontweight='bold',
                     color=COLORS[label], va='center')
            fig.text(x + 0.037, y, DISPLAY[label], fontsize=17.5,
                     fontweight='bold', va='center', color='#27303B')
            y -= 0.032
        y -= 0.009

    fig.savefig(ROOT / 'oneK1K_l2_19_subtypes_plus_others_umap.png', dpi=300,
                facecolor='white', bbox_inches='tight', pad_inches=0.13)
    fig.savefig(ROOT / 'oneK1K_l2_19_subtypes_plus_others_umap.pdf',
                facecolor='white', bbox_inches='tight', pad_inches=0.13)
    plt.close(fig)
    print('Plotted', sum(x['n_cells_plotted'] for x in counts), 'of',
          sum(x['n_cells_full'] for x in counts), 'eligible cells.')


if __name__ == '__main__':
    main()
