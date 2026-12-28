#!/usr/bin/env python3
"""Lower-triangle Spearman heatmap for the 16 FDR-passing composition features."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path('__WORK__/onek')
ORDER = [
    'L1_CD4', 'L1_CD8', 'L1_NK', 'L1_B', 'L1_Monocyte',
    'L2_CD4 Naive', 'L2_CD4 TCM', 'L2_CD4 CTL', 'L2_Treg',
    'L2_CD8 Naive', 'L2_CD8 TEM',
    'L2_NK', 'L2_NK_CD56bright',
    'L2_B memory',
    'L2_CD14 Mono', 'L2_CD16 Mono',
]
LABELS = {
    'L1_CD4': 'CD4+ T / PBMCs',
    'L1_CD8': 'CD8+ T / PBMCs',
    'L1_NK': 'NK / PBMCs',
    'L1_B': 'B lineage / PBMCs',
    'L1_Monocyte': 'Monocytes / PBMCs',
    'L2_CD4 Naive': 'CD4 Naive', 'L2_CD4 TCM': 'CD4 TCM',
    'L2_CD4 CTL': 'CD4 CTL', 'L2_Treg': 'CD4 Treg',
    'L2_CD8 Naive': 'CD8 Naive', 'L2_CD8 TEM': 'CD8 TEM',
    'L2_NK': 'NK (main subtype)', 'L2_NK_CD56bright': 'NK CD56bright',
    'L2_B memory': 'B Memory',
    'L2_CD14 Mono': 'CD14+ Mono', 'L2_CD16 Mono': 'CD16+ Mono',
}
GROUPS = [('L1', 5, '#808080'), ('CD4', 4, '#397CAA'),
          ('CD8', 2, '#C96368'), ('NK', 2, '#5E9A64'),
          ('B', 1, '#9069A1'), ('Monocyte', 2, '#D69A3A')]


def main():
    screen = pd.read_csv(ROOT / 'oneK1K_24_feature_screening.tsv', sep='\t').set_index('feature')
    correlations = pd.read_csv(ROOT / 'oneK1K_24_feature_spearman_matrix.tsv',
                               sep='\t').set_index('feature')
    selected = set(screen.index[screen['decision'].eq('selected')])
    candidates = set(screen.index[screen['passes_both']])
    assert set(ORDER) == candidates and len(candidates) == 16
    assert len(selected) == 12
    matrix = correlations.loc[ORDER, ORDER].to_numpy(dtype=float)
    assert np.allclose(matrix, matrix.T) and np.allclose(np.diag(matrix), 1)

    mpl.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    cmap = LinearSegmentedColormap.from_list('blue_white_red',
                                             ['#2767A5', '#F8F8F8', '#B8203A'])
    norm = Normalize(-1, 1)
    fig = plt.figure(figsize=(16.2, 12.8), facecolor='white')
    ax = fig.add_axes([0.33, 0.315, 0.467, 0.591])
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(15.5, -0.5)
    ax.set_aspect('equal')
    ax.set_xticks(range(16), labels=[LABELS[f] for f in ORDER],
                  rotation=57, ha='right', rotation_mode='anchor')
    ax.set_yticks([])
    ax.tick_params(axis='x', length=0, pad=26)
    for spine in ax.spines.values():
        spine.set_visible(False)

    strong_pairs = []
    for i in range(16):
        for j in range(i):
            rho = matrix[i, j]
            ax.add_patch(Rectangle((j-0.5, i-0.5), 1, 1,
                                   facecolor=cmap(norm(rho)),
                                   edgecolor='#FFFFFF', linewidth=1.15))
            if abs(rho) >= 0.80:
                strong_pairs.append((ORDER[i], ORDER[j], rho))
                ax.add_patch(Rectangle((j-0.5, i-0.5), 1, 1,
                                       facecolor='none', edgecolor='#192536',
                                       linewidth=2.4))
                ax.text(j, i, f'{rho:.2f}', ha='center', va='center',
                        fontsize=14.2, fontweight='bold', color='white')
    assert len(strong_pairs) == 4

    # Color strips identify the L1 layer and the parent lineages of L2 fractions.
    start = 0
    for name, size, color in GROUPS:
        for k in range(start, start + size):
            ax.add_patch(Rectangle((-0.89, k-0.5), 0.17, 1,
                                   facecolor=color, edgecolor='none', clip_on=False))
            ax.add_patch(Rectangle((k-0.5, 15.72), 1, 0.17,
                                   facecolor=color, edgecolor='none', clip_on=False))
        start += size

    for tick, feature in zip(ax.get_xticklabels(), ORDER):
        tick.set_fontsize(12.8)
        tick.set_fontweight('bold' if feature in selected else 'normal')
        tick.set_color('#24303C' if feature in selected else '#969BA0')
    for i, feature in enumerate(ORDER):
        ax.text(-1.02, i, LABELS[feature], ha='right', va='center',
                fontsize=13.1,
                fontweight='bold' if feature in selected else 'normal',
                color='#24303C' if feature in selected else '#969BA0',
                clip_on=False)

    cax = fig.add_axes([0.84, 0.63, 0.026, 0.25])
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    colorbar.ax.tick_params(labelsize=15, length=0, pad=7)
    colorbar.outline.set_visible(False)
    cax.set_title('Spearman ρ', fontsize=17, fontweight='bold', pad=15)

    stem = ROOT / 'oneK1K_16_candidate_composition_redundancy_heatmap'
    fig.savefig(stem.with_suffix('.png'), dpi=300, facecolor='white',
                bbox_inches='tight', pad_inches=0.15)
    fig.savefig(stem.with_suffix('.pdf'), facecolor='white',
                bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)
    print('Candidates:', len(candidates), 'retained:', len(selected))
    for left, right, rho in strong_pairs:
        print(f'{left} vs {right}: {rho:.4f}')


if __name__ == '__main__':
    main()
