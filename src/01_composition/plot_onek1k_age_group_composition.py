#!/usr/bin/env python3
"""Observed, cell-count-weighted PBMC and within-lineage composition by age group."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


OUT = Path('__WORK__/onek')
COUNTS = OUT / 'oneK1K_19_subtypes_donor_counts.tsv'
META = Path('__WORK__/project/onek1k_vte_data/immune_aging/donor_metadata.tsv')
AGE_GROUPS = ['19–39', '40–59', '60–74', '75–84', '85–97']
AGE_EDGES = [18, 39, 59, 74, 84, 97]

# Colors follow the reference figure; each lineage has a coherent color family.
PANELS = [
    ('PBMCs', [('CD4+ T', 'CD4', '#5989B5'), ('CD8+ T', 'CD8', '#E47679'),
               ('NK', 'NK', '#69A45F'), ('B lineage', 'B', '#A77EAD'),
               ('Monocytes', 'Monocyte', '#E99F49'), ('Others', 'Others', '#AEB7BE')]),
    ('CD4+ T cells', [('Naive', 'CD4 Naive', '#C2DCEC'),
                      ('TCM', 'CD4 TCM', '#83B3D3'), ('TEM', 'CD4 TEM', '#4F91BA'),
                      ('CTL', 'CD4 CTL', '#2D6794'),
                      ('Proliferating', 'CD4 Proliferating', '#174669'),
                      ('Treg', 'Treg', '#4AABA9')]),
    ('CD8+ T cells', [('Naive', 'CD8 Naive', '#F4B4A9'),
                      ('TCM', 'CD8 TCM', '#E67D79'), ('TEM', 'CD8 TEM', '#B93E58'),
                      ('Proliferating', 'CD8 Proliferating', '#8E1D3C')]),
    ('NK cells', [('NK', 'NK', '#5C9F62'),
                   ('CD56bright', 'NK_CD56bright', '#AED487'),
                   ('Proliferating', 'NK Proliferating', '#226C56')]),
    ('B lineage', [('Naive', 'B naive', '#D9BDDD'),
                    ('Intermediate', 'B intermediate', '#B58CBA'),
                    ('Memory', 'B memory', '#83578F'),
                    ('Plasmablast', 'Plasmablast', '#51346A')]),
    ('Monocytes', [('CD14+', 'CD14 Mono', '#F0AA58'),
                    ('CD16+', 'CD16 Mono', '#B85E23')]),
]
LINEAGE_KEYS = {'CD4+ T cells': 'CD4', 'CD8+ T cells': 'CD8',
                'NK cells': 'NK', 'B lineage': 'B', 'Monocytes': 'Monocyte'}


def prepare():
    counts = pd.read_csv(COUNTS, sep='\t')
    metadata = pd.read_csv(META, sep='\t')[['donor_id', 'age', 'n_cells']]
    assert counts['donor_id'].nunique() == len(metadata) == 981
    assert metadata['age'].between(19, 97).all()
    metadata['age_group'] = pd.cut(metadata['age'], bins=AGE_EDGES,
                                   labels=AGE_GROUPS, include_lowest=True)
    assert metadata['age_group'].notna().all()
    observed = metadata.groupby('age_group', observed=True).size().reindex(AGE_GROUPS)
    assert observed.tolist() == [108, 193, 406, 201, 73]

    sub = counts.pivot(index='donor_id', columns='subtype', values='subtype_cells')
    assert sub.notna().all().all()
    sub = sub.astype(int)
    donor = metadata.set_index('donor_id').join(sub, validate='one_to_one')
    for lineage, items in PANELS[1:]:
        donor['lineage_' + LINEAGE_KEYS[lineage]] = donor[
            [name for _, name, _ in items]].sum(axis=1)
    lineage_columns = ['lineage_' + x for x in LINEAGE_KEYS.values()]
    donor['Others'] = donor['n_cells'] - donor[lineage_columns].sum(axis=1)
    assert (donor['Others'] >= 0).all()
    assert (donor[lineage_columns + ['Others']].sum(axis=1)
            == donor['n_cells']).all()

    rows = []
    for panel, items in PANELS:
        for age_group, group in donor.groupby('age_group', observed=True):
            denominator = int(group['n_cells'].sum()) if panel == 'PBMCs' else int(
                group['lineage_' + LINEAGE_KEYS[panel]].sum())
            for label, column, _ in items:
                source_column = ('lineage_' + column) if panel == 'PBMCs' and column != 'Others' else column
                cell_count = int(group[source_column].sum())
                rows.append((panel, str(age_group), len(group), label, cell_count,
                             denominator, cell_count / denominator * 100))
    result = pd.DataFrame(rows, columns=['panel', 'age_group', 'n_donors',
                                         'cell_type', 'cell_count', 'denominator_cells',
                                         'proportion_pct'])
    sums = result.groupby(['panel', 'age_group']).agg(
        cell_count=('cell_count', 'sum'), denominator_cells=('denominator_cells', 'first'),
        proportion_pct=('proportion_pct', 'sum'))
    assert (sums['cell_count'] == sums['denominator_cells']).all()
    assert np.allclose(sums['proportion_pct'], 100)
    result.to_csv(OUT / 'oneK1K_age_group_observed_composition.tsv', sep='\t', index=False,
                  float_format='%.8f')
    return result


def plot(data):
    mpl.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(19.2, 11.5), facecolor='white')
    x_starts = [0.065, 0.395, 0.725]
    y_starts = [0.63, 0.15]
    x = np.arange(5)
    for i, (panel, items) in enumerate(PANELS):
        ax = fig.add_axes([x_starts[i % 3], y_starts[i // 3], 0.25, 0.30])
        bottom = np.zeros(5)
        for label, _, color in items:
            z = data[(data.panel == panel) & (data.cell_type == label)]
            values = z.set_index('age_group').loc[AGE_GROUPS, 'proportion_pct'].to_numpy()
            ax.bar(x, values, width=0.78, bottom=bottom, color=color,
                   edgecolor='white', linewidth=0.65)
            bottom += values
        assert np.allclose(bottom, 100)
        ax.set_xlim(-0.57, 4.57)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks(x, AGE_GROUPS)
        ax.tick_params(axis='both', labelsize=13.5, width=1.1, length=5,
                       color='#9AA3AA', labelcolor='#17212B')
        ax.tick_params(axis='x', pad=8)
        ax.set_xlabel('Age group (years)', fontsize=15, fontweight='bold', labelpad=7)
        ylabel = 'PBMC composition (%)' if panel == 'PBMCs' else f'Within {panel} (%)'
        ax.set_ylabel(ylabel, fontsize=14, fontweight='bold', labelpad=10)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        for spine in ['left', 'bottom']:
            ax.spines[spine].set_color('#9AA3AA')
            ax.spines[spine].set_linewidth(1.1)
        patches = [mpatches.Patch(color=color, label=label) for label, _, color in items]
        ncol = 3 if len(items) >= 6 else 2 if len(items) >= 3 else 2
        ax.legend(handles=patches, loc='upper center', bbox_to_anchor=(0.5, -0.29),
                  ncol=ncol, fontsize=13.5, frameon=False, columnspacing=1.15,
                  handlelength=1.0, handletextpad=0.5, borderaxespad=0.0)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'oneK1K_age_group_observed_composition.{extension}',
                    dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)


if __name__ == '__main__':
    table = prepare()
    plot(table)
    print(table.groupby(['panel', 'age_group'])['proportion_pct'].sum().round(6).to_string())
