#!/usr/bin/env python3
"""Donor-level age scatterplots for the 12 retained composition features."""

from pathlib import Path
from zipfile import ZipFile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.nonparametric.smoothers_lowess import lowess


ROOT = Path('__WORK__/onek')
OUT = ROOT / 'composition_age_scatter_individual'
OUT.mkdir(exist_ok=True)
META = Path('__WORK__/project/onek1k_vte_data/immune_aging/donor_metadata.tsv')

# L1 fractions use all PBMCs as denominator; L2 fractions use their parent lineage.
PLOTS = [
    ('L1_CD4', 'CD4+ T cells', 'of PBMCs', 'CD4_T_PBMC', '#4E79A7'),
    ('L1_CD8', 'CD8+ T cells', 'of PBMCs', 'CD8_T_PBMC', '#E15759'),
    ('L1_NK', 'NK cells', 'of PBMCs', 'NK_PBMC', '#59A14F'),
    ('L1_B', 'B lineage', 'of PBMCs', 'B_lineage_PBMC', '#A36A9B'),
    ('L1_Monocyte', 'Monocytes', 'of PBMCs', 'Monocytes_PBMC', '#E59336'),
    ('L2_CD4 Naive', 'CD4 Naive', 'within CD4+ T cells', 'CD4_Naive', '#4E79A7'),
    ('L2_CD4 CTL', 'CD4 CTL', 'within CD4+ T cells', 'CD4_CTL', '#4E79A7'),
    ('L2_Treg', 'Treg', 'within CD4+ T cells', 'Treg', '#4E79A7'),
    ('L2_CD8 Naive', 'CD8 Naive', 'within CD8+ T cells', 'CD8_Naive', '#E15759'),
    ('L2_NK', 'NK (main subtype)', 'within NK lineage', 'NK_subtype', '#59A14F'),
    ('L2_B memory', 'B memory', 'within B lineage', 'B_memory', '#A36A9B'),
    ('L2_CD16 Mono', 'CD16+ monocytes', 'within monocytes', 'CD16_Mono', '#E59336'),
]


def darken(color, factor=0.67):
    return tuple(factor * component for component in to_rgb(color))


def lowess_with_ci(age, proportion, seed, n_boot=200):
    """Donor bootstrap pointwise 95% CI around the LOWESS curve."""
    grid = np.linspace(age.min(), age.max(), 120)
    smooth = lowess(proportion, age, frac=0.36, it=1, return_sorted=True)
    fit = np.interp(grid, smooth[:, 0], smooth[:, 1])
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, len(grid)))
    for i in range(n_boot):
        sample = rng.integers(0, len(age), len(age))
        curve = lowess(proportion[sample], age[sample], frac=0.36,
                       it=1, return_sorted=True)
        boot[i] = np.interp(grid, curve[:, 0], curve[:, 1])
    lower, upper = np.percentile(boot, [2.5, 97.5], axis=0)
    return grid, fit, np.clip(lower, 0, 100), np.clip(upper, 0, 100)


def make_panel(ax, data, feature, title, denominator, color, fdr,
               curve, overview=False):
    sub = data[['age', feature]].dropna()
    age = sub['age'].to_numpy(dtype=float)
    proportion = 100 * sub[feature].to_numpy(dtype=float)
    rho = spearmanr(age, proportion).statistic

    ax.scatter(age, proportion, s=24 if overview else 29,
               color=color, alpha=0.46, edgecolors='none', rasterized=True)
    grid, fit, lower, upper = curve
    line_color = darken(color)
    ax.fill_between(grid, lower, upper, color=color, alpha=0.24,
                    linewidth=0, zorder=2)
    ax.plot(grid, fit, color=line_color, linewidth=3.0 if overview else 3.3,
            zorder=3)

    ax.set_title(f'{title}\n{denominator}', fontsize=18 if overview else 21,
                 fontweight='bold', color='#202A34', pad=11, linespacing=1.12)
    ax.text(0.045, 0.95, f'ρ = {rho:+.2f}\nFDR = {fdr:.1e}', transform=ax.transAxes,
            ha='left', va='top', fontsize=14 if overview else 17,
            fontweight='bold', color='#202A34',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=3))
    ax.set_xlabel('Age (years)', fontsize=16 if overview else 18,
                  fontweight='bold', labelpad=7)
    ax.set_ylabel('Cell proportion (%)', fontsize=16 if overview else 18,
                  fontweight='bold', labelpad=7)
    ax.set_xlim(17, 99)
    ax.set_xticks([20, 40, 60, 80])
    if feature == 'L2_NK':
        ax.set_ylim(55, 101)
        ax.set_yticks([60, 70, 80, 90, 100])
    else:
        ax.set_ylim(bottom=0)
    ax.tick_params(axis='both', labelsize=12.5 if overview else 15,
                   width=1.2, length=4)
    ax.grid(color='#E5E9EC', linewidth=0.9)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set_color('#74808B')
        ax.spines[side].set_linewidth(1.2)
    return len(sub), rho


def main():
    features = pd.read_csv(ROOT / 'oneK1K_12_selected_composition_features.tsv', sep='\t')
    metadata = pd.read_csv(META, sep='\t', usecols=['donor_id', 'age'])
    data = features.merge(metadata, on='donor_id', validate='one_to_one')
    screen = pd.read_csv(ROOT / 'oneK1K_24_feature_screening.tsv', sep='\t').set_index('feature')
    assert len(data) == 981
    assert set(features.columns)-{'donor_id'} == set(x[0] for x in PLOTS)
    mpl.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42})

    fig, axes = plt.subplots(3, 4, figsize=(22.4, 17.4), facecolor='white')
    fig.subplots_adjust(left=0.065, right=0.985, top=0.94, bottom=0.055,
                        wspace=0.43, hspace=0.55)
    records = []
    for i, (feature, title, denominator, stem, color) in enumerate(PLOTS):
        sub = data[['age', feature]].dropna()
        curve = lowess_with_ci(sub['age'].to_numpy(dtype=float),
                               100 * sub[feature].to_numpy(dtype=float),
                               seed=20261115 + i)
        fdr = float(screen.loc[feature, 'correlation_fdr_24'])
        n, rho = make_panel(axes.flat[i], data, feature, title, denominator,
                            color, fdr, curve, overview=True)
        assert abs(rho-screen.loc[feature, 'age_rho']) < 1e-12
        records.append({'feature': feature, 'n_donors': n, 'spearman_rho': rho,
                        'spearman_fdr_24': fdr,
                        'image': f'{stem}.png', 'pdf': f'{stem}.pdf'})

        individual, ax = plt.subplots(figsize=(7.5, 6.0), facecolor='white')
        make_panel(ax, data, feature, title, denominator, color, fdr, curve)
        individual.tight_layout(pad=1.4)
        individual.savefig(OUT / f'{stem}.png', dpi=300, facecolor='white')
        individual.savefig(OUT / f'{stem}.pdf', facecolor='white')
        plt.close(individual)

    fig.savefig(ROOT / 'oneK1K_12_selected_composition_age_scatter.png', dpi=300,
                facecolor='white')
    fig.savefig(ROOT / 'oneK1K_12_selected_composition_age_scatter.pdf',
                facecolor='white')
    plt.close(fig)
    pd.DataFrame(records).to_csv(OUT / 'panel_index.tsv', sep='\t', index=False)
    with ZipFile(ROOT / 'oneK1K_12_selected_composition_age_scatter_individual.zip', 'w') as archive:
        for path in sorted(OUT.glob('*.pdf')):
            archive.write(path, arcname=path.name)
    print('Saved 12 individual panels and one 12-panel overview.')


if __name__ == '__main__':
    main()
