from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
out = Path(__file__).resolve().parent
data = Path('__WORK__/onek/results/aucell_l2/global_burden_12composition_9state')
a = pd.read_table(data / 'donor_global_burden.tsv', index_col='donor_id')
b = pd.read_table(data / 'iaa_stratified_composition_state_residual_quadrants_donors.tsv', index_col='donor_id')
assert a.index.is_unique and b.index.is_unique and (set(a.index) == set(b.index)) and (len(a) == 981)
cols = ['composition_burden', 'state_burden']
from matplotlib.colors import LinearSegmentedColormap
tab = pd.read_table(out / '../../02_analysis/OneK1K_burden_correlation/results.tsv').query("subset=='All'").set_index('model')
ink = '#20323e'
mpl.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 13, 'axes.labelsize': 16, 'axes.labelweight': 'bold', 'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': '#61717b', 'xtick.color': ink, 'ytick.color': ink, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'mathtext.fontset': 'dejavusans'})
for key in ['Raw']:
    adj = key == 'Adjusted'
    (x, y) = (b.loc[a.index, [s + '_residual' for s in cols]] if adj else a[cols]).values.T
    row = tab.loc[key]
    assert np.isclose(np.corrcoef(x, y)[0, 1], row.Pearson_r)
    fig = plt.figure(figsize=(1310 / 120, 708 / 120))
    ax = fig.add_axes([118 / 1310, 90 / 708, 1160 / 1310, 540 / 708])
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color='#e5ebef', lw=0.75)
    ax.tick_params(length=4, width=1.1)
    suff = ' residual' if adj else ''
    ax.set_xlabel('Composition burden' + suff, labelpad=9)
    ax.set_ylabel('State burden' + suff, labelpad=8)
    if not adj:
        ax.scatter(x, y, s=24, alpha=0.53, c='#2776a9', edgecolors='none')
        xx = np.linspace(x.min(), x.max(), 160)
        (m, c) = np.polyfit(x, y, 1)
        yy = m * xx + c
        w = stats.t.ppf(0.975, len(x) - 2) * np.sqrt(np.sum((y - m * x - c) ** 2) / (len(x) - 2) * (1 / len(x) + (xx - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)))
        ax.fill_between(xx, yy - w, yy + w, color='#184f77', alpha=0.17)
        ax.plot(xx, yy, color='#113e61', lw=2.4)
        ax.set_xticks(np.arange(-1, 1.6, 0.5))
        ax.set_yticks(np.arange(-1.5, 1.1, 0.5))
    (mant, ex) = f'{row.P_two_sided:.2e}'.split('e')
    title = ('Partial' if adj else 'Pearson') + f' $\\it{{r}}$ = {row.Pearson_r:.3f}      $\\it{{P}}$ = {mant} × 10$^{{{int(ex)}}}$'
    ax.text(0.5, 1.065, title, ha='center', va='center', transform=ax.transAxes, fontsize=16, weight='bold')
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out / ('Fig3G.' + ext), dpi=600)
    fig.savefig(out / 'Fig3G_preview.png', dpi=120)
    plt.close(fig)
