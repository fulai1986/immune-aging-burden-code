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
for key in ['Adjusted']:
    adj = key == 'Adjusted'
    (x, y) = (b.loc[a.index, [s + '_residual' for s in cols]] if adj else a[cols]).values.T
    row = tab.loc[key]
    assert np.isclose(np.corrcoef(x, y)[0, 1], row.Pearson_r)
    fig = plt.figure(figsize=(7.05 if adj else 6, 6.52))
    ax = fig.add_axes([0.84 / fig.get_figwidth(), 0.76 / 6.52, 5 / fig.get_figwidth(), 5 / 6.52])
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color='#e5ebef', lw=0.75)
    ax.tick_params(length=4, width=1.1)
    suff = ' residual' if adj else ''
    ax.set_xlabel('Composition burden' + suff, labelpad=9)
    ax.set_ylabel('State burden' + suff, labelpad=8)
    if adj:
        v = a.global_burden_residual.values
        assert np.isfinite(v).all()
        print(v.min(), v.max())
        ax.set(xlim=(-1.22, 1.22), ylim=(-1.22, 1.22), xticks=np.arange(-1, 1.1, 0.5), yticks=np.arange(-1, 1.1, 0.5))
        assert max(abs(x).max(), abs(y).max()) < 1.22
        for line in [ax.axhline, ax.axvline]:
            line(0, color='#a1adb7', lw=1.05, ls=(0, (4, 4)), zorder=0.9)
        cmap = LinearSegmentedColormap.from_list('burden', ['#427fb6', '#a4c1db', '#f4f4f4', '#efbda6', '#dc7b4c'])
        pts = ax.scatter(x, y, c=v, cmap=cmap, s=32, vmin=-0.8, vmax=0.8, alpha=0.89, edgecolors='none', zorder=2)
        cb = fig.colorbar(pts, cax=fig.add_axes([6.1 / 7.05, 1.16 / 6.52, 0.2 / 7.05, 4.2 / 6.52]), ticks=np.linspace(-0.8, 0.8, 9))
        cb.outline.set_visible(False)
        cb.set_label('Global burden residual', labelpad=7, fontsize=15)
        cb.ax.tick_params(length=0, labelsize=12, pad=4)
        # Partial regression at the mean covariate profile. The residual
        # variance and critical value use the full model's error df.
        df = int(row.df)
        assert df == len(x) - int(row.design_rank) - 1 == 902
        assert np.allclose([x.mean(), y.mean()], 0, atol=1e-9)
        xx = np.linspace(x.min(), x.max(), 240)
        xc = x - x.mean()
        slope = (xc * (y-y.mean())).sum() / (xc**2).sum()
        yy = y.mean() + slope * (xx - x.mean())
        sigma2 = ((y - y.mean() - slope*xc)**2).sum() / df
        se = np.sqrt(sigma2 * (1/len(x) + (xx-x.mean())**2/(xc**2).sum()))
        halfwidth = stats.t.ppf(0.975, df) * se
        t = slope / np.sqrt(sigma2 / (xc**2).sum())
        assert np.isclose(2*stats.t.sf(abs(t), df), row.P_two_sided, rtol=1e-6, atol=0)
        ax.fill_between(xx, yy-halfwidth, yy+halfwidth, color='#184f77', alpha=0.17, zorder=2.5)
        ax.plot(xx, yy, color='#113e61', lw=2.4, zorder=3)
        print(len(x), row.Pearson_r, row.P_two_sided, df, slope)
    (mant, ex) = f'{row.P_two_sided:.2e}'.split('e')
    title = ('Partial' if adj else 'Pearson') + f' $\\it{{r}}$ = {row.Pearson_r:.3f}      $\\it{{P}}$ = {mant} × 10$^{{{int(ex)}}}$'
    ax.text(0.5, 1.065, title, ha='center', va='center', transform=ax.transAxes, fontsize=16, weight='bold')
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(out / ('Fig3H.' + ext), dpi=600)
    fig.savefig(out / 'Fig3H_preview.png', dpi=95)
    plt.close(fig)
