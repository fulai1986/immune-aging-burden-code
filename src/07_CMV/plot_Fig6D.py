# -*- coding: utf-8 -*-
"""Allen CMV residual quadrants with an inset of three burden distributions."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

OUT=Path(__file__).resolve().parent
src=OUT.parent
donors=pd.read_csv(src/'analysis_donors.tsv',sep='\t').dropna(subset=['cmv']).copy()
reported=pd.read_csv(src/'Fig6D_quadrants.tsv',sep='\t').melt('quadrant',var_name='cmv',value_name='n')
reported['percent']=100*reported.n/reported.groupby('cmv').n.transform('sum')
for df in (reported,donors):
 df['quadrant']=df.quadrant.replace({'Composition high':'Composition high; state low','State high':'State high; composition low'})
models=pd.read_csv(src/'Fig6CD_effects.tsv',sep='\t').set_index('outcome').drop('pred').rename(columns={'beta':'beta_positive_vs_negative','p':'p_value'})
assert set(models.index) == {'composition_burden', 'state_burden', 'global_burden'}
assert (models.n == 223).all()
required = ['donor_id', 'age_years', 'composition_residual', 'state_residual', 'quadrant', 'cmv']
assert donors[required].notna().all().all()
assert donors.donor_id.is_unique and len(donors) == 223
assert donors.cmv.value_counts().to_dict() == {'Negative': 96, 'Positive': 127}
assert donors.age_years.between(40, 89).all()

quadrants = ['State high; composition low', 'Both high', 'Both low',
             'Composition high; state low']
group_size = {'Negative': 96, 'Positive': 127}
counts = (donors.groupby(['cmv', 'quadrant']).size().rename('n').reset_index())
audit = counts.merge(reported, on=['cmv', 'quadrant'], suffixes=('_calculated', '_reported'),
                     validate='one_to_one')
assert len(audit) == 8 and (audit.n_calculated == audit.n_reported).all()
for row in audit.itertuples():
    assert abs(100*row.n_calculated/group_size[row.cmv] - row.percent) < 1e-9

blue, orange = '#176DB3', '#F47519'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'figure.constrained_layout.use': False})
fig, ax = plt.subplots(figsize=(11.6, 10.2), facecolor='white')
fig.subplots_adjust(left=.125, right=.965, bottom=.165, top=.965)

xlim, ylim = (-1.15, 3.03), (-1.69, 3.27)
xgrid = np.linspace(-2.5, 4.5, 650)
ygrid = np.linspace(-2.5, 3, 540)
xx, yy = np.meshgrid(xgrid, ygrid)
grid = np.vstack([xx.ravel(), yy.ravel()])

for group, color, linestyle in [('Negative', blue, (0, (5, 2))),
                                ('Positive', orange, 'solid')]:
    sub = donors.loc[donors.cmv == group]
    values = sub[['composition_residual', 'state_residual']].to_numpy().T
    ax.scatter(values[0], values[1], s=42, color=color, alpha=.68,
               edgecolors='white', linewidths=.3, zorder=3)
    # One smooth 75% KDE probability-mass contour per CMV group.
    density = gaussian_kde(values)(grid).reshape(xx.shape)
    ordered = np.sort(density.ravel())[::-1]
    threshold = ordered[np.searchsorted(np.cumsum(ordered),
                                         .75*np.sum(ordered))]
    ax.contour(xx, yy, density, levels=[threshold], colors=[color],
               linestyles=[linestyle], linewidths=2.6, zorder=4)

ax.axhline(0, color='#778998', lw=1.0, ls=(0, (5, 4)), zorder=1)
ax.axvline(0, color='#778998', lw=1.0, ls=(0, (5, 4)), zorder=1)
ax.set(xlim=xlim, ylim=ylim, xticks=[-1, 0, 1, 2, 3],
       yticks=[-1, 0, 1, 2, 3])
ax.set_xlabel('Composition burden residual', fontsize=21, fontweight='bold', labelpad=8)
ax.set_ylabel('State burden residual', fontsize=21, fontweight='bold', labelpad=8)
ax.tick_params(labelsize=16)
ax.grid(color='#E7ECEF', lw=.6)
ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)

def quadrant_label(quadrant):
    lines = [quadrant.replace('; ', ' / ').capitalize()]
    for group, label in [('Negative', 'CMV−'), ('Positive', 'CMV+')]:
        row = audit[(audit.cmv == group) & (audit.quadrant == quadrant)].iloc[0]
        lines.append(f'{label}: {int(row.n_calculated)} ({row.percent:.1f}%)')
    return '\n'.join(lines)

label_style = dict(fontsize=16, fontweight="semibold", color='#243746', linespacing=1.15,
                   bbox=dict(boxstyle='round,pad=.28', facecolor='white',
                             edgecolor='none', alpha=.90), zorder=6)
ax.text(.018, .982, quadrant_label(quadrants[0]), transform=ax.transAxes,
        ha='left', va='top', **label_style)
ax.text(.982, .982, quadrant_label(quadrants[1]), transform=ax.transAxes,
        ha='right', va='top', **label_style)
ax.text(.018, .018, quadrant_label(quadrants[2]), transform=ax.transAxes,
        ha='left', va='bottom', **label_style)
ax.text(.982, .018, quadrant_label(quadrants[3]), transform=ax.transAxes,
        ha='right', va='bottom', **label_style)

handles = [Line2D([0], [0], marker='o', color=blue, linestyle=(0, (5, 2)),
                  markerfacecolor=blue, markersize=9, lw=2,
                  label='CMV− (n = 96)'),
           Line2D([0], [0], marker='o', color=orange, linestyle='solid',
                  markerfacecolor=orange, markersize=9, lw=2,
                  label='CMV+ (n = 127)')]
ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.097), ncol=2,
          frameon=False, fontsize=17, handlelength=2.2, columnspacing=2.6)

# Inset: the violins show existing age/sex/pool residuals; annotations are from
# the separately saved HC3 burden ~ CMV + age + sex + pool models.
panel = fig.add_axes([.471, .581, .431, .264], facecolor='white', zorder=8)
panel.set_xticks([])
panel.set_yticks([])
for spine in panel.spines.values():
    spine.set_color('#AABBC6')
    spine.set_linewidth(.9)
panel.add_patch(Rectangle((0, .855), 1, .145, transform=panel.transAxes,
                          facecolor='#E4F0F8', edgecolor='none', zorder=0))
panel.text(.5, .927, 'Burden by CMV status', ha='center', va='center',
           fontsize=15, fontweight='bold', color='#243746', transform=panel.transAxes)

items = [('Composition', 'composition_residual', 'composition_burden', '#DFEFF9'),
         ('State', 'state_residual', 'state_burden', '#FFF0E5'),
         ('Global', 'global_residual', 'global_burden', '#E8F4EB')]
for i, (title, residual, outcome, strip_color) in enumerate(items):
    xleft = .103 + i*.304
    # Give the long left and right strip labels more room inside the panel.
    title_shift = (-.010, 0, .002)[i]
    panel.text(xleft+.13+title_shift, .772, f'{title}', transform=panel.transAxes,
               ha='center', va='center', fontsize=13.0, fontweight='bold',
               bbox=dict(boxstyle='round,pad=.24', facecolor=strip_color,
                         edgecolor='none'))
    row = models.loc[outcome]
    panel.text(xleft+.13, .631,
               f'β = {row.beta_positive_vs_negative:+.3f}\nP = {row.p_value:.2g}',
               transform=panel.transAxes, ha='center', va='center',
               fontsize=14.0, fontweight="medium", linespacing=1.06, color='#263744')
    mini = panel.inset_axes([xleft, .117, .237, .38], facecolor='white', zorder=9)
    vals = [donors.loc[donors.cmv == g, residual].to_numpy()
            for g in ('Negative', 'Positive')]
    violin = mini.violinplot(vals, positions=[0, 1], widths=.75,
                             showmeans=False, showextrema=False, showmedians=False)
    for body, color in zip(violin['bodies'], (blue, orange)):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(.28)
        body.set_linewidth(.85)
    box = mini.boxplot(vals, positions=[0, 1], widths=.18, patch_artist=True,
                       showfliers=False, medianprops=dict(color='#263744', lw=1.1),
                       boxprops=dict(color='#263744', lw=.75),
                       whiskerprops=dict(color='#263744', lw=.75),
                       capprops=dict(color='#263744', lw=.75))
    for patch, color in zip(box['boxes'], (blue, orange)):
        patch.set_facecolor(color)
        patch.set_alpha(.48)
    mini.axhline(0, color='#A7B4BD', lw=.65, ls=(0, (3, 2)), zorder=0)
    mini.set_xlim(-.55, 1.55)
    mini.set_ylim(-1.15, 2.9)
    mini.set_xticks([0, 1], ['−', '+'])
    mini.tick_params(axis='x', labelsize=15, length=0, pad=2)
    mini.tick_params(axis='y', labelsize=11, length=2)
    if i:
        mini.set_yticklabels([])
    else:
        mini.set_ylabel("Residual", fontsize=11, labelpad=1)
    mini.spines[['top', 'right']].set_visible(False)
    mini.spines[['left', 'bottom']].set_color('#65727C')
    mini.spines[['left', 'bottom']].set_linewidth(.6)


fig.savefig(OUT/'small.png',dpi=47,bbox_inches='tight',pad_inches=.08)
for ext in ['pdf' ,'svg','png']:
 fig.savefig(OUT/('Fig6D_depthmatched.'+ext),dpi=600,bbox_inches='tight',pad_inches=.08)
fig.savefig(OUT/'preview.png',dpi=75,bbox_inches='tight',pad_inches=.08)
reported.to_csv(OUT/'quadrants.tsv',sep='\t',index=False)
