# -*- coding: utf-8 -*-
"""Joint plot of saved, locked Combined XGBoost age predictions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, pearsonr
import statsmodels.api as sm

OUT=Path(__file__).resolve().parent
one=pd.read_table('__WORK__/project/aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/03_allen_xgboost_external_validation/onek_5fold_oof_predictions.tsv').rename(columns={'Combined_oof_predicted_age':'predicted_age'})
tables=Path('__WORK__/project/aging/supplementary_data/S_ALLEN_VALIDATION')
allen=pd.read_table(next(tables.glob('F_*'))).query('included_age_40_89 == True').rename(columns={'age_years':'actual_age','depthmatched_Combined_predicted_age':'predicted_age'})
assert len(one) == 859 and len(allen) == 225

blue, orange = '#176DB3', '#F47519'
cohorts = [('OneK1K', one, blue, 'o'), ('Allen', allen, orange, '^')]
metrics = []
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'pdf.fonttype':42, 'svg.fonttype':'none'})
fig = plt.figure(figsize=(10.6, 8.8), facecolor='white')
gs = fig.add_gridspec(2, 2, width_ratios=[6.0, 1.12], height_ratios=[1.38, 6.0], left=.121, right=.97, bottom=.138, top=.755, wspace=.035, hspace=.06)
ax = fig.add_subplot(gs[1,0])
top = fig.add_subplot(gs[0,0], sharex=ax)
right = fig.add_subplot(gs[1,1], sharey=ax)
age_grid = np.linspace(40,89,150)
for name, frame, color, marker in cohorts:
    x = frame.actual_age.to_numpy(dtype=float)
    y = frame.predicted_age.to_numpy(dtype=float)
    assert np.isfinite(x).all() and np.isfinite(y).all() and ((x >= 40) & (x <= 89)).all()
    r = float(pearsonr(x,y).statistic)
    r2 = float(1 - np.sum((x-y)**2)/np.sum((x-x.mean())**2))
    mae = float(np.mean(np.abs(x-y)))
    rmse = float(np.sqrt(np.mean((x-y)**2)))
    metrics.append([name, len(x), r, r2, mae, rmse])
    ax.scatter(x, y, s=27 if marker=='o' else 44, c=color, marker=marker,
               alpha=.43 if marker=='o' else .75, edgecolors='none', zorder=2)
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type='HC3')
    interval = fit.get_prediction(sm.add_constant(age_grid)).summary_frame(alpha=.05)
    ax.fill_between(age_grid, interval.mean_ci_lower.to_numpy(), interval.mean_ci_upper.to_numpy(),
                    color=color, alpha=.13, linewidth=0, zorder=1)
    ax.plot(age_grid, interval['mean'], color=color, linewidth=3.4, zorder=3)
    ygrid = np.linspace(36,96,350)
    yd = gaussian_kde(y)(ygrid) * len(y) * 5
    xgrid = np.linspace(38.5, 91.5, 350)
    donor_curve = gaussian_kde(x)(xgrid) * len(x) * 5
    top.fill_between(xgrid, donor_curve, color=color, alpha=.17)
    top.plot(xgrid, donor_curve, color=color, linewidth=2.5)
    right.fill_betweenx(ygrid,yd, color=color, alpha=.17)
    right.plot(yd,ygrid,color=color,linewidth=2.5)

ax.set_xlim(38.5,91.5)
ax.set_ylim(38,88)
ax.set_xticks([40,50,60,70,80,90])
ax.set_yticks([40,50,60,70,80])
ax.set_xlabel('Chronological age (years)', fontsize=18, fontweight='bold', labelpad=9)
ax.set_ylabel('Predicted immune age (years)', fontsize=18, fontweight='bold', labelpad=12)
ax.tick_params(labelsize=15, width=1.2, length=5)
ax.set_axisbelow(True)
ax.grid(color='#DFE5E9', linewidth=.8, zorder=0)
ax.spines[['top','right']].set_visible(False)
for edge in ('left','bottom'): ax.spines[edge].set_linewidth(1.1)

ref=pd.read_table(next(tables.glob('E_*'))).query("model=='Combined'")[['dataset','n','pearson_r','r2','mae','rmse']]
np.testing.assert_allclose(np.array([m[1:] for m in metrics]),ref.iloc[:,1:].values,atol=1e-10)
assert all(f.predicted_age.between(*ax.get_ylim()).all() for _,f,_,_ in cohorts)
ink='#132d42'
for side in (top,right):
    side.spines[['top','right']].set_visible(False)
    side.tick_params(labelsize=12.5)
top.set(ylim=(0,158),yticks=[0,75,150])
top.set_ylabel('Donors',fontsize=14,fontweight='bold')
top.tick_params(axis='x',labelbottom=False,bottom=False)
right.set(xlim=(0,215),xticks=[0,100,200])
right.set_xlabel('Donors',fontsize=14,fontweight='bold')
right.tick_params(axis='y',labelleft=False,left=False)
key=fig.add_subplot(gs[0,1]);key.set_axis_off()
key.fill_between([.08,.92],[.76,.89],[.57,.7],transform=key.transAxes,color='#cadce9')
key.plot([.08,.92],[.665,.795],transform=key.transAxes,color='#385972',lw=2.3)
key.text(.5,.29,'95% CI of\nfitted mean',ha='center',va='center',fontsize=13,color=ink,transform=key.transAxes)
tab=fig.add_axes([.047,.797,.923,.19],xlim=(0,1),ylim=(0,3))
tab.set_axis_off()
tab.axhspan(2,3,color='#e2eff9')
tab.axhspan(0,1,color='#f5f8fb')
tab.axhline(0,c='#bacfdf',lw=1.6)
centers=[.404,.51,.617,.759,.915]
for x,t in zip([.055]+centers,['Cohort','n','r','R²','MAE (y)','RMSE (y)']):
    tab.text(x,2.5,t,fontsize=16.2,ha='left' if x==.055 else 'center',va='center',weight='bold',color=ink)
for i,(name,frame,c,marker) in enumerate(cohorts):
    y=1.5-i
    tab.plot([.008,.045],[y,y],lw=3,c=c)
    tab.scatter(.0265,y,s=100,c=c,marker=marker,zorder=3)
    tab.text(.055,y,name,fontsize=15,weight='bold',color=['#115f9c','#bd5008'][i],va='center')
    for x,t in zip(centers,[str(len(frame))]+[f'{val:.2f}' for val in metrics[i][2:]]):
        tab.text(x,y,t,fontsize=17,weight='medium',color=ink,ha='center',va='center')
for ext,dpi in [('png',600),('pdf',300),('svg',300),('preview.png',90),('small.png',52)]:
    fig.savefig(OUT/f'Fig6B_combined_depthmatched.{ext}',dpi=dpi,facecolor='white')
