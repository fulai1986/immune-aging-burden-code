#!/usr/bin/env python3
"""Plot the top 10 SHAP features with matched importance and beeswarm panels."""
from pathlib import Path
import gzip
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parent
SD = ROOT / 'shap_explanation'
imp = pd.read_csv(SD / 'combined_shap_importance.tsv', sep='\t').sort_values('mean_abs_shap', ascending=False).head(10).copy()
shap = pd.read_csv(SD / 'combined_donor_shap.tsv.gz', sep='\t')
raw = pd.read_csv(ROOT / 'model_input.tsv', sep='\t').set_index('donor_id')
shap = shap.set_index('donor_id').loc[raw.index]
features = imp.feature.tolist()
assert len(features) == 10 and shap[features].shape == (981, 10)
labels = dict(zip(imp.feature, imp.display_label))
types = dict(zip(imp.feature, imp.feature_type))
blue, red = '#4e83ad', '#c85868'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':13,
    'axes.labelweight':'bold','xtick.labelsize':11,'ytick.labelsize':11,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
    'figure.facecolor':'white','axes.facecolor':'white'})
fig,(axb,axs)=plt.subplots(1,2,figsize=(10.5,5.8),gridspec_kw={'width_ratios':[1.05,0.95]})
# Importance bars, sorted with the most important at the top and category colors.
bar=imp.iloc[::-1].reset_index(drop=True); y=np.arange(len(bar))
bar_colors=[blue if types[f]=='composition' else red for f in bar.feature]
axb.barh(y,bar.mean_abs_shap,color=bar_colors,height=.72)
axb.set_yticks(y,labels=[labels[f] for f in bar.feature],fontweight='bold')
axb.tick_params(axis='y',length=0,pad=7);axb.set_xlabel('Mean |SHAP value|\n(years)',labelpad=6)
axb.set_xlim(0,float(imp.mean_abs_shap.max())*1.12);axb.grid(axis='x',color='#e2e7eb',linewidth=.7);axb.set_axisbelow(True)
# Beeswarm with the exact project jitter/color/missing-value conventions.
cmap=plt.get_cmap('coolwarm');rng=np.random.default_rng(20261120);positions={f:i for i,f in enumerate(features)}
for j,f in enumerate(features):
    k=positions[f]; sv=shap[f].to_numpy(float); vals=raw[f].to_numpy(float); observed=np.isfinite(vals)
    lo,hi=np.nanpercentile(vals,[5,95]);scaled=np.clip((vals-lo)/max(hi-lo,1e-12),0,1)
    jitter=rng.uniform(-.32,.32,len(sv));
    axs.scatter(sv[observed],(j+jitter)[observed],c=cmap(scaled[observed]),s=9,alpha=.50,linewidths=0,rasterized=True)
    if (~observed).any(): axs.scatter(sv[~observed],(j+jitter)[~observed],color='#a8afb5',s=9,alpha=.48,linewidths=0,rasterized=True)
axs.axvline(0,color='#53616b',linestyle='--',linewidth=1.0)
axs.set_yticks(range(len(features)));axs.set_yticklabels([]);axs.invert_yaxis()
axs.tick_params(axis='y',length=0,pad=0);axs.set_xlabel('SHAP contribution to predicted age\n(years)',labelpad=6)
axs.grid(axis='x',color='#e2e7eb',linewidth=.7);axs.set_axisbelow(True)
sm=plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=cmap);cax=fig.add_axes([.895,.32,.018,.36]);cb=fig.colorbar(sm,cax=cax);cb.set_ticks([0,1],labels=['Low','High']);cb.ax.yaxis.set_label_position('left');cb.set_label('Feature value',rotation=90,labelpad=8,fontweight='bold',fontsize=13);cb.ax.tick_params(labelsize=11)
fig.subplots_adjust(left=.29,right=.86,bottom=.20,top=.97,wspace=.08)
fig.savefig(ROOT/'combined_shap_panelD.png',dpi=450,facecolor='white');fig.savefig(ROOT/'combined_shap_panelD.pdf',facecolor='white');plt.close(fig)
