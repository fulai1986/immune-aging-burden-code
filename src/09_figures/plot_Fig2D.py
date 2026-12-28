from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parent
src=out.parents[2]/'supplementary_data/S_COMPOSITION_SCREEN/composition_screening.tsv'
rows={r['feature_id']:r for r in csv.DictReader(src.open(),delimiter='\t')}
order=['L1_CD4','CD4 Naive','CD4 TCM','CD4 TEM','CD4 CTL','CD4 Proliferating','Treg','L1_CD8','CD8 Naive','CD8 TCM','CD8 TEM','CD8 Proliferating','L1_NK','NK','NK_CD56bright','NK Proliferating','L1_B','B naive','B intermediate','B memory','Plasmablast','L1_Monocyte','CD14 Mono','CD16 Mono']
labels='CD4+ T cells|Naive|TCM|TEM|CTL|Proliferating|Treg|CD8+ T cells|Naive|TCM|TEM|Proliferating|NK cells|Main NK|CD56bright|Proliferating|B lineage|Naive|Intermediate|Memory|Plasmablast|Monocytes|CD14+|CD16+'.split('|')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.weight':'bold','pdf.fonttype':42,'svg.fonttype':'none','axes.labelweight':'bold'})
ink='#101F2E';blue='#14659B';orange='#C45212';gray='#8594A1'
fig=plt.figure(figsize=(15.6,12.2))
def axis(l,w):
 a=fig.add_axes([l,.122,w,.825]);a.set_ylim(23.5,-.5);a.set_yticks([]);a.spines[:].set_visible(False);return a
base=axis(.006,.988);base.set_xlim(0,1);base.set_axis_off()
left=axis(.392,.244);right=axis(.677,.309)
def title(a,x,s,size=16):
 a.text(x,1.019,s,transform=a.transAxes,ha='center',va='bottom',fontsize=size,color=ink)
title(base,.087,'Cell population');title(base,.28,'Fraction of');title(left,.5,'Spearman correlation');title(right,.5,'Sex- and pool-adjusted effect',15.7)
for a,lo,hi,ticks,xlabel in [(left,-.66,.66,[-.6,-.3,0,.3,.6],'Spearman ρ'),(right,-.56,.52,[-.5,-.25,0,.25,.5],'Logit coefficient per 10 years (95% CI)')]:
 a.patch.set_visible(False);a.set_xlim(lo,hi);a.set_xticks(ticks)
 a.tick_params(axis='x',labelsize=14.5,colors=ink,length=4,width=1.25,pad=6)
 a.spines['bottom'].set_visible(True);a.spines['bottom'].set_linewidth(1.3)
 a.set_xlabel(xlabel,fontsize=14.8,labelpad=9,color=ink)
 for x in ticks:a.axvline(x,color='#607688' if not x else '#D6DFE6',lw=1.5 if not x else .82,ls=(0,(4,3)) if not x else '-',zorder=0)
def col(v,q):return gray if q>=.05 else blue if v<0 else orange
stars=0
for i,k in enumerate(order):
 parent=k.startswith('L1_');r=rows[k if parent else 'L2_'+k]
 if parent:base.axhspan(i-.5,i+.5,color='#DDEBF3',lw=0)
 elif i%2==0:base.axhspan(i-.5,i+.5,color='#F5F8FA',lw=0)
 base.text(.009 if parent else .028,i,labels[i],fontsize=16.4 if parent else 15.6,va='center',color=ink)
 den={'CD4 T cells':'CD4+ T cells','CD8 T cells':'CD8+ T cells','NK lineage':'NK cells','monocytes':'Monocytes'}.get(r['denominator'],r['denominator'])
 base.text(.28,i,den,fontsize=14.3,va='center',ha='center',color='#30495D')
 rho,p,b,lo,hi,q=[float(r[h]) for h in ['age_spearman_rho','spearman_fdr_BH24','adjusted_beta_logit_per_10y','adjusted_ci_low','adjusted_ci_high','adjusted_fdr_BH24']]
 assert (p<.05 and q<.05)==(r['passes_both']=='TRUE')
 if p<.05 and q<.05:
  stars+=1;base.plot(.365,i,marker=(6,2,0),ms=14,mew=2.4,color=ink)
 left.barh(i,rho,height=.56,color=col(rho,p))
 right.errorbar(b,i,xerr=[[b-lo],[hi-b]],fmt='o',color=col(b,q),ms=11.6,mec='white',mew=1,elinewidth=2.9,capsize=0)
 right.vlines([lo,hi],i-.158,i+.158,color=col(b,q),lw=2.4)
assert len(rows)==len(order)==24 and stars==16
handles=[Patch(color=c,label=t) for c,t in [(blue,'Negative, FDR < 0.05'),(orange,'Positive, FDR < 0.05'),(gray,'FDR ≥ 0.05')]]+[Line2D([],[],marker=(6,2,0),ls='',ms=14,mew=2.4,color=ink,label='FDR < 0.05 in both analyses')]
fig.legend(handles=handles,ncol=4,loc='lower center',bbox_to_anchor=(.5,.004),frameon=False,fontsize=14.1,handlelength=1,handletextpad=.5,columnspacing=1.6,labelcolor=ink)
for f,dpi in [('preview.png',78),('Fig2D.pdf',600),('Fig2D.svg',600),('Fig2D.png',600)]:fig.savefig(out/f,dpi=dpi,facecolor='white')
