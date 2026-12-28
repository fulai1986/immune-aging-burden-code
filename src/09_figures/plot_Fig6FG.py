from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr,t
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from PIL import Image
out=Path(__file__).resolve().parent
base=out.parents[2]/'supplementary_data/S_ALLEN_CMV'
g=pd.read_table(base/'G_IAA_CMV_matched_genes.tsv')
h=pd.read_table(base/'I_Hallmark_comparison.tsv')
orange='#df6907';grey='#919da7';teal='#008886';ink='#162f42';blue='#1472a8'
mpl.rcParams.update({'font.family':'Arial','font.size':11,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'axes.linewidth':1.1,'axes.labelweight':'bold','xtick.color':ink,'ytick.color':ink,'mathtext.default':'regular'})
def draw(key,x,y,groups,metric,xt,yt,xlim,ylim,info,labels):
 fig=plt.figure(figsize=(5.9,5.1))
 ax=fig.add_axes([.158,.218,.82,.618])
 ax.set(xlim=xlim,ylim=ylim,xticks=xt,yticks=yt)
 ax.tick_params(labelsize=11.4,length=3.5)
 ax.set_xlabel('OneK1K CD8 TEM\nHigh vs low IAA ('+metric+')',fontsize=12.4,labelpad=6)
 ax.set_ylabel('Allen CD8 TEM\nCMV+ vs CMV− ('+metric+')',fontsize=12.4,labelpad=4)
 ax.grid(color='#e9eef1',linewidth=.65);ax.set_axisbelow(True)
 for line in [ax.axhline,ax.axvline]:line(0,lw=1.05,color='#657686',ls=(0,(4,4)),zorder=1)
 if key=='F':
  # OLS line and pointwise 95% confidence interval for the conditional mean
  xx=np.linspace(x.min(),x.max(),150)
  b,a=np.polyfit(x,y,1);yy=b*xx+a
  half=t.ppf(.975,len(x)-2)*np.sqrt(np.sum((y-a-b*x)**2)/(len(x)-2)*(1/len(x)+(xx-x.mean())**2/np.sum((x-x.mean())**2)))
  ax.fill_between(xx,yy-half,yy+half,fc='#c8e3f3',alpha=.77,zorder=1.1)
  ax.plot(xx,yy,c=blue,lw=2,zorder=3)
 handles=[];total=np.zeros(len(x))
 for mask,color,lab,size,mark in groups:
  total+=np.asarray(mask)
  ax.scatter(x[mask],y[mask],s=size,marker=mark,color=color,ec='white',lw=.42,alpha=.88 if color==grey else .95,zorder=2)
  handles.append(Line2D([],[],marker=mark,markerfacecolor=color,markeredgecolor='none',linestyle='',label=lab,ms=8))
 assert (total==1).all()
 tags=[]
 for j,txt,x0,y0,align in labels:
  col='#526978' if key=='F' else (teal if h.loc[j,'padj_OneK1K']>=.05 else orange)
  tags.append(ax.annotate(txt,(x[j],y[j]),(x0,y0),fontsize=10.8 if key=='F' else 10.4,ha=align,va='center',weight='bold',linespacing=1.03,arrowprops=dict(arrowstyle='-',lw=.95,shrinkA=1,shrinkB=2,color=col),bbox=dict(fc='white',ec='none',pad=.45,alpha=.94),zorder=4))
 rho,p=spearmanr(x,y);m,e=f'{p:.2e}'.split('e')
 print(key,len(x),rho,p,info)
 fig.add_artist(FancyBboxPatch((.015,.854),.97,.136,boxstyle='round,pad=0.003,rounding_size=.012',transform=fig.transFigure,fc='#edf4fa',ec='none'))
 fig.text(.5,.954,rf'Spearman ρ = {rho:.3f}      $P$ = {m} × 10$^{{{int(e)}}}$',weight='bold',ha='center',va='center',fontsize=13.1)
 fig.text(.5,.890,info,ha='center',va='center',fontsize=11.45,weight='bold')
 legend=fig.legend(handles=handles[::-1],loc='lower center',bbox_to_anchor=(.5,-.001),ncol=len(groups),frameon=False,handletextpad=.28,handlelength=1,columnspacing=1.25,fontsize=10.9)
 fig.canvas.draw();ren=fig.canvas.get_renderer()
 boxes=[k.get_bbox_patch().get_window_extent(ren) for k in tags]
 for i,bb in enumerate(boxes):
  assert all(not bb.overlaps(j) for j in boxes[:i]),tags[i].get_text()
  assert fig.bbox.contains(bb.x0,bb.y0) and fig.bbox.contains(bb.x1,bb.y1)
  assert not any(bb.contains(*z) for z in ax.transData.transform(np.column_stack([x,y]))),tags[i].get_text()
 assert legend.get_window_extent(ren).width<fig.bbox.width
 for ext in ['pdf','svg','png']:fig.savefig(out/('Fig6'+key+'.'+ext),dpi=600)
 fig.savefig(out/('Fig6'+key+'_preview.png'),dpi=160)
 with Image.open(out/('Fig6'+key+'.png')) as im:
  print(im.size,im.info['dpi'])
 plt.close(fig)
xx=g.logFC;yy=g.log2FC_CMV_positive_vs_negative
sig=g.FDR<.05
assert len(g)==121 and sum(xx*yy>0)==109 and sig.sum()==80 and (xx[sig]*yy[sig]>0).all()
pos={'ID2':(-.08,.97,'right'),'HOPX':(.205,1.24,'center'),'KLRD1':(.383,.94,'left'),'GLUL':(.63,.28,'left'),'DSTN':(-.062,.59,'right'),'S100A6':(-.13,.26,'right'),'FCRL6':(.30,-.48,'left'),'CLDND1':(-.07,-.81,'right'),'BICDL1':(-.54,-1.04,'right'),'CD27':(-.30,-1.39,'left')}
assert set(g.nsmallest(10,'FDR').gene_name)==set(pos)
tags=[(i,n,*pos[n]) for i,n in enumerate(g.gene_name) if n in pos]
draw('F',xx,yy,[(~sig,grey,'Allen FDR ≥ 0.05',32,'o'),(sig,orange,'Allen FDR < 0.05',36,'o')],r'log$_2$FC',[-1,-.5,0,.5],[-1,0,1],(-1.09,.91),(-1.82,1.69),'109/121 genes concordant     ·     80/121 significant in Allen',tags)
xx=h.NES_OneK1K;yy=h.NES_Allen
both=(h.padj_OneK1K<.05)&(h.padj_Allen<.05);only=(h.padj_OneK1K>=.05)&(h.padj_Allen<.05)
assert len(h)==48 and sum(xx*yy>0)==41 and sum(both)==3 and sum(only)==2
pos={'Oxidative Phosphorylation':('Oxidative phosphorylation',1.63,2.59,'center'),'Protein Secretion':('Protein secretion',.52,2.09,'right'),'mTORC1 Signaling':('mTORC1 signaling',3.31,.64,'right'),'Epithelial Mesenchymal Transition':('Epithelial–\nmesenchymal\ntransition',2.36,1.61,'left'),'TNF-alpha Signaling via NF-kB':('TNF-α signaling via NF-κB',-.93,-1.47,'left')}
tags=[(i,*pos[n]) for i,n in enumerate(h.pathway) if n in pos]
draw('G',xx,yy,[(~(only|both),grey,'Other pathways',33,'o'),(only,teal,'Allen only',55,'D'),(both,orange,'Significant in both',60,'o')],'NES',[-2,-1,0,1,2],[-2,-1,0,1,2],(-2.14,3.65),(-2.13,2.91),'41/48 pathways concordant     ·     3 significant in both cohorts',tags)
