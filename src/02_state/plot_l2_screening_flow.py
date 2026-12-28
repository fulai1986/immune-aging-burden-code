from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(15,5));ax.set_xlim(0,15);ax.set_ylim(0,5);ax.axis('off')
def box(x,y,w,h,n,label,fc):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08,rounding_size=.16',facecolor=fc,edgecolor='#25313a',lw=1.5))
 ax.text(x+w/2,y+h*.64,str(n),ha='center',va='center',fontsize=30,fontweight='bold',color='#1e2933')
 ax.text(x+w/2,y+h*.28,label,ha='center',va='center',fontsize=13,fontweight='bold',color='#34414b')
def arrow(x1,x2):ax.add_patch(FancyArrowPatch((x1,3.10),(x2,3.10),arrowstyle='-|>',mutation_scale=20,lw=2.2,color='#4c5963'))
box(.3,2.35,3.3,1.5,72,'Predefined L2 × module','#e8edf2')
box(4.35,2.35,3.3,1.5,53,'Eligible for age testing','#d8e9f2')
box(8.4,2.35,3.3,1.5,11,'Age associated · FDR < 0.05','#e9dcec')
arrow(3.69,4.25);arrow(7.74,8.30)
ax.text(4.0,4.42,'≥20 cells per donor · ≥50 donors',ha='center',fontsize=13,fontweight='bold')
ax.text(8.1,4.42,'Adjusted model · BH across 53 tests',ha='center',fontsize=13,fontweight='bold')
box(12.4,3.15,2.2,.8,9,'Positive','#f7d7c5');box(12.4,2.13,2.2,.8,2,'Negative','#d5e7f3')
ax.add_patch(FancyArrowPatch((11.8,3.10),(12.25,3.55),arrowstyle='-|>',mutation_scale=17,lw=1.8,color='#4c5963'))
ax.add_patch(FancyArrowPatch((11.8,3.10),(12.25,2.52),arrowstyle='-|>',mutation_scale=17,lw=1.8,color='#4c5963'))
ax.text(4.0,1.38,'19 below donor coverage threshold',ha='center',fontweight='bold',fontsize=14)
ax.text(4.0,.9,'Proliferating 13 · NK CD56bright 4 · Plasmablast 2',ha='center',fontsize=12)
ax.text(10.2,1.38,'Next: Elastic Net stability selection',ha='center',fontweight='bold',fontsize=14,color='#53616c')
ax.text(10.2,.9,'Final State burden features pending',ha='center',fontsize=12,color='#53616c')
fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.04)
fig.savefig(P/'l2_aucell_candidate_screening_flow.png',dpi=300);fig.savefig(P/'l2_aucell_candidate_screening_flow.pdf');plt.close(fig)
