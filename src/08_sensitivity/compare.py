import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import spearmanr
base=Path('../../../supplementary_data')
def read(pattern):return pd.read_table(next(base.glob(pattern)))
def one(pattern):
 d=read(pattern)
 return d[d.subtype=='CD8 TEM'].copy()
def save(d,n):d.to_csv(n+'.tsv',index=False,sep='\t')
old=one('S_IAA_MOLECULAR/IAA_TRANSCRIPTOME_D*')
assert len(old)==139
f=read('S_ALLEN_CMV/F*')
g=read('S_ALLEN_CMV/G*')
ref1=one('S_IAA_MOLECULAR/IAA_TRANSCRIPTOME_A*')
ref2=one('S_IAA_MOLECULAR/IAA_TRANSCRIPTOME_B*')
rows=[]
for tag,ref in [('highlow',ref1),('continuous',ref2)]:
 d=pd.read_table(tag+'.tsv.gz')
 assert len(set(d.subtype))==14
 q=d.groupby('subtype').agg(tests=('PValue','size'),hits=('hit','sum'))
 q=q.join(d.groupby('subtype')[['n_low','n_high'] if tag=='highlow' else ['n']].first())
 save(q.reset_index(),tag+'_QC')
 print(tag,len(d),q.loc['CD8 TEM'].to_dict())
 d=d[d.subtype.eq('CD8 TEM')&d.nonstate].copy()
 m=ref[['gene_id','logFC','FDR_global']].merge(d,on='gene_id',suffixes=['21','17'],validate='1:1')
 m['same']=np.sign(m.logFC21)==np.sign(m.logFC17)
 save(m,tag+'_matched')
 print('matched across models',len(m),spearmanr(m.logFC21,m.logFC17)[0])
 print('ID2',m.loc[m.gene_name=='ID2',['logFC21','logFC17','FDR_global21','FDR_global17']])
 if tag=='highlow':
  sel=m[m.gene_id.isin(old.gene_id)].copy()
  print('original139:',len(sel),sel.same.sum(),sel.hit.sum(),(sel.same&sel.hit).sum())
  save(sel,'original139')
  universe=d[d.gene_name.notna()&~d.gene_name.duplicated(False)]
  al=f[f.gene_symbol.notna()&~f.gene_symbol.duplicated(False)]
  for mode in ['fixed121','new_hits','all_shared']:
   w=universe.merge(al,left_on='gene_name',right_on='gene_symbol',validate='1:1')
   if mode=='fixed121':
    w=w[w.gene_id_x.isin(g.gene_id_x)]
   elif mode=='new_hits':w=w[w.hit]
   print(mode,'id differences',sum(w.gene_id_x!=w.gene_id_y))
   save(w,'Allen_'+mode)
   for variant in ['primary','cellcount_adjusted']:
    y=w['log2FC_CMV_positive_vs_negative_'+variant];sig=w['FDR_'+variant]<.05;ok=w.logFC*y>0
    rows.append(dict(selection=mode,model=variant,n=len(w),same=ok.sum(),allen_sig=sig.sum(),allen_sig_same=(ok&sig).sum(),both_sig=(w.hit&sig).sum(),both_sig_same=(w.hit&sig&ok).sum(),rho=spearmanr(w.logFC,y)[0]))
r=pd.DataFrame(rows);save(r,'concordance');print(r.to_string(index=False))
