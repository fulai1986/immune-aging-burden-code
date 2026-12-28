#!/usr/bin/env python3
"""Freeze Seurat broad gates and stage full OneK1K other-T outgroup cells."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

out=Path(__file__).resolve().parent
base=out.parent
staged=base/'singler_l2_19_2026-11-12'
onek=Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
broad_source=base/'complete_per_cell_mapping.tsv.gz'
genes=pd.read_csv(staged/'genes.tsv',sep='\t').gene.astype(str)
assert len(genes)==2000 and genes.is_unique
assert (staged/'STAGE_MANIFEST.json').exists() and (staged/'ALLEN_STAGE_MANIFEST.json').exists()
out.joinpath('broad_chunks').mkdir(parents=True,exist_ok=True)
assert (base/'MAPPING_AUDIT_COMPLETE.txt').exists()
cols=['row_index','donor_id','broad_label','broad_score']
b=pd.read_csv(broad_source,sep='\t',usecols=cols,dtype={'donor_id':str})
assert len(b)==3758514 and b.row_index.equals(pd.Series(np.arange(len(b))))
assert b.broad_label.value_counts().to_dict()=={'T':2300954,'NK':595434,'B':456005,'Monocyte':367215,'Other':38906}
for j,start in enumerate(range(0,len(b),25000)):
    p=out/'broad_chunks'/f'chunk_{j:04d}.tsv.gz'
    q=b.iloc[start:start+25000]
    if p.exists():
        z=pd.read_csv(p,sep='\t',usecols=['row_index'])
        assert len(z)==len(q) and z.row_index.iloc[0]==start
        continue
    tmp=p.with_suffix('.partial.gz')
    assert not tmp.exists()
    q.to_csv(tmp,sep='\t',index=False,compression='gzip')
    tmp.rename(p)
print('BROAD_GATE_CHUNKS_COMPLETE',flush=True)
del b
a=ad.read_h5ad(onek,backed='r')
syms=pd.Index(a.var.feature_name.astype(str)); first=~syms.duplicated(keep='first')
loc=pd.Series(np.flatnonzero(first),index=syms[first]); gcols=loc.loc[genes].to_numpy()
label=a.obs['predicted.celltype.l2'].astype(str).to_numpy()
donor=a.obs['donor_id'].astype(str).to_numpy()
mask=np.isin(label,['MAIT','gdT','dnT'])
rows=np.flatnonzero(mask)
assert len(rows)==29581 and len(set(donor[rows]))==981
mp=out/'other_t_metadata.tsv.gz'; xp=out/'other_t_counts.npz'
if not mp.exists() and not xp.exists():
    parts=[]
    for start in range(0,a.n_obs,25000):
        end=min(start+25000,a.n_obs)
        local=np.flatnonzero(mask[start:end])
        if len(local):
            parts.append(a.X[start:end,:][:,gcols].tocsr()[local,:].astype(np.float32))
    x=sparse.vstack(parts,format='csr')
    assert x.shape==(29581,2000)
    assert np.all(np.equal(x.data,np.round(x.data)))
    tx=xp.with_suffix('.partial.npz');tm=mp.with_suffix('.partial.gz')
    assert not tx.exists() and not tm.exists()
    sparse.save_npz(tx,x,compressed=True)
    pd.DataFrame({'row_index':rows,'donor_id':donor[rows],'label':'Other T','source_l2':label[rows]}).to_csv(tm,sep='\t',index=False,compression='gzip')
    tx.rename(xp);tm.rename(mp)
else:
    assert mp.exists() and xp.exists() and sparse.load_npz(xp).shape==(29581,2000)
a.file.close()
manifest={'broad_source':str(broad_source),'allen_cells':3758514,'broad_counts':{'T':2300954,'NK':595434,'B':456005,'Monocyte':367215,'Other':38906},
          'onek_reference_source':str(onek),'target_labels':19,'other_t_outgroup_cells':29581,
          'genes':2000,'note':'Existing Seurat broad labels fixed; SingleR fine labels only; Other T is an exclusion gate.'}
p=out/'PREPARE_MANIFEST.json'
assert not p.exists()
p.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print('PREPARE_COMPLETE',flush=True)
