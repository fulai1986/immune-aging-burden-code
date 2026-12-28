#!/usr/bin/env python3
"""Descriptive OneK1K-vs-Allen subtype consistency on the frozen 2k panel."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse, stats

out=Path(__file__).resolve().parent
stage=out.parent/'singler_l2_19_2026-11-12'
assert (out/'AUDIT_COMPLETE_v2.json').exists()
labels={
 'CD4 T':['CD4 Naive','CD4 TCM','CD4 TEM','CD4 CTL','CD4 Proliferating','Treg'],
 'CD8 T':['CD8 Naive','CD8 TCM','CD8 TEM','CD8 Proliferating'],
 'B':['B naive','B intermediate','B memory','Plasmablast'],
 'NK':['NK','NK_CD56bright','NK Proliferating'],
 'Monocyte':['CD14 Mono','CD16 Mono']}
all_labels=[x for v in labels.values() for x in v]
idx={x:i for i,x in enumerate(all_labels)}
genes=pd.read_csv(stage/'genes.tsv',sep='\t').gene.astype(str).to_numpy()
assert len(genes)==2000

def add_chunk(x, lab, sums, counts):
    assert x.shape==(len(lab),len(genes))
    ids=np.array([idx.get(z,-1) for z in lab],dtype=np.int32)
    keep=ids>=0
    x=x[keep].tocsr().astype(np.float32)
    ids=ids[keep]
    lib=np.asarray(x.sum(axis=1)).ravel()
    x=x.multiply((10000/np.maximum(lib,1))[:,None]).tocsr()
    x.data=np.log1p(x.data)
    rows=np.arange(len(ids))
    h=sparse.csr_matrix((np.ones(len(ids),dtype=np.float32),(ids,rows)),
                        shape=(len(all_labels),len(ids)))
    sums += np.asarray((h@x).toarray(),dtype=np.float64)
    counts += np.bincount(ids,minlength=len(all_labels))

ref_meta=pd.read_csv(stage/'reference_metadata.tsv.gz',sep='\t',usecols=['label'])
rs=np.zeros((len(all_labels),len(genes)),np.float64); rc=np.zeros(len(all_labels),np.int64)
rf=sorted((stage/'ref_chunks').glob('counts_????.npz'))
assert len(rf)==61
for j,f in enumerate(rf):
    lo=j*20000; hi=min((j+1)*20000,len(ref_meta))
    x=sparse.load_npz(f)
    add_chunk(x,ref_meta.label.iloc[lo:hi].to_numpy(),rs,rc)
assert rc.sum()==len(ref_meta)==1208264

qs=np.zeros_like(rs); qc=np.zeros_like(rc)
qf=sorted((stage/'query_chunks').glob('chunk_????.npz'))
pf=sorted((out/'predictions').glob('fine_????.tsv.gz'))
assert len(qf)==len(pf)==151
for j,(f,p) in enumerate(zip(qf,pf)):
    assert f.stem.split('_')[-1]==p.name.split('_')[-1].split('.')[0]
    x=sparse.load_npz(f)
    m=pd.read_csv(p,sep='\t',usecols=['singleR_fine_label'])
    add_chunk(x,m.singleR_fine_label.to_numpy(),qs,qc)
assert qc.sum()==3621091

rm=rs/rc[:,None]; qm=qs/qc[:,None]
centroids=pd.DataFrame({'gene':np.tile(genes,len(all_labels)),
                        'label':np.repeat(all_labels,len(genes)),
                        'onek_mean_logcp10k':rm.ravel(),
                        'allen_mean_logcp10k':qm.ravel()})
centroids.to_csv(out/'onek_allen_centroids_2k.tsv.gz',sep='\t',index=False,compression='gzip')

rows=[]; cross=[]
for lineage,names in labels.items():
    ix=np.array([idx[z] for z in names])
    # Compare subtype-specific profiles within each lineage to reduce platform-wide offsets.
    rdiff=rm[ix]-rm[ix].mean(axis=0)
    qdiff=qm[ix]-qm[ix].mean(axis=0)
    for a,lab in enumerate(names):
        vals=[]
        for b,ref_lab in enumerate(names):
            rho=stats.spearmanr(qdiff[a],rdiff[b]).statistic
            r=np.corrcoef(qdiff[a],rdiff[b])[0,1]
            vals.append((ref_lab,float(rho),float(r)))
            cross.append({'lineage':lineage,'allen_label':lab,'onek_label':ref_lab,
                          'spearman_specificity':rho,'pearson_specificity':r})
        rank=sorted(vals,key=lambda z:z[1],reverse=True)
        own=next(x for x in vals if x[0]==lab)
        raw=stats.spearmanr(qm[idx[lab]],rm[idx[lab]]).statistic
        rows.append({'lineage':lineage,'label':lab,'onek_cells':int(rc[idx[lab]]),
                     'allen_cells':int(qc[idx[lab]]),
                     'onek_fraction_within_lineage':float(rc[idx[lab]]/rc[ix].sum()),
                     'allen_fraction_within_lineage':float(qc[idx[lab]]/qc[ix].sum()),
                     'raw_profile_spearman':float(raw),
                     'specificity_spearman':own[1],
                     'specificity_pearson':own[2],
                     'nearest_onek_label':rank[0][0],
                     'nearest_onek_spearman':rank[0][1],
                     'same_label_rank':next(i+1 for i,z in enumerate(rank) if z[0]==lab)})
summary=pd.DataFrame(rows)
summary.to_csv(out/'onek_allen_subtype_consistency_2k.tsv',sep='\t',index=False)
pd.DataFrame(cross).to_csv(out/'onek_allen_specificity_cross_2k.tsv',sep='\t',index=False)
manifest={'onek_cells':int(rc.sum()),'allen_target_cells':int(qc.sum()),
          'genes':len(genes),'labels':len(all_labels),
          'same_label_nearest_count':int((summary.same_label_rank==1).sum()),
          'note':'Internal consistency only: same 2k genes were used in SingleR mapping. Composition is descriptive across different cohorts.'}
(out/'CONSISTENCY_2K_COMPLETE.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)
