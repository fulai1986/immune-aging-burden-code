#!/usr/bin/env python3
"""Aggregate frozen OneK1K L2 labels into donor-level counts for the 12 locked features."""
import csv
from pathlib import Path
import h5py
import numpy as np

H5AD = Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
OUT = Path(__file__).resolve().parent / 'onek1k_composition_12_donor_counts.tsv'
LINEAGES = {
    'CD4_T': ['CD4 Naive','CD4 TCM','CD4 TEM','CD4 CTL','CD4 Proliferating','Treg'],
    'CD8_T': ['CD8 Naive','CD8 TCM','CD8 TEM','CD8 Proliferating'],
    'NK': ['NK','NK_CD56bright','NK Proliferating'],
    'B_lineage': ['B naive','B intermediate','B memory','Plasmablast'],
    'Monocytes': ['CD14 Mono','CD16 Mono'],
}

def decode_cat(group):
    categories = [x.decode() if isinstance(x, bytes) else str(x) for x in group['categories'][:]]
    codes = group['codes'][:]
    out = np.full(codes.shape[0], '', dtype=object)
    valid = codes >= 0
    out[valid] = np.asarray(categories, dtype=object)[codes[valid]]
    return out

with h5py.File(H5AD, 'r') as f:
    obs = f['obs']
    donor = decode_cat(obs['donor_id'])
    label = decode_cat(obs['predicted.celltype.l2'])
    sex = decode_cat(obs['sex'])
    pool = decode_cat(obs['pool_number'])
    age = obs['age'][:].astype(float)

# Stable donor order and donor metadata from the first cell.
donors = sorted(set(donor) - {''})
didx = {d:i for i,d in enumerate(donors)}
labels = sorted(set(label) - {''})
lidx = {x:i for i,x in enumerate(labels)}
valid = (donor != '') & (label != '')
flat = np.fromiter((didx[d]*len(labels)+lidx[l] for d,l in zip(donor[valid],label[valid])), dtype=np.int64, count=int(valid.sum()))
counts = np.bincount(flat, minlength=len(donors)*len(labels)).reshape(len(donors),len(labels))
meta = {}
for d,a,s,p in zip(donor,age,sex,pool):
    if d and d not in meta:
        meta[d] = (a,s,p)
SUBTYPES = {
    'CD4_Naive':'CD4 Naive','CD4_TCM':'CD4 TCM','CD4_TEM':'CD4 TEM','CD4_CTL':'CD4 CTL',
    'CD4_Proliferating':'CD4 Proliferating','Treg':'Treg','CD8_Naive':'CD8 Naive',
    'CD8_TCM':'CD8 TCM','CD8_TEM':'CD8 TEM','CD8_Proliferating':'CD8 Proliferating',
    'NK_main':'NK','NK_CD56bright':'NK_CD56bright','NK_Proliferating':'NK Proliferating',
    'B_naive':'B naive','B_intermediate':'B intermediate','B_memory':'B memory',
    'Plasmablast':'Plasmablast','CD14_Mono':'CD14 Mono','CD16_Monocytes':'CD16 Mono'
}
fields = ['donor_id','age_years','sex','pool','n_all_cells'] + ['n_'+k for k in LINEAGES] + ['n_'+k for k in SUBTYPES]
with OUT.open('w', newline='') as h:
    w=csv.DictWriter(h,fieldnames=fields,delimiter='\t'); w.writeheader()
    for i,d in enumerate(donors):
        row={'donor_id':d,'age_years':meta[d][0], 'sex':meta[d][1], 'pool':meta[d][2], 'n_all_cells':int(counts[i].sum())}
        by_label={lab:int(counts[i,j]) for lab,j in lidx.items()}
        for lineage, members in LINEAGES.items():
            row['n_'+lineage]=sum(by_label.get(x,0) for x in members)
        for key,lab in SUBTYPES.items():
            row['n_'+key]=by_label.get(lab,0)
        w.writerow(row)
print(f'{len(donors)} donors; {int(valid.sum()):,} labeled cells; wrote {OUT}')
