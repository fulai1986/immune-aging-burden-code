#!/usr/bin/env python3
"""Build full-UMI donor x subtype pseudobulks for continuous OOF IAA analysis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import h5py
from scipy import sparse

OUT = Path(__file__).resolve().parent
H5AD = Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
IAA_PATH = Path('__WORK__/onek/results/aucell_l2/age_prediction_12composition_9state/xgboost_acceleration/donor_xgboost_immune_age_acceleration.tsv')
CHUNK_CELLS = 5000
MIN_CELLS = 20
# Original 19 OneK1K L2 analysis annotations used in the High-vs-Low workflow.
SUBTYPES = [
    'B intermediate','B memory','B naive','CD14 Mono','CD16 Mono','CD4 CTL',
    'CD4 Naive','CD4 Proliferating','CD4 TCM','CD4 TEM','CD8 Naive',
    'CD8 Proliferating','CD8 TCM','CD8 TEM','NK','NK Proliferating',
    'NK_CD56bright','Plasmablast','Treg'
]

def decode(node):
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:] if node.dtype.kind in 'OS' else node[:]
    categories = decode(node['categories'])
    codes = node['codes'][:]
    return np.where(codes >= 0, categories[np.maximum(codes, 0)], 'NA')

def safe_name(x):
    return ''.join(c if c.isalnum() else '_' for c in x)

iaa = pd.read_csv(IAA_PATH, sep='\t')
assert iaa.donor_id.is_unique
assert iaa[['donor_id','immune_age_acceleration','age']].notna().all().all()
iaa['donor_id'] = iaa.donor_id.astype(str)
iaa['IAA10'] = pd.to_numeric(iaa.immune_age_acceleration) / 10.0
iaa_map = iaa.set_index('donor_id')

with h5py.File(H5AD, 'r') as f:
    donor = decode(f['obs/donor_id']).astype(str)
    subtype = decode(f['obs/predicted.celltype.l2']).astype(str)
    age = pd.to_numeric(pd.Series(decode(f['obs/age'])), errors='coerce').to_numpy()
    sex = decode(f['obs/sex']).astype(str)
    pool = decode(f['obs/pool_number']).astype(str)
    gene_id = decode(f['var/_index']).astype(str)
    gene_name = decode(f['var/feature_name']).astype(str)
    n_cells, n_genes = map(int, f['X'].attrs.get('shape', (len(donor), len(gene_id))))
    assert len(donor) == len(subtype) == len(age) == len(sex) == len(pool) == n_cells
    assert len(gene_id) == len(gene_name) == n_genes and len(set(gene_id)) == n_genes
    assert set(SUBTYPES).issubset(set(subtype))

    obs = pd.DataFrame({'donor_id':donor, 'subtype':subtype, 'age':age, 'sex':sex, 'pool':pool})
    obs = obs[obs.donor_id.isin(iaa_map.index) & obs.subtype.isin(SUBTYPES)]
    cov_qc = obs.groupby('donor_id').agg(age_n=('age','nunique'),sex_n=('sex','nunique'),pool_n=('pool','nunique'))
    assert (cov_qc[['age_n','sex_n','pool_n']] == 1).all().all(), 'Donor-level covariates vary across cells'
    counts_by_ds = obs.groupby(['donor_id','subtype'], sort=True).size().rename('n_cells').reset_index()
    counts_by_ds = counts_by_ds[counts_by_ds.n_cells >= MIN_CELLS].copy()
    counts_by_ds = counts_by_ds.merge(obs.drop_duplicates('donor_id')[['donor_id','age','sex','pool']], on='donor_id', validate='many_to_one')
    counts_by_ds = counts_by_ds.merge(iaa[['donor_id','immune_age_acceleration','IAA10']], on='donor_id', validate='many_to_one')

    feasibility = []
    model_subtypes = []
    for st in SUBTYPES:
        d = counts_by_ds[counts_by_ds.subtype.eq(st)].copy()
        if len(d):
            d['pool'] = d.pool.astype(str)
            design = pd.get_dummies(d[['IAA10','age','sex','pool']], columns=['sex','pool'], drop_first=True, dtype=float)
            design.insert(0, 'Intercept', 1.0)
            rank = int(np.linalg.matrix_rank(design.to_numpy(float)))
            ncol = design.shape[1]
            resid = len(d) - rank
            n_pool = d.pool.nunique()
        else:
            rank=ncol=resid=n_pool=0
        full_rank = rank == ncol
        eligible = full_rank and resid >= 20
        reason = 'eligible' if eligible else ('no donor-subtype samples reached >=20 cells' if not len(d) else ('rank-deficient design' if not full_rank else 'residual df <20'))
        feasibility.append({'subtype':st,'n_pseudobulk':len(d),'n_donors':d.donor_id.nunique(),'n_pools':n_pool,
                            'design_columns':ncol,'design_rank':rank,'residual_df':resid,'model_eligible':eligible,'status':reason})
        if eligible: model_subtypes.append(st)

    fqc = pd.DataFrame(feasibility)
    fqc.to_csv(OUT/'subtype_feasibility.tsv', sep='\t', index=False)
    manifest = counts_by_ds[counts_by_ds.subtype.isin(model_subtypes)].copy()
    manifest['sample_id'] = np.arange(len(manifest), dtype=np.int32)
    manifest.to_csv(OUT/'eligible_donor_subtype_samples.tsv', sep='\t', index=False)
    pd.DataFrame({'gene_id':gene_id,'gene_name':gene_name}).to_csv(OUT/'gene_annotation.tsv', sep='\t', index=False)

    sample_map = {(r.donor_id,r.subtype):int(r.sample_id) for r in manifest.itertuples(index=False)}
    sample_idx = np.fromiter((sample_map.get((d,s),-1) for d,s in zip(donor,subtype)),dtype=np.int32,count=n_cells)
    expected_cells = manifest.n_cells.to_numpy(np.int64)
    actual_cells = np.bincount(sample_idx[sample_idx>=0], minlength=len(manifest))
    assert np.array_equal(expected_cells, actual_cells), 'Manifest/cell-label count mismatch'

    tmp = OUT/'pseudobulk_counts_working.int32'
    acc = np.memmap(tmp, mode='w+', dtype=np.int32, shape=(len(manifest),n_genes))
    acc[:] = 0
    expected_umis = np.zeros(len(manifest), dtype=np.int64)
    ptr=f['X/indptr'][:]
    assert len(ptr)==n_cells+1 and ptr[-1]==len(f['X/data'])==len(f['X/indices'])
    selected=0
    for start in range(0,n_cells,CHUNK_CELLS):
        end=min(start+CHUNK_CELLS,n_cells)
        local=np.flatnonzero(sample_idx[start:end]>=0)
        if not len(local): continue
        a,b=int(ptr[start]),int(ptr[end])
        data=f['X/data'][a:b]
        indices=f['X/indices'][a:b]
        if not np.isfinite(data).all() or (data<0).any() or not np.equal(data,np.floor(data)).all():
            raise ValueError(f'Invalid raw count values in cells {start}:{end}')
        chunk=sparse.csr_matrix((data.astype(np.int64),indices.astype(np.int32),ptr[start:end+1]-a),shape=(end-start,n_genes))[local]
        gids=sample_idx[start:end][local]
        np.add.at(expected_umis,gids,np.asarray(chunk.sum(axis=1)).ravel().astype(np.int64))
        unique,inverse=np.unique(gids,return_inverse=True)
        selector=sparse.csr_matrix((np.ones(len(local),dtype=np.int64),(inverse,np.arange(len(local)))),shape=(len(unique),len(local)))
        grouped=(selector@chunk).tocsr()
        for j,gid in enumerate(unique):
            lo,hi=grouped.indptr[j:j+2]
            cols=grouped.indices[lo:hi]
            vals=grouped.data[lo:hi]
            if len(vals) and int(vals.max())>np.iinfo(np.int32).max:
                raise OverflowError(f'Count exceeds int32 in sample {gid}')
            acc[gid,cols] += vals.astype(np.int32)
        selected += len(local)
        if end % 200000 < CHUNK_CELLS:
            print(f'Scanned {end:,}/{n_cells:,} cells; aggregated {selected:,}', flush=True)
    assert selected == int(expected_cells.sum())
    observed_umis=np.asarray(acc.sum(axis=1),dtype=np.int64)
    assert np.array_equal(expected_umis,observed_umis), 'Pseudobulk UMI sums differ from cell-wise sums'
    assert (observed_umis>0).all()
    manifest['library_size']=observed_umis
    manifest.to_csv(OUT/'eligible_donor_subtype_samples.tsv',sep='\t',index=False)
    count_dir=OUT/'pseudobulk_counts'
    for st, part in manifest.groupby('subtype',sort=False):
        ids=part.sample_id.to_numpy()
        target=count_dir/f'{safe_name(st)}.int32.bin'
        np.asarray(acc[ids,:],dtype=np.int32).tofile(target)
        print(f'Wrote {st}: {len(ids)} samples x {n_genes} genes',flush=True)
    acc.flush(); del acc; tmp.unlink()

qc={'source_h5ad':str(H5AD),'source_IAA':str(IAA_PATH),'IAA_donors':int(iaa.donor_id.nunique()),
    'IAA_measure':'immune_age_acceleration; IAA10 = IAA/10','annotation_L2_count':len(SUBTYPES),
    'min_cells_per_donor_subtype':MIN_CELLS,'model_eligible_subtypes':model_subtypes,
    'n_model_eligible_subtypes':len(model_subtypes),'n_donor_subtype_pseudobulks':len(manifest),
    'donors_with_any_model_eligible_subtype':int(manifest.donor_id.nunique()),'n_genes_in_source':n_genes,
    'n_cells_aggregated':selected,'total_umis_aggregated':int(observed_umis.sum()),
    'cell_count_manifest_match':True,'pseudobulk_umi_matches_cell_sums':True}
(OUT/'pseudobulk_qc.json').write_text(json.dumps(qc,indent=2)+'\n')
print(json.dumps(qc,indent=2))
