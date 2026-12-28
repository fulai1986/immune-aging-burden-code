"""Aggregate Allen raw CD8 TEM cell counts to one pseudobulk per donor."""
from pathlib import Path
import gzip
import json

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

ROOT = Path('__WORK__/project/aging')
H5AD = ROOT / 'revision_2026-10-14/02_analysis/scphase_immune_aging_2026-10-26/CD8_T/allen_external/raw/cellxgene_mirror/imm-of-aging_all_cells.cellxgene.h5ad'
MAP = ROOT / 'revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/complete_per_cell_singleR_fine_v2.tsv.gz'
STATE = ROOT / 'revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/02_allen_feature_construction/allen_donor_state_9_raw_AUCell.tsv'
META = ROOT / 'supplementary_data/S_ALLEN_VALIDATION/F_donor_features_burdens_predictions_CMV.tsv'
OUT = Path(__file__).resolve().parent

def decode(arr):
    return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in arr])

def main():
    meta = pd.read_csv(META, sep='\t', usecols=['donor_id','age_years','sex','pool','cmv'])
    meta = meta.loc[meta.age_years.between(40, 89) & meta.cmv.isin(['Positive','Negative'])].copy()
    assert meta.donor_id.is_unique and len(meta) == 223
    assert meta.cmv.value_counts().to_dict() == {'Positive':127, 'Negative':96}
    assert meta.age_years.between(40,89).all()
    meta = meta.sort_values('donor_id').reset_index(drop=True)
    donor_index = {d:i for i,d in enumerate(meta.donor_id)}
    selected = []
    for chunk in pd.read_csv(MAP, sep='\t', usecols=['row_index','donor_id','singleR_fine_label','target_19'],
                             chunksize=500_000):
        keep = chunk.target_19 & chunk.singleR_fine_label.eq('CD8 TEM') & chunk.donor_id.isin(donor_index)
        selected.append(chunk.loc[keep, ['row_index','donor_id']])
    cells = pd.concat(selected, ignore_index=True).sort_values('row_index').reset_index(drop=True)
    assert cells.row_index.is_unique and len(cells) > 200_000
    counts = cells.donor_id.value_counts().reindex(meta.donor_id, fill_value=0)
    assert counts.min() >= 20
    state = pd.read_csv(STATE,sep='\t')
    state = state[state.feature.eq('CD8_TEM__cytotoxicity')].set_index('donor_id')
    assert (counts.to_numpy() == state.loc[meta.donor_id,'n_cells'].to_numpy()).all()
    meta.insert(0,'sample_id',['CD8_TEM_'+d for d in meta.donor_id])
    meta['n_cells'] = counts.to_numpy(dtype=int)
    rows = cells.row_index.to_numpy(np.int64)
    groups = cells.donor_id.map(donor_index).to_numpy(np.int32)

    with h5py.File(H5AD, 'r') as h:
        raw = h['raw/X']
        shape = tuple(raw.attrs['shape'])
        assert shape[0] > rows[-1] and shape[1] == 18063
        genes = pd.DataFrame({'gene_id':decode(h['raw/var/gene_ids'][:]),
                              'gene_symbol':decode(h['raw/var/gene_symbols'][:])})
        assert genes.gene_id.is_unique and genes.gene_symbol.is_unique
        ptr = raw['indptr'][:]
        assert len(ptr) == shape[0] + 1
        # Read only stretches containing selected cells; cap each stretch at 3,000 rows.
        cuts = [0]
        for i in range(1,len(rows)):
            if rows[i] - rows[i-1] > 101 or rows[i] - rows[cuts[-1]] >= 3000:
                cuts.append(i)
        cuts.append(len(rows))
        pb = np.zeros((len(meta),shape[1]), dtype=np.int64)
        for b,(l,r) in enumerate(zip(cuts[:-1],cuts[1:]),1):
            start, stop = int(rows[l]), int(rows[r-1])+1
            a,z = int(ptr[start]), int(ptr[stop])
            values = raw['data'][a:z]
            if not (np.isfinite(values).all() and (values >= 0).all() and
                    (values == np.floor(values)).all()):
                raise ValueError(f'Non-integer/negative counts in block {b}')
            mat = sparse.csr_matrix((values.astype(np.int64), raw['indices'][a:z],
                                     ptr[start:stop+1] - a), shape=(stop-start,shape[1]))
            selected_mat = mat[rows[l:r]-start]
            membership = sparse.csr_matrix((np.ones(r-l,dtype=np.int64),
                         (groups[l:r],np.arange(r-l))),shape=(len(meta),r-l))
            aggregated = (membership @ selected_mat).tocoo()
            pb[aggregated.row,aggregated.col] += aggregated.data
            if b % 100 == 0 or b == len(cuts)-1:
                print(f'raw count blocks {b}/{len(cuts)-1}', flush=True)
    assert (pb >= 0).all() and (pb.sum(axis=1)>0).all()
    meta['library_size'] = pb.sum(axis=1)
    meta.to_csv(OUT/'samples.tsv',sep='\t',index=False)
    genes.to_csv(OUT/'genes.tsv',sep='\t',index=False)
    with gzip.open(OUT/'counts_genes_by_donor.mtx.gz','wb') as fh:
        mmwrite(fh,sparse.coo_matrix(pb.T),field='integer')
    qc = {'cohort':'Allen','subtype':'CD8 TEM','annotation':'frozen SingleR fine label, target_19',
          'age_range':[40,89], 'n_donors':len(meta),'n_cmv_positive':int((meta.cmv=='Positive').sum()),
          'n_cmv_negative':int((meta.cmv=='Negative').sum()), 'n_cells':len(cells),
          'min_cells_per_donor':int(meta.n_cells.min()),'median_cells_per_donor':float(meta.n_cells.median()),
          'n_pools':int(meta.pool.nunique()), 'n_genes':len(genes),
          'count_layer':'raw/X', 'total_umi':int(pb.sum())}
    (OUT/'input_qc.json').write_text(json.dumps(qc,indent=2)+'\n')
    print(json.dumps(qc,indent=2),flush=True)

if __name__=='__main__':
    main()
