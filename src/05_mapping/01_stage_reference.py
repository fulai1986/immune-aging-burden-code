#!/usr/bin/env python3
"""Stage all OneK1K cells from the 19 age-analysis L2 subtypes, without sampling."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

out = Path(__file__).resolve().parent
base = out.parent
onek = Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
lineages = Path('__WORK__/project/aging/revision_2026-10-14/02_analysis/muscat_cnmf_immune_remodeling_2026-10-24/inputs/onek_l2_lineage_map.tsv')
panel = base / 'singler_fullL2_aggr_sensitivity_2026-11-12/hvg2000.tsv'
shared = base / 'broad_pilot_cap10/shared_genes.tsv'
out.joinpath('ref_chunks').mkdir(parents=True, exist_ok=True)
taxonomy = pd.read_csv(lineages, sep='\t')
labels = taxonomy.loc[taxonomy.main_five_lineage.eq(1), 'source_label'].tolist()
assert len(labels) == 19 and len(set(labels)) == 19
genes = pd.read_csv(panel, sep='\t').gene.astype(str)
common = set(pd.read_csv(shared, sep='\t').gene.astype(str))
assert len(genes) == 2000 and genes.is_unique and set(genes).issubset(common)
gpath = out / 'genes.tsv'
if not gpath.exists(): genes.to_csv(gpath, sep='\t', index=False)
else: assert pd.read_csv(gpath, sep='\t').gene.astype(str).equals(genes)
a = ad.read_h5ad(onek, backed='r')
syms = pd.Index(a.var.feature_name.astype(str))
first = ~syms.duplicated(keep='first')
loc = pd.Series(np.flatnonzero(first), index=syms[first])
cols = loc.loc[genes].to_numpy()
meta = a.obs[['donor_id', 'predicted.celltype.l2']].copy().reset_index(drop=True)
meta.insert(0, 'row_index', np.arange(a.n_obs, dtype=np.int64))
meta = meta.loc[meta['predicted.celltype.l2'].isin(labels)].copy()
meta = meta.rename(columns={'predicted.celltype.l2': 'label'})
assert len(meta) == 1208264 and meta.donor_id.nunique() == 981
assert set(meta.label) == set(labels)
mpath = out / 'reference_metadata.tsv.gz'
if not mpath.exists(): meta.to_csv(mpath, sep='\t', index=False, compression='gzip')
else: assert mpath.stat().st_size > 0
step = 20000
for j, start in enumerate(range(0, len(meta), step)):
    end = min(start + step, len(meta))
    p = out / 'ref_chunks' / f'counts_{j:04d}.npz'
    if p.exists():
        assert sparse.load_npz(p).shape == (end-start, len(genes))
        print('SKIP', j, end, flush=True)
        continue
    rows = meta.row_index.iloc[start:end].to_numpy()
    # h5py sparse indexing is robust for a contiguous span; take selected rows after read.
    lo, hi = int(rows[0]), int(rows[-1]) + 1
    x = a.X[lo:hi, :][:, cols].tocsr()[rows-lo, :].astype(np.float32)
    assert x.shape == (end-start, len(genes))
    assert np.all(np.equal(x.data, np.round(x.data)))
    tmp = p.with_suffix('.partial.npz')
    assert not tmp.exists()
    sparse.save_npz(tmp, x, compressed=True)
    tmp.rename(p)
    print('DONE', j, end, 'nnz', x.nnz, flush=True)
manifest = {'reference': str(onek), 'reference_cells': len(meta),
            'reference_donors': int(meta.donor_id.nunique()),
            'label_counts': meta.label.value_counts().to_dict(),
            'genes': len(genes), 'gene_panel': str(panel), 'chunks': j+1,
            'note': 'All cells in the 19 L2 age-composition subtypes; no cell sampling'}
p = out / 'STAGE_MANIFEST.json'
assert not p.exists()
p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
a.file.close()
print('STAGE_COMPLETE', flush=True)
