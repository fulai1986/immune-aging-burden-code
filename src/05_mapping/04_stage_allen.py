#!/usr/bin/env python3
"""Stage every Allen cell for the fixed 19-label SingleR mapping."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

out = Path(__file__).resolve().parent
source = Path('__WORK__/project/aging/revision_2026-10-14/02_analysis/scphase_immune_aging_2026-10-26/CD8_T/allen_external/raw/cellxgene_mirror/imm-of-aging_all_cells.cellxgene.h5ad')
genes = pd.read_csv(out / 'genes.tsv', sep='\t').gene.astype(str)
assert len(genes) == 2000 and genes.is_unique
a = ad.read_h5ad(source, backed='r')
assert a.n_obs == 3758514 and a.raw.shape[0] == a.n_obs
syms = pd.Index(a.raw.var.gene_symbols.astype(str))
cols = syms.get_indexer(genes)
assert len(cols) == 2000 and (cols >= 0).all()
meta = a.obs[['donor_id','AIFI_L1','AIFI_L2','AIFI_L3','sample.subjectAgeAtDraw']].copy().reset_index(drop=True)
meta.insert(0, 'row_index', np.arange(a.n_obs, dtype=np.int64))
assert meta.donor_id.nunique() == 234 and not meta[['donor_id','AIFI_L1']].isna().any().any()
qdir = out / 'query_chunks'
qdir.mkdir(parents=True, exist_ok=True)
step = 25000
for j, start in enumerate(range(0, a.n_obs, step)):
    end = min(start + step, a.n_obs)
    stem = f'chunk_{j:04d}'
    pm = qdir / f'{stem}.tsv.gz'
    px = qdir / f'{stem}.npz'
    if pm.exists() and px.exists():
        assert sparse.load_npz(px).shape == (end-start, 2000)
        assert len(pd.read_csv(pm, sep='\t', usecols=['row_index'])) == end-start
        print('SKIP', j, end, flush=True)
        continue
    assert not pm.exists() and not px.exists(), f'Incomplete chunk {j}; inspect before resuming'
    x = a.raw.X[start:end, :][:, cols].tocsr().astype(np.float32)
    assert x.shape == (end-start, 2000)
    assert np.all(np.equal(x.data, np.round(x.data)))
    tx = px.with_suffix('.partial.npz')
    tm = pm.with_suffix('.partial.gz')
    assert not tx.exists() and not tm.exists()
    sparse.save_npz(tx, x, compressed=True)
    meta.iloc[start:end].to_csv(tm, sep='\t', index=False, compression='gzip')
    tx.rename(px)
    tm.rename(pm)
    print('DONE', j, end, 'nnz', x.nnz, flush=True)
manifest = {'query':str(source),'cells':int(a.n_obs),'donors':int(meta.donor_id.nunique()),
            'genes':len(genes),'chunks':j+1,'chunk_size':step,
            'note':'All Allen cells staged; AIFI columns retained for audit, not target labels'}
p = out / 'ALLEN_STAGE_MANIFEST.json'
assert not p.exists()
p.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
a.file.close()
print('ALLEN_STAGE_COMPLETE',flush=True)
