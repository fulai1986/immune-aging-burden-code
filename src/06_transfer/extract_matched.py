"""All selected Allen cells: exact UMI depth match, resumable 1000-raw-row blocks."""
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import io, sparse

ROOT = Path('__WORK__/project')
BASE = ROOT / 'aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/02_allen_feature_construction'
H5 = ROOT / 'aging/revision_2026-10-14/02_analysis/scphase_immune_aging_2026-10-26/CD8_T/allen_external/raw/cellxgene_mirror/imm-of-aging_all_cells.cellxgene.h5ad'
OUT = ROOT / 'aging/revision_2026-12-04/02_analysis/allen_depthmatched_full'
BLOCKDIR = OUT / 'blocks'
BLOCKDIR.mkdir(parents=True, exist_ok=True)
BLOCK_SIZE = 1000
SEED = 20261204

meta = pd.read_csv(BASE / 'allen_state_9_selected_cells.tsv.gz', sep='\t')
assert len(meta) == 2512933 and meta.row_index.is_monotonic_increasing and meta.row_index.is_unique
feat = pd.read_csv(BASE / 'allen_feature_to_shared.tsv', sep='\t')
shared = np.full(len(feat), -1, dtype=np.int32)
valid = feat.shared_index.notna().to_numpy()
shared[feat.loc[valid, 'feature_column'].to_numpy(dtype=int)] = feat.loc[valid, 'shared_index'].to_numpy(dtype=np.int32)
genes = pd.read_csv(BASE / 'shared_gene_universe.tsv', sep='\t').gene_symbol.tolist()
assert len(genes) == 17613
targets = pd.read_csv(BASE / 'depth_match_sensitivity/depth_targets.tsv', sep='\t').set_index('subtype').onek_target_common_umi.to_dict()
membership = pd.read_csv(BASE / 'state_9_gene_membership.tsv', sep='\t')
gene_idx = {g:i for i,g in enumerate(genes)}
relevant = {s:np.array([gene_idx[g] for g in x.gene_symbol.unique()],dtype=np.int32)
            for s,x in membership.groupby('subtype')}
selected = meta.row_index.to_numpy(dtype=np.int64)
manifest = OUT / 'extract_blocks.jsonl'

with h5py.File(H5, 'r') as h, manifest.open('a') as log:
    x = h['raw/X']
    ptr = x['indptr']
    nrows = len(ptr)-1
    assert nrows == 3758514
    done = 0
    for start in range(0,nrows,BLOCK_SIZE):
        end = min(start+BLOCK_SIZE,nrows)
        left = int(np.searchsorted(selected,start))
        right = int(np.searchsorted(selected,end))
        if left == right:
            continue
        block = start // BLOCK_SIZE
        stem = BLOCKDIR / f'block_{block:04d}'
        matrix_path = Path(str(stem)+'.mtx')
        meta_path = Path(str(stem)+'.tsv.gz')
        qc_path = Path(str(stem)+'_gene_qc.tsv.gz')
        if matrix_path.exists() and meta_path.exists() and qc_path.exists():
            done += right-left
            continue
        t0 = time.perf_counter()
        m = meta.iloc[left:right].copy()
        p = ptr[start:end+1]
        ix = x['indices'][int(p[0]):int(p[-1])]
        val = x['data'][int(p[0]):int(p[-1])]
        offsets = p - p[0]
        rr, cc, vv = [], [], []
        before_umi, after_umi = [], []
        before_detected, after_detected = [], []
        gene_qc = {}
        rng = np.random.default_rng(SEED + start)
        for col,row in enumerate(m.itertuples(index=False)):
            j = int(row.row_index)-start
            sl = slice(int(offsets[j]),int(offsets[j+1]))
            g = shared[ix[sl]]
            keep = g >= 0
            g = g[keep]
            raw = val[sl][keep]
            count = np.rint(raw).astype(np.int64)
            if not np.allclose(count,raw):
                raise ValueError(f'non-integer raw count at row {row.row_index}')
            total = int(count.sum())
            target = min(total,int(targets[row.subtype]))
            sampled = rng.multivariate_hypergeometric(count,target) if target < total else count
            nz = sampled > 0
            rr.extend(g[nz].tolist())
            cc.extend([col]*int(nz.sum()))
            vv.extend(sampled[nz].tolist())
            before_umi.append(total)
            after_umi.append(int(sampled.sum()))
            before_detected.append(len(g))
            after_detected.append(int(nz.sum()))
            # Restrict per-gene QC to this subtype's locked module genes.
            rel = relevant[row.subtype]
            if np.all(g[:-1] <= g[1:]):
                pos = np.searchsorted(g,rel)
                hit = (pos < len(g))
                hit[hit] &= g[pos[hit]] == rel[hit]
                after_hit = np.zeros(len(rel),dtype=bool)
                after_hit[hit] = sampled[pos[hit]] > 0
            else:
                hit = np.isin(rel,g)
                after_hit = np.isin(rel,g[nz])
            for gene,was_present,is_present in zip(rel,hit,after_hit):
                key=(row.subtype,int(gene))
                if key not in gene_qc:
                    gene_qc[key]=[0,0,0]
                q=gene_qc[key]
                q[0]+=1
                q[1]+=int(was_present)
                q[2]+=int(is_present)
        assert np.array_equal(np.array(after_umi),np.minimum(before_umi,m.subtype.map(targets).to_numpy()))
        assert np.all(np.array(after_detected)<=np.array(before_detected))
        mat = sparse.coo_matrix((vv,(rr,cc)),shape=(len(genes),len(m))).tocsr()
        assert np.array_equal(np.asarray(mat.sum(axis=0)).ravel(),np.array(after_umi))
        m['common_umi_before']=before_umi
        m['common_umi_after']=after_umi
        m['n_genes_detected_before']=before_detected
        m['n_genes_detected_after']=after_detected
        qc = pd.DataFrame([{'subtype':s,'gene_symbol':genes[i],
                            'n_cells':v[0],'detected_before':v[1],'detected_after':v[2]}
                           for (s,i),v in gene_qc.items()])
        tmp_matrix = Path(str(matrix_path)+'.partial')
        tmp_meta = Path(str(meta_path)+'.partial')
        tmp_qc = Path(str(qc_path)+'.partial')
        io.mmwrite(tmp_matrix,mat)
        m.to_csv(tmp_meta,sep='\t',index=False,compression='gzip')
        qc.to_csv(tmp_qc,sep='\t',index=False,compression='gzip')
        os.replace(tmp_matrix,matrix_path)
        os.replace(tmp_meta,meta_path)
        os.replace(tmp_qc,qc_path)
        row={'block':block,'start':start,'end':end,'n_cells':len(m),'n_nz':int(mat.nnz),
             'matched_mtx_bytes':matrix_path.stat().st_size,'seconds':time.perf_counter()-t0,
             'n_below_881_before':int((m.n_genes_detected_before<881).sum()),
             'n_below_881_after':int((m.n_genes_detected_after<881).sum())}
        log.write(json.dumps(row)+'\n')
        log.flush()
        done += len(m)
        if block % 100 == 0:
            print(f'block={block} selected_done={done} seconds={row["seconds"]:.2f}',flush=True)
    print(f'EXTRACT COMPLETE selected={done}',flush=True)
