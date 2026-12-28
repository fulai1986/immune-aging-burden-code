#!/usr/bin/env python3
"""Freeze the nine requested state features and mapped cells for AUCell transfer."""
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ONEK = Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')
MAPPING = OUT.parent / 'complete_per_cell_singleR_fine_v2.tsv.gz'
SUBTYPES = ['CD4 Naive', 'CD4 TCM', 'Treg', 'CD8 Naive', 'CD8 TEM', 'NK']

def decode(obj):
    if isinstance(obj, h5py.Group):
        cats = np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in obj['categories'][:]], dtype=object)
        codes = obj['codes'][:]
        values = np.full(len(codes), '', dtype=object)
        valid = codes >= 0
        values[valid] = cats[codes[valid]]
        return values
    return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in obj[:]], dtype=object)

def main():
    defs = pd.read_csv(OUT/'allen_state_9_locked_definition.tsv', sep='\t')
    assert len(defs) == 9 and set(defs.subtype) == set(SUBTYPES)
    membership = pd.read_table(OUT / "state_9_gene_membership.tsv")
    assert set(membership.feature) == set(defs.candidate_id)
    target = OUT / "shared_gene_universe.tsv"
    genes = set(pd.read_csv(target,sep='\t').gene_symbol)
    assert set(membership.gene_symbol).issubset(genes)
    allen = pd.read_csv(MAPPING,sep='\t',usecols=['row_index','donor_id','singleR_fine_label','target_19'],dtype={'donor_id':str})
    allen = allen.loc[allen.target_19 & allen.singleR_fine_label.isin(SUBTYPES), ['row_index','donor_id','singleR_fine_label']].rename(columns={'singleR_fine_label':'subtype'})
    allen.to_csv(OUT/'allen_state_9_selected_cells.tsv.gz',sep='\t',index=False,compression='gzip')
    with h5py.File(ONEK) as h:
        labels = decode(h['obs']['predicted.celltype.l2'])
        donors = decode(h['obs']['donor_id'])
    mask = np.isin(labels,SUBTYPES)
    onek = pd.DataFrame({'row_index':np.flatnonzero(mask),'donor_id':donors[mask],'subtype':labels[mask]})
    onek.to_csv(OUT/'onek_state_9_selected_cells.tsv.gz',sep='\t',index=False,compression='gzip')
    print('Nine feature gene sets:', membership.groupby('feature').gene_symbol.nunique().to_dict(),flush=True)
    print('Allen selected cells:',len(allen),'OneK selected cells:',len(onek),flush=True)
    print('Allen by subtype:\n',allen.subtype.value_counts().to_string(),flush=True)

if __name__ == '__main__': main()
