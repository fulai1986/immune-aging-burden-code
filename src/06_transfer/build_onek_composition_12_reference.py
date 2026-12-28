#!/usr/bin/env python3
"""Reconstruct locked OneK1K donor composition proportions for Allen transfer."""
from collections import Counter
from pathlib import Path

import h5py
import pandas as pd

from build_features import FEATURES, LINEAGES
from prepare_state_9_transfer import decode

OUT = Path(__file__).resolve().parent
H5AD = Path('__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad')


def main():
    with h5py.File(H5AD) as h:
        o = h['obs']
        frame = pd.DataFrame({
            'donor_id': decode(o['donor_id']),
            'subtype': decode(o['predicted.celltype.l2']),
            'age_years': o['age'][:],
            'sex': decode(o['sex']),
            'pool': decode(o['pool_number']),
        })
    counts = frame.groupby(['donor_id', 'subtype'], observed=True).size().unstack(fill_value=0)
    donor_meta = frame.groupby('donor_id', sort=True)[['age_years', 'sex', 'pool']].first()
    assert len(counts) == 981 and counts.values.sum() == 1248980
    lineage_counts = {lineage: counts.reindex(columns=members, fill_value=0).sum(axis=1)
                      for lineage, members in LINEAGES.items()}
    total = counts.sum(axis=1)
    result = donor_meta.copy()
    result['n_all_cells'] = total
    for feature, lineage, subtype in FEATURES:
        den = total if subtype is None else lineage_counts[lineage]
        num = lineage_counts[lineage] if subtype is None else counts.get(subtype, pd.Series(0, index=counts.index))
        result[feature] = (100 * num / den.where(den > 0)).astype(float)
    assert result[[x[0] for x in FEATURES]].min().min() >= 0
    assert result[[x[0] for x in FEATURES]].max().max() <= 100
    result.reset_index().to_csv(OUT / 'onek_composition_12_donor_reference.tsv', sep='\t', index=False)
    print(f'OneK1K donor composition: {len(result)} donors, {total.sum():,} cells', flush=True)


if __name__ == '__main__':
    main()
