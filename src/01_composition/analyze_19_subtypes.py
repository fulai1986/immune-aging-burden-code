import csv
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path('__WORK__/project/onek1k_vte_data')
OUT = Path('__WORK__/onek')
GROUPS = {
    'CD4': ['CD4 Naive', 'CD4 TCM', 'CD4 TEM', 'CD4 CTL', 'CD4 Proliferating', 'Treg'],
    'CD8': ['CD8 Naive', 'CD8 TCM', 'CD8 TEM', 'CD8 Proliferating'],
    'NK': ['NK', 'NK_CD56bright', 'NK Proliferating'],
    'B': ['B naive', 'B intermediate', 'B memory', 'Plasmablast'],
    'Monocyte': ['CD14 Mono', 'CD16 Mono'],
}

def read_col(obs, key):
    node = obs[key]
    if isinstance(node, h5py.Dataset):
        return node[:]
    cats = node['categories'][:]
    codes = node['codes'][:]
    return np.asarray([cats[i] if i >= 0 else b'' for i in codes])

with h5py.File(ROOT / 'cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad') as f:
    obs = f['obs']
    donor, age, sex, pool, l2 = (read_col(obs, x) for x in
                                   ['donor_id', 'age', 'sex', 'pool_number', 'predicted.celltype.l2'])

names = [x for xs in GROUPS.values() for x in xs]
counts = defaultdict(Counter)
pools = defaultdict(Counter)
meta = {}
for d, a, s, p, cell in zip(donor, age, sex, pool, l2):
    d = d.decode() if isinstance(d, bytes) else str(d)
    s = s.decode() if isinstance(s, bytes) else str(s)
    p = p.decode() if isinstance(p, bytes) else str(p)
    cell = cell.decode() if isinstance(cell, bytes) else str(cell)
    meta[d] = (int(a), s)
    pools[d][p] += 1
    if cell in names:
        counts[d][cell] += 1

with open(OUT / 'oneK1K_19_subtypes_donor_counts.tsv', 'w', newline='') as fh:
    w = csv.writer(fh, delimiter='\t')
    w.writerow(['donor_id', 'age', 'sex', 'pool', 'n_pools', 'pool_purity',
                'lineage', 'subtype', 'subtype_cells', 'lineage_cells', 'within_lineage_fraction'])
    for d in sorted(meta):
        a, s = meta[d]
        main_pool, main_n = pools[d].most_common(1)[0]
        purity = main_n / sum(pools[d].values())
        for group, subtypes in GROUPS.items():
            total = sum(counts[d][x] for x in subtypes)
            for subtype in subtypes:
                w.writerow([d, a, s, main_pool, len(pools[d]), purity, group, subtype,
                            counts[d][subtype], total, counts[d][subtype] / total if total else ''])
print('donors', len(meta), 'multi_pool', sum(len(x) > 1 for x in pools.values()))
print('minimum_pool_purity', min(max(x.values()) / sum(x.values()) for x in pools.values()))
print('observed_subtypes', sorted(set(names) & set(l2.astype(str))))
