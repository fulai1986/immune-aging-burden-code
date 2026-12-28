#!/usr/bin/env python3
"""Verify every Allen cell and summarize Seurat-gated SingleR fine mapping."""
from pathlib import Path
from collections import Counter
import gzip
import json
import pandas as pd

out=Path(__file__).resolve().parent
base=out.parent
files=sorted((out/'predictions').glob('fine_????.tsv.gz'))
assert len(files)==151, f'{len(files)}/151 complete'
targets={
    'T':{'CD4 Naive','CD4 TCM','CD4 TEM','CD4 CTL','CD4 Proliferating','Treg',
         'CD8 Naive','CD8 TCM','CD8 TEM','CD8 Proliferating'},
    'B':{'B naive','B intermediate','B memory','Plasmablast'},
    'NK':{'NK','NK_CD56bright','NK Proliferating'},
    'Monocyte':{'CD14 Mono','CD16 Mono'},
    'Other':{'Not_in_scope_Other'}}
assert sum(len(v) for k,v in targets.items() if k!='Other')==19
label_counts=Counter(); donor_label=set(); aifi_cross=Counter(); seurat_cross=Counter();
lineage_counts=Counter(); pruned=Counter(); score_sum=Counter(); score_n=Counter()
next_row=0
old_iter=pd.read_csv(base/'complete_per_cell_mapping.tsv.gz',sep='\t',chunksize=25000,
    usecols=['row_index','donor_id','broad_label','fine_label'],dtype={'donor_id':str})
target_complete=out/'complete_per_cell_singleR_fine_v2.tsv.gz'
temp_complete=out/'complete_per_cell_singleR_fine_v2.tsv.gz.partial'
assert not target_complete.exists() and not temp_complete.exists()
with gzip.open(temp_complete,'wt') as sink:
    for j,f in enumerate(files):
        assert f.name==f'fine_{j:04d}.tsv.gz'
        d=pd.read_csv(f,sep='\t',dtype={'donor_id':str})
        old=next(old_iter)
        n=len(d)
        assert n==len(old)==min(25000,3758514-next_row)
        assert d.row_index.iloc[0]==next_row and d.row_index.iloc[-1]==next_row+n-1
        assert (d.row_index.to_numpy()==old.row_index.to_numpy()).all()
        assert (d.donor_id.to_numpy()==old.donor_id.to_numpy()).all()
        assert (d.broad_label.to_numpy()==old.broad_label.to_numpy()).all()
        assert d.row_index.is_monotonic_increasing
        for lin,g in d.groupby('broad_label',observed=True):
            permitted=targets[lin] | ({'Other T'} if lin=='T' else set())
            assert set(g.singleR_fine_label).issubset(permitted)
            assert g.target_19.eq(lin!='Other').all() if lin!='T' else g.target_19.eq(g.singleR_fine_label!='Other T').all()
            lineage_counts[lin]+=len(g)
            pruned[lin]+=int(g.singleR_pruned_label.isna().sum())
        label_counts.update(d.singleR_fine_label.value_counts().to_dict())
        donor_label.update(zip(d.donor_id,d.singleR_fine_label))
        aifi_cross.update(d.groupby(['AIFI_L3','singleR_fine_label'],observed=True).size().to_dict())
        seurat_cross.update(zip(old.fine_label,d.singleR_fine_label))
        for lab,g in d.groupby('singleR_fine_label',observed=True):
            score_sum[lab]+=g.singleR_max_score.sum(skipna=True)
            score_n[lab]+=int(g.singleR_max_score.notna().sum())
        d.to_csv(sink,sep='\t',index=False,header=j==0)
        next_row+=n
assert next_row==3758514
try: next(old_iter); raise AssertionError('Old mapping has extra rows')
except StopIteration: pass
assert dict(lineage_counts)=={'T':2300954,'B':456005,'NK':595434,'Monocyte':367215,'Other':38906}
counts=pd.DataFrame([{'label':lab,'n_cells':n,'n_donors':sum(x==lab for _,x in donor_label),
                     'mean_max_score':score_sum[lab]/score_n[lab] if score_n[lab] else None}
                     for lab,n in label_counts.items()]).sort_values('n_cells',ascending=False)
aifi=pd.DataFrame([{'AIFI_L3':a,'singleR_fine_label':b,'n_cells':n} for (a,b),n in aifi_cross.items()])
oldnew=pd.DataFrame([{'old_Seurat_fine_label':a,'singleR_fine_label':b,'n_cells':n}
                     for (a,b),n in seurat_cross.items()])
for name,frame in [('fine_label_counts_v2.tsv',counts),('AIFI_L3_cross_v2.tsv',aifi),('old_Seurat_vs_SingleR_v2.tsv',oldnew)]:
    p=out/name
    assert not p.exists()
    frame.to_csv(p,sep='\t',index=False)
summary={'cells':next_row,'donors':len({x for x,_ in donor_label}),
         'lineage_counts':dict(lineage_counts),'target19_cells':sum(n for lab,n in label_counts.items() if lab not in {'Other T','Not_in_scope_Other'}),
         'other_T_cells':label_counts['Other T'],'other_broad_cells':label_counts['Not_in_scope_Other'],
         'pruned_diagnostic_by_broad':dict(pruned),
         'note':'Seurat broad labels fixed; SingleR fine labels. AIFI and old Seurat labels are descriptive comparisons, not truth. SingleR pruning depends on each 25k-cell chunk.'}
p=out/'AUDIT_COMPLETE_v2.json'
assert not p.exists()
p.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
temp_complete.rename(target_complete)
print(json.dumps(summary,ensure_ascii=False,indent=2))
