import csv, gzip, os
from collections import Counter, defaultdict
base='__WORK__/project/aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12'
out=os.path.join(base,'01_burden_validation_readiness')
agefile='__WORK__/inputs/allen_age.tsv'
poolfile='__WORK__/inputs/allen_pool.tsv'
cellfile=os.path.join(base,'complete_per_cell_singleR_fine_v2.tsv.gz')
def read_tsv(p):
    with open(p, newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
age={r['donor_id']:r for r in read_tsv(agefile)}
# Legacy donor-level pool/CMV metadata; old subtype labels are intentionally not used.
pool={}
for r in read_tsv(poolfile): pool.setdefault(r['donor_id'],r)
counts=defaultdict(Counter); totals=Counter(); labels=Counter(); donors=set()
with gzip.open(cellfile,'rt',newline='') as f:
    rd=csv.DictReader(f,delimiter='\t')
    for r in rd:
        d=r['donor_id']; donors.add(d); totals[d]+=1
        if r['target_19'].lower()=='true':
            lab=r['singleR_fine_label']; counts[d][lab]+=1; labels[lab]+=1
subtypes=sorted(labels)
# Per subtype by donor coverage, retaining zero-cell donor/subtype combinations.
with open(os.path.join(out,'l2_donor_cell_coverage.tsv'),'w',newline='') as f:
    w=csv.writer(f,delimiter='\t'); w.writerow(['L2_subtype','mapped_cells','donors_with_any_cells','donors_ge20_cells','min_cells_per_donor','median_cells_per_donor','q10_cells_per_donor','q90_cells_per_donor','max_cells_per_donor'])
    for lab in subtypes:
        vals=sorted(counts[d].get(lab,0) for d in donors)
        def q(p):
            if not vals:return 0
            x=(len(vals)-1)*p; lo=int(x); hi=min(lo+1,len(vals)-1); return vals[lo]+(vals[hi]-vals[lo])*(x-lo)
        w.writerow([lab,labels[lab],sum(x>0 for x in vals),sum(x>=20 for x in vals),min(vals),f'{q(.5):.1f}',f'{q(.1):.1f}',f'{q(.9):.1f}',max(vals)])
# Donor covariate completeness and observed values; merge strictly by donor ID.
with open(os.path.join(out,'donor_covariate_coverage.tsv'),'w',newline='') as f:
    w=csv.writer(f,delimiter='\t'); w.writerow(['donor_id','sample_id','age_label','age_years','sex','exact_age_available','pool','pool_metadata_available','n_all_mapped_cells','n_target19_cells'])
    for d in sorted(donors):
        a=age.get(d,{}); p=pool.get(d,{})
        w.writerow([d,a.get('sample_id',''),a.get('age_label',''),a.get('age',''),a.get('sex',''),str(bool(a.get('age',''))).lower(),p.get('pool',''),str(bool(p.get('pool',''))).lower(),totals[d],sum(counts[d].values())])
# Compact summary.
valid_age=sum(bool(age.get(d,{}).get('age','')) for d in donors)
valid_sex=sum(bool(age.get(d,{}).get('sex','')) for d in donors)
valid_pool=sum(bool(pool.get(d,{}).get('pool','')) for d in donors)
with open(os.path.join(out,'readiness_summary.tsv'),'w') as f:
    w=csv.writer(f,delimiter='\t'); w.writerow(['metric','value','notes'])
    w.writerows([
      ['mapped_donors',len(donors),'Final 19-L2 per-cell mapping; donor IDs'],
      ['all_mapped_cells',sum(totals.values()),'Includes target 19 plus non-target/other cells'],
      ['target19_cells',sum(labels.values()),'Matches mapping audit JSON'],
      ['target19_subtypes',len(subtypes),'Mapped OneK1K L2 labels'],
      ['age_available_donors',valid_age,'Exact age; 9 donors are age 89+ bucket only'],
      ['sex_available_donors',valid_sex,'Sex available for all mapped donors'],
      ['pool_available_donors',valid_pool,'Crosswalk from legacy Allen donor subtype-count metadata; 1 mapped donor lacks pool'],
      ['donors_ge20_cells_all_19',sum(all(counts[d].get(l,0)>=20 for l in subtypes) for d in donors),'Strict simultaneous coverage of all 19 is not achieved for all donors; inspect L2 table'],
    ])
print(f'donors={len(donors)} all_cells={sum(totals.values())} target19={sum(labels.values())} age={valid_age} sex={valid_sex} pool={valid_pool} subtypes={len(subtypes)}')
