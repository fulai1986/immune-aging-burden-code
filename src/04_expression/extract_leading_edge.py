"""Extract leading edges from the paired-seed globin sensitivity GSEA."""

from pathlib import Path

import pandas as pd


PROJECT = Path("__WORK__/project")
GSEA = PROJECT / "aging/revision_2026-11-30/02_analysis/global_globin_exclusion"
AUDIT = PROJECT / "aging/revision_2026-11-29/02_analysis/nonstate_audit"
OUT = Path(__file__).resolve().parent

sig = pd.read_csv(GSEA / "hallmark_gsea_significant_cross_subtype.tsv", sep="\t")
full = pd.read_csv(GSEA / "hallmark_gsea_all_results.tsv", sep="\t")
state = set(pd.read_csv(AUDIT / "state_gene_union.tsv", sep="\t").gene_name)
tested = pd.read_csv(GSEA / "all_tested_globins_excluded.tsv.gz", sep="\t")
globins = {'HBA1', 'HBA2', 'HBB', 'HBD', 'HBG2', 'HBM', 'HBQ1'}
tested = tested.loc[~tested.gene_name.isin(state | globins)].copy()
assert len(sig) == 12 and len(full) == 628
assert (sig.padj_all_subtypes < 0.05).all()
assert not sig.duplicated(["subtype", "pathway"]).any()
assert not tested.duplicated(["subtype", "gene_name"]).any()
assert len(state) == 36

records = []
summary = []
for row in sig.itertuples(index=False):
    genes = [g.strip() for g in row.leadingEdge.split(";") if g.strip()]
    assert genes and len(genes) == len(set(genes))
    assert not (set(genes) & (state | globins)), (row.subtype, row.pathway, set(genes) & (state | globins))
    assert len(genes) <= row.size
    for rank, gene in enumerate(genes, 1):
        records.append({
            "subtype": row.subtype,
            "pathway": row.pathway,
            "NES": row.NES,
            "padj_within_subtype": row.padj,
            "padj_all_subtypes": row.padj_all_subtypes,
            "leading_edge_order": rank,
            "gene_name": gene,
        })
    summary.append({
        "subtype": row.subtype,
        "pathway": row.pathway,
        "NES": row.NES,
        "padj_within_subtype": row.padj,
        "padj_all_subtypes": row.padj_all_subtypes,
        "pathway_size_in_ranking": row.size,
        "n_leading_edge_genes": len(genes),
        "leading_edge_genes": ";".join(genes),
    })

long = pd.DataFrame(records)
gene_metrics = tested[["subtype", "gene_name", "gene_id", "logFC", "PValue", "FDR_local", "FDR_global"]]
long = long.merge(gene_metrics, on=["subtype", "gene_name"], how="left", validate="many_to_one")
assert long.gene_id.notna().all()
long["gene_global_FDR_lt_0_05"] = long.FDR_global < 0.05
summary = pd.DataFrame(summary)
deg_counts = long.groupby(["subtype", "pathway"], sort=False).gene_global_FDR_lt_0_05.sum().rename("n_leading_edge_global_DEGs")
summary = summary.merge(deg_counts, on=["subtype", "pathway"], validate="one_to_one")
assert summary.n_leading_edge_genes.sum() == len(long)

long.to_csv(OUT / "leading_edge_genes_long.tsv", sep="\t", index=False)
summary.to_csv(OUT / "leading_edge_12_pathways_summary.tsv", sep="\t", index=False)
print(f"{len(summary)} pathway–L2 rows; {len(long)} leading-edge gene occurrences; {long.gene_name.nunique()} distinct symbols")
