suppressPackageStartupMessages({
  library(fgsea)
  library(clusterProfiler)
})

project <- "__WORK__/project"
one_file <- "__WORK__/onek/results/muscat_xgboost_iaa_high_vs_low/step03_muscat_all_de_results.tsv.gz"
allen_file <- file.path(project, "aging/revision_2026-12-08/02_analysis/allen_cd8_tem_cmv_pseudobulk/cmv_gene_results.tsv")
gmt_file <- "__WORK__/onek/results/muscat_state_vs_composition/step04_cd4_naive_hallmark/MSigDB_Hallmark_2020.enrichr.gmt"
state_file <- file.path(project, "aging/revision_2026-11-29/02_analysis/nonstate_audit/state_gene_union.tsv")
outdir <- file.path(project, "aging/revision_2026-12-08/02_analysis/iaa_cmv_cd8_tem_dual_cohort_gsea")
dir.create(outdir, recursive=TRUE, showWarnings=FALSE)

globins <- c("HBA1", "HBA2", "HBB", "HBD", "HBG2", "HBM", "HBQ1")
state_genes <- unique(read.delim(state_file, check.names=FALSE)$gene_name)
sets0 <- read.gmt(gmt_file)
sets <- split(sets0$gene, sets0$term)
stopifnot(length(state_genes) == 36L, length(globins) == 7L)

one <- read.delim(gzfile(one_file), check.names=FALSE)
one <- one[one$subtype == "CD8 TEM", , drop=FALSE]
stopifnot(nrow(one) > 0, all(c("gene_name", "logFC", "F", "PValue") %in% names(one)))
allen <- read.delim(allen_file, check.names=FALSE)
stopifnot(all(c("gene_symbol", "log2FC_CMV_positive_vs_negative", "F", "P") %in% names(allen)))

make_rank <- function(dat, symbol_col, effect_col, f_col, label) {
  d <- dat
  d$symbol <- trimws(as.character(d[[symbol_col]]))
  d$effect <- as.numeric(d[[effect_col]])
  d$Fstat <- as.numeric(d[[f_col]])
  d <- d[!is.na(d$symbol) & nzchar(d$symbol) & is.finite(d$effect) & is.finite(d$Fstat) & d$Fstat >= 0, , drop=FALSE]
  n_before_dedup <- nrow(d)
  d <- d[!d$symbol %in% c(state_genes, globins), , drop=FALSE]
  n_after_exclusion <- nrow(d)
  n_unique_before_dedup <- length(unique(d$symbol))
  d <- d[order(d$Fstat, abs(d$effect), decreasing=TRUE), , drop=FALSE]
  d <- d[!duplicated(d$symbol), , drop=FALSE]
  stat <- sign(d$effect) * sqrt(d$Fstat)
  keep <- is.finite(stat) & stat != 0
  d <- d[keep, , drop=FALSE]
  stat <- stat[keep]
  ranks <- sort(setNames(stat, d$symbol), decreasing=TRUE)
  write.table(data.frame(gene_symbol=names(ranks), signed_sqrt_F=unname(ranks)),
              file.path(outdir, paste0(label, "_ranked_genes.tsv")), sep="\t", row.names=FALSE, quote=FALSE)
  list(ranks=ranks, qc=data.frame(cohort=label, n_tested_rows=nrow(dat), n_valid_rows=n_before_dedup,
       n_excluded_state_or_globin=n_before_dedup-n_after_exclusion,
       n_duplicate_symbols_removed=n_after_exclusion-n_unique_before_dedup,
       n_ranked_unique_symbols=length(ranks)))
}

one_rank <- make_rank(one, "gene_name", "logFC", "F", "OneK1K_HighIAA_vs_LowIAA")
allen_rank <- make_rank(allen, "gene_symbol", "log2FC_CMV_positive_vs_negative", "F", "Allen_CMVpos_vs_CMVneg")

run_fgsea <- function(rank_obj, label, seed) {
  set.seed(seed)
  fg <- fgseaMultilevel(pathways=sets, stats=rank_obj, minSize=10, maxSize=500,
                        eps=0, scoreType="std", sampleSize=1001, nproc=1)
  fg <- as.data.frame(fg)
  fg$cohort <- label
  fg$padj <- p.adjust(fg$pval, method="BH")
  fg
}

g1 <- run_fgsea(one_rank$ranks, "OneK1K: High IAA vs Low IAA", 20261208)
g2 <- run_fgsea(allen_rank$ranks, "Allen: CMV+ vs CMV-", 20261209)
all_gsea <- rbind(g1, g2)
all_gsea$leadingEdge <- vapply(all_gsea$leadingEdge, paste, collapse=";", FUN.VALUE=character(1))
write.table(all_gsea[order(all_gsea$cohort, all_gsea$padj, all_gsea$pval), ],
            file.path(outdir, "gsea_all_pathways.tsv"), sep="\t", row.names=FALSE, quote=FALSE)
write.table(all_gsea[all_gsea$padj < 0.05, ], file.path(outdir, "gsea_fdr05.tsv"),
            sep="\t", row.names=FALSE, quote=FALSE)

long_le <- do.call(rbind, lapply(seq_len(nrow(all_gsea)), function(i) {
  genes <- strsplit(all_gsea$leadingEdge[i], ";", fixed=TRUE)[[1]]
  if (length(genes) == 1L && !nzchar(genes)) return(NULL)
  data.frame(cohort=all_gsea$cohort[i], pathway=all_gsea$pathway[i], NES=all_gsea$NES[i],
             padj=all_gsea$padj[i], leading_edge_gene=genes, stringsAsFactors=FALSE)
}))
write.table(long_le, file.path(outdir, "leading_edge_genes_long.tsv"), sep="\t", row.names=FALSE, quote=FALSE)

comparison <- merge(g1[, c("pathway", "size", "NES", "pval", "padj", "leadingEdge")],
                    g2[, c("pathway", "size", "NES", "pval", "padj", "leadingEdge")],
                    by="pathway", suffixes=c("_OneK1K", "_Allen"))
comparison$leadingEdge_OneK1K <- vapply(comparison$leadingEdge_OneK1K, paste, collapse=";", FUN.VALUE=character(1))
comparison$leadingEdge_Allen <- vapply(comparison$leadingEdge_Allen, paste, collapse=";", FUN.VALUE=character(1))
comparison$NES_direction_concordant <- sign(comparison$NES_OneK1K) == sign(comparison$NES_Allen)
comparison$leading_edge_overlap_n <- mapply(function(a,b) length(intersect(strsplit(a,";",fixed=TRUE)[[1]], strsplit(b,";",fixed=TRUE)[[1]])),
                                             comparison$leadingEdge_OneK1K, comparison$leadingEdge_Allen)
comparison$leading_edge_jaccard <- mapply(function(a,b) {
  x <- strsplit(a,";",fixed=TRUE)[[1]]; y <- strsplit(b,";",fixed=TRUE)[[1]]
  length(intersect(x,y))/length(union(x,y))
}, comparison$leadingEdge_OneK1K, comparison$leadingEdge_Allen)
write.table(comparison[order(comparison$padj_OneK1K, comparison$padj_Allen), ],
            file.path(outdir, "cross_cohort_pathway_comparison.tsv"), sep="\t", row.names=FALSE, quote=FALSE)

qc <- rbind(one_rank$qc, allen_rank$qc)
qc$rank_metric <- "sign(effect) * sqrt(F)"
qc$n_hallmark_pathways_tested <- c(nrow(g1), nrow(g2))
qc$n_hallmark_FDR05 <- c(sum(g1$padj < .05), sum(g2$padj < .05))
qc$tested_gene_set_exclusions <- "36 project-defined State genes + 7 globins (HBA1,HBA2,HBB,HBD,HBG2,HBM,HBQ1)"
write.table(qc, file.path(outdir, "analysis_qc.tsv"), sep="\t", row.names=FALSE, quote=FALSE)
writeLines(capture.output(sessionInfo()), file.path(outdir, "sessionInfo.txt"))

cat("OneK1K ranked genes:", length(one_rank$ranks), " Hallmark tested:", nrow(g1), " FDR<.05:", sum(g1$padj<.05), "\n")
cat("Allen ranked genes:", length(allen_rank$ranks), " Hallmark tested:", nrow(g2), " FDR<.05:", sum(g2$padj<.05), "\n")
cat("Shared pathways:", nrow(comparison), " NES direction concordant:", sum(comparison$NES_direction_concordant), "\n")
