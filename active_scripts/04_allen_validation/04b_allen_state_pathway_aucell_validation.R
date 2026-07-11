#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(AUCell)
  library(Matrix)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: Rscript 04b_allen_state_pathway_aucell_validation.R <input_dir> <out_tsv>")
}
input_dir <- args[1]
out_tsv <- args[2]

expr <- readMM(file.path(input_dir, "expr_genes_by_profiles.mtx"))
genes <- fread(file.path(input_dir, "genes.tsv"))
profiles <- fread(file.path(input_dir, "profiles.tsv"))
gene_sets <- fread(file.path(input_dir, "gene_sets.tsv"))

rownames(expr) <- genes$gene
colnames(expr) <- profiles$profile_id
expr <- as(expr, "dgCMatrix")

sets <- setNames(strsplit(gene_sets$genes, ","), gene_sets$feature)
rankings <- AUCell_buildRankings(expr, plotStats = FALSE, splitByBlocks = TRUE, verbose = FALSE)
auc <- AUCell_calcAUC(sets, rankings, normAUC = TRUE, verbose = FALSE)
auc_mat <- as.data.table(t(getAUC(auc)), keep.rownames = "profile_id")

long <- melt(auc_mat, id.vars = "profile_id", variable.name = "feature", value.name = "AUCell_raw")
long <- merge(long, profiles, by = "profile_id", sort = FALSE)
defs <- gene_sets[, .(feature, feature_lineage = lineage, gene_set, older_direction, genes_matched)]
long <- merge(long, defs, by = "feature", sort = FALSE)
long <- long[lineage == feature_lineage]
long[, feature_lineage := NULL]

fwrite(long, out_tsv, sep = "\t")
