#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(SingleCellExperiment)
  library(muscat)
})

root <- "__WORK__/onek/results/muscat_xgboost_iaa_high_vs_low"
inputs <- list.files(file.path(root, "pseudobulk_sce"), pattern = "^pseudobulk_.*\\.rds$", full.names = TRUE)
stopifnot(length(inputs) == 14L)
out_dir <- file.path(root, "step03_muscat_de_by_subtype")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

write_gzip_tsv <- function(x, path) {
  con <- gzfile(path, "wt")
  on.exit(close(con), add = TRUE)
  write.table(x, con, sep = "\t", quote = FALSE, row.names = FALSE)
}

process_one <- function(path) {
  sce <- readRDS(path)
  d <- as.data.frame(colData(sce))
  subtype <- unique(d$subtype)
  stopifnot(length(subtype) == 1L, all(!is.na(d[, c("IAA_group", "age", "sex", "pool")])))
  d$IAA_group <- factor(d$IAA_group, levels = c("Low", "High"))
  d$sex <- factor(d$sex)
  d$pool <- factor(d$pool)
  design <- model.matrix(~ IAA_group + age + sex + pool, data = d)
  stopifnot(qr(design)$rank == ncol(design), nrow(design) - ncol(design) >= 20L)
  coef_index <- match("IAA_groupHigh", colnames(design))
  stopifnot(!is.na(coef_index))

  # muscat::pbDS expects one assay per cluster and the cell-count metadata
  # produced by muscat::aggregateData. The counts were already summed from
  # the raw UMI matrix, so reconstruct that container without resumming cells.
  pb <- SingleCellExperiment(
    assays = list(cluster = as.matrix(counts(sce))),
    colData = S4Vectors::DataFrame(group_id = d$IAA_group, row.names = d$sample_id)
  )
  metadata(pb)$experiment_info <- data.frame(sample_id = d$sample_id, group_id = d$IAA_group)
  metadata(pb)$agg_pars <- list(assay = "counts", by = c("cluster_id", "sample_id"), fun = "sum", scale = FALSE)
  int_colData(pb)$n_cells <- setNames(
    lapply(d$subtype_cells, function(n) setNames(as.integer(n), "cluster")),
    d$sample_id
  )
  fit <- muscat::pbDS(pb, method = "edgeR", design = design, coef = coef_index,
                      min_cells = 20, filter = "genes", verbose = FALSE)
  tab <- fit$table[["IAA_groupHigh"]][["cluster"]]
  gene_map <- as.data.frame(rowData(sce))
  gene_map <- gene_map[match(tab$gene, gene_map$gene_id), , drop = FALSE]
  stopifnot(!anyNA(gene_map$gene_id))
  tab$subtype <- subtype
  tab$gene_name <- gene_map$gene_name
  tab$n_low <- sum(d$IAA_group == "Low")
  tab$n_high <- sum(d$IAA_group == "High")
  tab <- tab[, c("subtype", "gene", "gene_name", "n_low", "n_high",
                 "logFC", "logCPM", "F", "p_val", "p_adj.loc")]
  names(tab)[names(tab) == "gene"] <- "gene_id"
  names(tab)[names(tab) == "p_val"] <- "PValue"
  names(tab)[names(tab) == "p_adj.loc"] <- "FDR_local"
  qc <- data.frame(subtype = subtype, n_low = tab$n_low[1], n_high = tab$n_high[1],
                   design_columns = ncol(design), residual_df = nrow(design) - ncol(design),
                   genes_tested = nrow(tab), local_fdr_lt_005 = sum(tab$FDR_local < 0.05),
                   stringsAsFactors = FALSE)
  cat(sprintf("%s: %d samples, %d genes tested, %d local FDR < 0.05\n",
              subtype, nrow(d), nrow(tab), qc$local_fdr_lt_005))
  flush.console()
  list(tab = tab, qc = qc)
}

parallel_cores <- min(4L, parallel::detectCores(logical = FALSE))
processed <- parallel::mclapply(inputs, process_one, mc.cores = parallel_cores)
stopifnot(all(vapply(processed, is.list, logical(1))))
results <- do.call(rbind, lapply(processed, `[[`, "tab"))
results$FDR_global <- p.adjust(results$PValue, method = "BH")
results$direction <- ifelse(results$logFC > 0, "higher_in_high_IAA", "higher_in_low_IAA")
qc <- do.call(rbind, lapply(processed, `[[`, "qc"))
qc$global_fdr_lt_005 <- vapply(qc$subtype, function(s) sum(results$subtype == s & results$FDR_global < 0.05), integer(1))

write_gzip_tsv(results, file.path(root, "step03_muscat_all_de_results.tsv.gz"))
write.table(qc, file.path(root, "step03_muscat_de_qc.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
for (s in unique(results$subtype)) {
  z <- results[results$subtype == s, ]
  z <- z[order(z$PValue), ]
  safe <- gsub("[^A-Za-z0-9]+", "_", s)
  write_gzip_tsv(z, file.path(out_dir, paste0("de_", safe, ".tsv.gz")))
}
hits <- results[results$FDR_global < 0.05, ]
hits <- hits[order(hits$FDR_global), ]
write.table(hits, file.path(root, "step03_muscat_global_fdr_hits.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(root, "step03_muscat_session_info.txt"))
cat(sprintf("Completed muscat::pbDS: %d tested L2-gene pairs; %d global FDR < 0.05\n", nrow(results), nrow(hits)))
