#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(Matrix)
  library(SingleCellExperiment)
})

out_dir <- "__WORK__/onek/results/muscat_xgboost_iaa_high_vs_low"
samples <- read.delim(file.path(out_dir, "step02_pseudobulk_samples.tsv"), check.names=FALSE)
genes <- read.delim(file.path(out_dir, "step02_genes.tsv"), check.names=FALSE)
stopifnot(!anyDuplicated(samples$sample_id), !anyDuplicated(genes$gene_id))

result_dir <- file.path(out_dir, "pseudobulk_sce")
dir.create(result_dir, showWarnings=FALSE)
summary_rows <- list()

for (subtype in unique(samples$subtype)) {
  part <- samples[samples$subtype == subtype, , drop=FALSE]
  safe <- gsub("/", "_", gsub("\\+", "plus", gsub(" ", "_", subtype)))
  bin_path <- file.path(out_dir, paste0("step02_counts_", safe, ".int32.bin"))
  n <- nrow(genes) * nrow(part)
  if (file.info(bin_path)$size != 4 * n) stop("Binary size mismatch: ", subtype)
  con <- file(bin_path, "rb")
  values <- readBin(con, what=integer(), n=n, size=4L, endian="little")
  close(con)
  if (length(values) != n || anyNA(values) || any(values < 0L)) stop("Invalid counts: ", subtype)
  dense <- matrix(values, nrow=nrow(genes), ncol=nrow(part))
  rm(values)
  count_matrix <- as(Matrix(dense, sparse=TRUE), "dgCMatrix")
  rm(dense)
  rownames(count_matrix) <- genes$gene_id
  colnames(count_matrix) <- part$sample_id
  if (!identical(as.numeric(colSums(count_matrix)), as.numeric(part$library_size))) {
    stop("Library size mismatch: ", subtype)
  }
  if (any(colSums(count_matrix > 0) != part$detected_genes)) {
    stop("Detected-gene mismatch: ", subtype)
  }
  row_info <- S4Vectors::DataFrame(gene_id=genes$gene_id, gene_name=genes$gene_name,
                                  row.names=genes$gene_id)
  col_info <- S4Vectors::DataFrame(part, row.names=part$sample_id)
  sce <- SingleCellExperiment(assays=list(counts=count_matrix),
                              rowData=row_info, colData=col_info)
  saveRDS(sce, file.path(result_dir, paste0("pseudobulk_", safe, ".rds")), compress="gzip")
  summary_rows[[length(summary_rows)+1L]] <- data.frame(
    subtype=subtype,
    n_low=sum(part$IAA_group == "Low"),
    n_high=sum(part$IAA_group == "High"),
    n_cells=sum(part$subtype_cells),
    median_cells_per_sample=median(part$subtype_cells),
    median_library_size=median(part$library_size),
    min_library_size=min(part$library_size),
    median_detected_genes=median(part$detected_genes),
    file=paste0("pseudobulk_", safe, ".rds"),
    stringsAsFactors=FALSE
  )
  cat("Saved", subtype, "\n")
  rm(sce, count_matrix, row_info, col_info)
  gc(verbose=FALSE)
}
summary <- do.call(rbind, summary_rows)
write.table(summary, file.path(out_dir, "step02_subtype_qc.tsv"), sep="\t", row.names=FALSE, quote=FALSE)
cat("Exported", nrow(summary), "subtype SCE files\n")
