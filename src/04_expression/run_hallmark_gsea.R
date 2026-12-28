suppressPackageStartupMessages({library(fgsea); library(clusterProfiler)})
project <- '__WORK__/project'
root <- '__WORK__/onek/results'
infile <- file.path(root, 'muscat_xgboost_iaa_high_vs_low/step03_muscat_all_de_results.tsv.gz')
gmt <- file.path(root, 'muscat_state_vs_composition/step04_cd4_naive_hallmark/MSigDB_Hallmark_2020.enrichr.gmt')
state_file <- file.path(project, 'aging/revision_2026-11-29/02_analysis/nonstate_audit/state_gene_union.tsv')
outdir <- file.path(project, 'aging/revision_2026-11-30/02_analysis/global_globin_exclusion')
globins <- c('HBA1', 'HBA2', 'HBB', 'HBD', 'HBG2', 'HBM', 'HBQ1')

all_de <- read.delim(gzfile(infile), check.names=FALSE)
state_genes <- read.delim(state_file, check.names=FALSE)$gene_name
sets0 <- read.gmt(gmt)
sets <- split(sets0$gene, sets0$term)
stopifnot(length(unique(state_genes)) == 36L, length(unique(globins)) == 7L)
stopifnot(all(c('subtype', 'gene_name', 'logFC') %in% names(all_de)))
all_de <- all_de[!is.na(all_de$gene_name) & nzchar(all_de$gene_name), ]
all_de <- all_de[is.finite(all_de$logFC), ]
subtypes <- sort(unique(all_de$subtype))
stopifnot(length(subtypes) == 14L)

results <- vector('list', length(subtypes))
controls <- vector('list', length(subtypes))
qc <- vector('list', length(subtypes))
for (i in seq_along(subtypes)) {
  st <- subtypes[i]
  source <- all_de[all_de$subtype == st, ]
  run_arm <- function(exclude) {
    d <- source[!source$gene_name %in% exclude, ]
    d <- d[order(abs(d$logFC), decreasing=TRUE), ]
    d <- d[!duplicated(d$gene_name), ]
    ranks <- sort(setNames(d$logFC, d$gene_name), decreasing=TRUE)
    set.seed(20261130 + i)
    fg <- fgseaMultilevel(pathways=sets, stats=ranks, minSize=10, maxSize=500,
                         eps=0, scoreType='std', sampleSize=1001, nproc=1)
    fg$subtype <- st
    list(result=as.data.frame(fg), n_ranked=length(ranks))
  }
  new <- run_arm(c(state_genes, globins))
  control <- run_arm(state_genes)
  results[[i]] <- new$result
  controls[[i]] <- control$result
  qc[[i]] <- data.frame(subtype=st, n_original_rows=nrow(source),
                        n_state_rows=sum(source$gene_name %in% state_genes),
                        n_globin_rows=sum(source$gene_name %in% globins),
                        n_ranked_unique_symbols=new$n_ranked,
                        n_control_ranked_unique_symbols=control$n_ranked,
                        n_pathways=nrow(new$result), n_control_pathways=nrow(control$result))
}
finalize <- function(items) {
  out <- do.call(rbind, items)
  out$leadingEdge <- vapply(out$leadingEdge, paste, collapse=';', FUN.VALUE=character(1))
  out$padj_all_subtypes <- p.adjust(out$pval, method='BH')
  out[order(out$padj_all_subtypes, out$pval), ]
}
out <- finalize(results)
control <- finalize(controls)
stopifnot(!any(is.na(out$pval)))
stopifnot(nrow(out) == nrow(control))
stopifnot(!any(grepl('(^|;)(HBA1|HBA2|HBB|HBD|HBG2|HBM|HBQ1)(;|$)', out$leadingEdge)))
write.table(out, file.path(outdir, 'hallmark_gsea_all_results.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(out[out$padj < .05, ], file.path(outdir, 'hallmark_gsea_significant_within_subtype.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(out[out$padj_all_subtypes < .05, ], file.path(outdir, 'hallmark_gsea_significant_cross_subtype.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(control, file.path(outdir, 'paired_state_only_control_all_results.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
comparison <- merge(control[, c('subtype','pathway','NES','pval','padj_all_subtypes')],
                    out[, c('subtype','pathway','NES','pval','padj_all_subtypes')],
                    by=c('subtype','pathway'), suffixes=c('_control','_globins_excluded'))
write.table(comparison, file.path(outdir, 'paired_gsea_comparison.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(do.call(rbind, qc), file.path(outdir, 'ranking_qc.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
writeLines(capture.output(sessionInfo()), file.path(outdir, 'sessionInfo.txt'))
cat('tests=', nrow(out), 'within=', sum(out$padj < .05),
    'cross=', sum(out$padj_all_subtypes < .05),
    'paired_control_cross=', sum(control$padj_all_subtypes < .05), '\n')
