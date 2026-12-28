#!/usr/bin/env Rscript
# Recompute BH families after excluding all tested hemoglobin subunit genes.
source_file <- '__WORK__/onek/results/muscat_xgboost_iaa_high_vs_low/step03_muscat_all_de_results.tsv.gz'
state_file <- '__WORK__/project/aging/revision_2026-11-29/02_analysis/nonstate_audit/state_gene_union.tsv'
outdir <- '__WORK__/project/aging/revision_2026-11-30/02_analysis/global_globin_exclusion'
globin_family <- c('HBA1','HBA2','HBB','HBD','HBE1','HBG1','HBG2','HBM','HBQ1','HBZ')

write_gzip_tsv <- function(x, path) {
  con <- gzfile(path, 'wt')
  on.exit(close(con), add=TRUE)
  write.table(x, con, sep='\t', row.names=FALSE, quote=FALSE)
}
all <- read.delim(gzfile(source_file), check.names=FALSE)
stopifnot(nrow(all)==74518L, length(unique(all$subtype))==14L,
          all(!is.na(all$PValue)), !anyDuplicated(all[c('subtype','gene_id')]))
stopifnot(isTRUE(all.equal(p.adjust(all$PValue, 'BH'), all$FDR_global, tolerance=1e-12)))
for (ii in split(seq_len(nrow(all)), all$subtype))
  stopifnot(isTRUE(all.equal(p.adjust(all$PValue[ii], 'BH'), all$FDR_local[ii], tolerance=1e-12)))

removed <- all[all$gene_name %in% globin_family, , drop=FALSE]
detected <- sort(unique(removed$gene_name))
stopifnot(identical(detected, sort(c('HBA1','HBA2','HBB','HBD','HBG2','HBM','HBQ1'))))
kept <- all[!all$gene_name %in% globin_family, , drop=FALSE]
kept$FDR_local_original <- kept$FDR_local
kept$FDR_global_original <- kept$FDR_global
kept$FDR_global <- p.adjust(kept$PValue, 'BH')
for (ii in split(seq_len(nrow(kept)), kept$subtype))
  kept$FDR_local[ii] <- p.adjust(kept$PValue[ii], 'BH')
stopifnot(nrow(kept)+nrow(removed)==nrow(all), !any(kept$gene_name %in% globin_family))
state <- unique(read.delim(state_file, check.names=FALSE)$gene_name)
stopifnot(length(state)==36L, !any(state %in% globin_family))

global <- kept[kept$FDR_global < 0.05, , drop=FALSE]
both <- kept[kept$FDR_global < 0.05 & kept$FDR_local < 0.05, , drop=FALSE]
strict <- global[!global$gene_name %in% state, , drop=FALSE]
qc <- do.call(rbind, lapply(sort(unique(all$subtype)), function(st) {
  a <- all[all$subtype==st, ]
  k <- kept[kept$subtype==st, ]
  data.frame(subtype=st, original_tests=nrow(a), removed_globin_tests=nrow(a)-nrow(k),
             retained_tests=nrow(k), original_global_hits=sum(a$FDR_global<.05),
             recalculated_global_hits=sum(k$FDR_global<.05),
             original_both_hits=sum(a$FDR_global<.05 & a$FDR_local<.05),
             recalculated_both_hits=sum(k$FDR_global<.05 & k$FDR_local<.05))
}))
write_gzip_tsv(kept, file.path(outdir,'all_tested_globins_excluded.tsv.gz'))
write.table(removed, file.path(outdir,'removed_globin_test_rows.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(global[order(global$FDR_global), ], file.path(outdir,'global_fdr_hits.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(both[order(both$FDR_global), ], file.path(outdir,'both_fdr_hits.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(strict[order(strict$FDR_global), ], file.path(outdir,'strict_nonstate_global_fdr_hits.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
write.table(qc, file.path(outdir,'subtype_qc.tsv'), sep='\t', row.names=FALSE, quote=FALSE)
cat('original=',nrow(all),'removed=',nrow(removed),'remaining=',nrow(kept),
    'global=',nrow(global),'both=',nrow(both),'strict=',nrow(strict),'\n')
