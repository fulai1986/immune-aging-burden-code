#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(edgeR))
root <- '__WORK__/project/aging/revision_2026-11-30/02_analysis/continuous_iaa_all_donors'
count_dir <- file.path(root,'pseudobulk_counts')
manifest <- read.delim(file.path(root,'eligible_donor_subtype_samples.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
genes <- read.delim(file.path(root,'gene_annotation.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
feas <- read.delim(file.path(root,'subtype_feasibility.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
subtypes <- feas$subtype[feas$model_eligible %in% c('True','TRUE')]
stopifnot(length(subtypes)==14L, nrow(manifest)==9182L, nrow(genes)==35528L)

fits <- vector('list',length(subtypes)); names(fits) <- subtypes
qc <- vector('list',length(subtypes)); names(qc) <- subtypes
for (st in subtypes) {
  d <- manifest[manifest$subtype==st, , drop=FALSE]
  d <- d[order(d$sample_id), , drop=FALSE]
  path <- file.path(count_dir,paste0(gsub('[^A-Za-z0-9]+','_',st),'.int32.bin'))
  con <- file(path,'rb')
  vals <- readBin(con,what='integer',n=nrow(d)*nrow(genes),size=4,endian=.Platform$endian)
  close(con)
  stopifnot(length(vals)==nrow(d)*nrow(genes), all(vals>=0L))
  counts <- t(matrix(vals,nrow=nrow(d),ncol=nrow(genes),byrow=TRUE))
  rownames(counts) <- genes$gene_id
  colnames(counts) <- d$sample_id
  d$sex <- factor(d$sex)
  d$pool <- factor(d$pool)
  d$age <- as.numeric(d$age)
  d$IAA10 <- as.numeric(d$IAA10)
  design <- model.matrix(~ IAA10 + age + sex + pool, data=d)
  stopifnot(qr(design)$rank==ncol(design), nrow(design)-ncol(design)>=20L)
  coef_idx <- match('IAA10',colnames(design)); stopifnot(!is.na(coef_idx))

  y <- DGEList(counts=counts,genes=genes)
  keep <- filterByExpr(y,design=design)
  y <- y[keep,,keep.lib.sizes=FALSE]
  stopifnot(nrow(y)>1000L)
  y <- calcNormFactors(y,method='TMM')
  y <- estimateDisp(y,design=design,robust=TRUE)
  fit <- glmQLFit(y,design=design,robust=TRUE)
  test <- glmQLFTest(fit,coef=coef_idx)
  tab <- as.data.frame(test$table)
  tab$gene_id <- y$genes$gene_id
  tab$gene_name <- y$genes$gene_name
  tab$subtype <- st
  tab$n_donors <- nrow(d)
  tab$n_pseudobulk <- nrow(d)
  tab$IAA_unit <- 'per 10 IAA units'
  tab$beta_IAA10 <- tab$logFC
  tab$FDR_local <- p.adjust(tab$PValue,method='BH')
  fits[[st]] <- tab[,c('subtype','gene_id','gene_name','n_donors','n_pseudobulk','logFC','beta_IAA10','logCPM','F','PValue','FDR_local')]
  qc[[st]] <- data.frame(subtype=st,n_donors=nrow(d),n_pseudobulk=nrow(d),n_cells=sum(d$n_cells),
    design_columns=ncol(design),residual_df=nrow(design)-ncol(design),genes_source=nrow(genes),
    genes_tested=nrow(y),min_tmm_factor=min(y$samples$norm.factors),max_tmm_factor=max(y$samples$norm.factors),
    common_dispersion=y$common.dispersion,local_fdr_lt_005=sum(tab$FDR_local<0.05))
  cat(sprintf('%s: %d donors; %d genes retained/tested; resid df=%d\n',st,nrow(d),nrow(y),nrow(design)-ncol(design)))
  rm(counts,y,fit,test,tab,vals)
  gc(verbose=FALSE)
}
results <- do.call(rbind,fits)
results$FDR_global <- p.adjust(results$PValue,method='BH')
results$direction <- ifelse(results$beta_IAA10>0,'higher_as_IAA_increases','lower_as_IAA_increases')
state <- read.delim('__WORK__/project/aging/revision_2026-11-29/02_analysis/nonstate_audit/state_gene_union.tsv',stringsAsFactors=FALSE)
state_genes <- unique(state$gene_name)
hemoglobin <- c('HBA1','HBA2','HBB','HBD','HBE1','HBG1','HBG2','HBM','HBQ1','HBZ')
results$is_state_gene <- results$gene_name %in% state_genes
results$is_hemoglobin_gene <- results$gene_name %in% hemoglobin
results$exclude_downstream <- results$is_state_gene | results$is_hemoglobin_gene
results <- results[order(results$FDR_global,results$PValue),]
filtered <- results[!results$exclude_downstream,]
hits <- results[results$FDR_global<0.05,]
filtered_hits <- filtered[filtered$FDR_global<0.05,]
write_gz <- function(x,path) { con <- gzfile(path,'wt'); on.exit(close(con)); write.table(x,con,sep='\t',quote=FALSE,row.names=FALSE) }
write_gz(results,file.path(root,'continuous_iaa_all_tested_results.tsv.gz'))
write_gz(filtered,file.path(root,'continuous_iaa_downstream_gene_filtered_results.tsv.gz'))
write.table(hits,file.path(root,'continuous_iaa_global_fdr_hits_all_genes.tsv'),sep='\t',quote=FALSE,row.names=FALSE)
write.table(filtered_hits,file.path(root,'continuous_iaa_global_fdr_hits_downstream_genes.tsv'),sep='\t',quote=FALSE,row.names=FALSE)
qc_df <- do.call(rbind,qc)
qc_df$global_fdr_lt_005 <- vapply(qc_df$subtype,function(s)sum(results$subtype==s & results$FDR_global<0.05),integer(1))
qc_df$downstream_global_fdr_lt_005 <- vapply(qc_df$subtype,function(s)sum(filtered$subtype==s & filtered$FDR_global<0.05),integer(1))
write.table(qc_df,file.path(root,'edgeR_QL_subtype_qc.tsv'),sep='\t',quote=FALSE,row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(root,'sessionInfo.txt'))
cat(sprintf('All tests: %d gene-subtype pairs across %d subtypes; global FDR<0.05: %d; after State+hemoglobin exclusion: %d\n',
  nrow(results),length(subtypes),nrow(hits),nrow(filtered_hits)))
