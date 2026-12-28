#!/usr/bin/env Rscript
# Score all depth-matched blocks with the frozen AUCell gene universe and settings.
suppressPackageStartupMessages({library(Matrix);library(AUCell);library(data.table)})
root <- '__WORK__/project'
base <- file.path(root,'aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/02_allen_feature_construction')
out <- file.path(root,'aging/revision_2026-12-04/02_analysis/allen_depthmatched_full')
blocks <- file.path(out,'blocks')
score_dir <- file.path(out,'scores')
dir.create(score_dir,recursive=TRUE,showWarnings=FALSE)
membership <- fread(file.path(base,'state_9_gene_membership.tsv'))
sets <- lapply(split(membership$gene_symbol,membership$feature),unique)
genes <- fread(file.path(base,'shared_gene_universe.tsv'))$gene_symbol
stopifnot(length(genes)==17613L,length(sets)==9L)
files <- sort(list.files(blocks,pattern='^block_[0-9]{4}\\.mtx$',full.names=TRUE))
if (length(files)==0L) stop('No matched matrices found')
log_path <- file.path(out,'score_blocks.tsv')
if (!file.exists(log_path)) cat('block\tn_cells\tseconds\toutput_bytes\n',file=log_path)
total <- 0L
for (k in seq_along(files)) {
  path <- files[k]
  block <- as.integer(sub('^block_([0-9]{4})\\.mtx$','\\1',basename(path)))
  start <- block*1000L
  dest <- file.path(score_dir,sprintf('scores_%07d_%07d.tsv.gz',start,start+1000L))
  if (file.exists(dest)) {
    total <- total + nrow(fread(file.path(blocks,sprintf('block_%04d.tsv.gz',block)),select='row_index'))
    next
  }
  t0 <- proc.time()[['elapsed']]
  m <- fread(file.path(blocks,sprintf('block_%04d.tsv.gz',block)))
  mat <- as(readMM(path),'CsparseMatrix')
  stopifnot(nrow(mat)==length(genes),ncol(mat)==nrow(m))
  rownames(mat) <- genes
  colnames(mat) <- as.character(m$row_index)
  set.seed(20261112L+start)
  ranking <- AUCell_buildRankings(mat,plotStats=FALSE,splitByBlocks=TRUE,verbose=FALSE,nCores=1)
  auc <- AUCell_calcAUC(sets,ranking,aucMaxRank=881,normAUC=TRUE,verbose=FALSE,nCores=1)
  sc <- as.data.table(t(as.matrix(getAUC(auc))),keep.rownames='row_index')
  sc[,row_index:=as.integer(row_index)]
  sc <- merge(m[,.(row_index,donor_id,subtype)],sc,by='row_index',all.x=TRUE,sort=FALSE)
  for (feature in names(sets)) {
    required_subtype <- unique(membership$subtype[membership$feature==feature])
    stopifnot(length(required_subtype)==1L)
    sc[sc$subtype!=required_subtype,(feature):=NA_real_]
  }
  tmp <- paste0(dest,'.partial')
  fwrite(sc,tmp,sep='\t',na='NA',compress='gzip')
  if (!file.rename(tmp,dest)) stop('Cannot rename ',tmp)
  secs <- proc.time()[['elapsed']]-t0
  cat(sprintf('%d\t%d\t%.4f\t%d\n',block,nrow(m),secs,file.info(dest)$size),file=log_path,append=TRUE)
  total <- total + nrow(m)
  if (k %% 100L==0L) cat(sprintf('SCORED block=%d done=%d/%d cells=%d\n',block,k,length(files),total),flush=TRUE)
  rm(m,mat,ranking,auc,sc);gc(verbose=FALSE)
}
cat(sprintf('SCORE COMPLETE blocks=%d cells=%d\n',length(files),total),flush=TRUE)
