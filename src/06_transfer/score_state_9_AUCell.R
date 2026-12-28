#!/usr/bin/env Rscript
# Frozen OneK1K/Allen AUCell calculation in the same 17,613-gene rank universe.
suppressPackageStartupMessages({library(reticulate);library(Matrix);library(AUCell);library(data.table)})
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2L,args[1] %in% c('onek','allen'))
cohort <- args[1]; out <- normalizePath(args[2],mustWork=TRUE)
use_python(Sys.getenv("RETICULATE_PYTHON", unset=Sys.which("python")),required=TRUE)
h5py <- import('h5py',convert=FALSE); builtins <- import_builtins(convert=FALSE)
source_file <- if(cohort=='onek') '__WORK__/project/onek1k_vte_data/cellxgene/a3f5651f-cd1a-4d26-8165-74964b79b4f2.h5ad' else '__WORK__/project/aging/revision_2026-10-14/02_analysis/scphase_immune_aging_2026-10-26/CD8_T/allen_external/raw/cellxgene_mirror/imm-of-aging_all_cells.cellxgene.h5ad'
meta <- fread(file.path(out,paste0(cohort,'_state_9_selected_cells.tsv.gz')))
setkey(meta,row_index)
fixed <- fread(file.path(out,'state_9_gene_membership.tsv'))
sets <- lapply(split(fixed$gene_symbol,fixed$feature),unique)
genes <- fread(file.path(out,'shared_gene_universe.tsv'))$gene_symbol
feat <- fread(file.path(out,paste0(cohort,'_feature_to_shared.tsv')))
setorder(feat,feature_column)
stopifnot(identical(feat$feature_column,seq.int(0L,nrow(feat)-1L)))
feat_to_shared <- feat$shared_index
stopifnot(length(sets)==9L,all(unlist(sets) %in% genes))
maxrank <- ceiling(.05*length(genes))
h <- h5py$File(source_file,'r'); on.exit(h$close(),add=TRUE)
x <- if(cohort=='onek') h[['X']] else h[['raw/X']]
ptr <- as.numeric(py_to_r(x[['indptr']]$`__getitem__`(builtins$slice(NULL,NULL))))
ncell <- length(ptr)-1L; block <- 1000L
ndir <- file.path(out,paste0(cohort,'_state_9_score_chunks'))
dir.create(ndir,showWarnings=FALSE)
logfile <- file.path(out,paste0(cohort,'_state_9_score.log'))
cat(sprintf('START cohort=%s total=%d selected=%d genes=%d rank=%d at=%s\n',cohort,ncell,nrow(meta),length(genes),maxrank,format(Sys.time(),'%F %T')),file=logfile,append=TRUE)
for(start in seq.int(0L,ncell-1L,by=block)) {
  end <- min(start+block,ncell)
  part <- file.path(ndir,sprintf('scores_%07d_%07d.tsv.gz',start,end))
  if(file.exists(part)) next
  m <- meta[.(start:(end-1L)),nomatch=0L]
  if(nrow(m)==0L) next
  pp <- ptr[(start+1L):(end+1L)]
  a <- pp[1]; b <- pp[length(pp)]
  if(b<=a) stop('No counts for selected block ',start)
  ix <- as.integer(py_to_r(x[['indices']]$`__getitem__`(builtins$slice(builtins$int(a),builtins$int(b)))))
  val <- as.numeric(py_to_r(x[['data']]$`__getitem__`(builtins$slice(builtins$int(a),builtins$int(b)))))
  rows <- rep.int(seq_len(end-start),as.integer(diff(pp)))
  j <- match(rows-1L,m$row_index-start)
  gi <- feat_to_shared[ix+1L]
  keep <- !is.na(j) & !is.na(gi)
  mat <- sparseMatrix(i=as.integer(gi[keep])+1L,j=as.integer(j[keep]),x=val[keep],dims=c(length(genes),nrow(m)),giveCsparse=TRUE)
  rownames(mat) <- genes; colnames(mat) <- as.character(m$row_index)
  set.seed(20261112L+start)
  ranking <- AUCell_buildRankings(mat,plotStats=FALSE,splitByBlocks=TRUE,verbose=FALSE,nCores=1)
  auc <- AUCell_calcAUC(sets,ranking,aucMaxRank=maxrank,normAUC=TRUE,verbose=FALSE,nCores=1)
  sc <- as.data.table(t(as.matrix(getAUC(auc))),keep.rownames='row_index')
  sc[,row_index:=as.integer(row_index)]
  sc <- merge(m,sc,by='row_index',all.x=TRUE,sort=FALSE)
  for(f in names(sets)) {
    label <- fixed[feature==f,unique(subtype)]
    stopifnot(length(label)==1L)
    sc[subtype!=label,(f):=NA_real_]
  }
  tmp <- paste0(part,'.partial')
  fwrite(sc,tmp,sep='\t',na='NA',compress='gzip')
  if(!file.rename(tmp,part)) stop('Rename failed: ',part)
  if(start %% 25000L==0L) cat(sprintf('DONE through=%d selected=%d at=%s\n',end,nrow(m),format(Sys.time(),'%F %T')),file=logfile,append=TRUE)
  rm(ix,val,rows,j,gi,keep,mat,ranking,auc,sc);gc(verbose=FALSE)
}
files <- list.files(ndir,pattern='\\.tsv\\.gz$',full.names=TRUE)
stopifnot(length(files)>0)
scorecols <- names(sets)
sumtab <- NULL
for(f in files) {
  cell <- fread(f)
  long <- melt(cell,id.vars=c('donor_id','subtype'),measure.vars=scorecols,variable.name='feature',value.name='auc',na.rm=TRUE)
  sums <- long[,.(auc_sum=sum(auc),n_cells=.N),by=.(donor_id,subtype,feature)]
  sumtab <- if(is.null(sumtab)) sums else rbind(sumtab,sums)
}
agg <- sumtab[,.(raw_auc_mean=sum(auc_sum)/sum(n_cells),n_cells=sum(n_cells)),by=.(donor_id,subtype,feature)]
agg[n_cells<20,raw_auc_mean:=NA_real_]
fwrite(agg,file.path(out,paste0(cohort,'_donor_state_9_raw_AUCell.tsv')),sep='\t',na='NA')
cat(sprintf('COMPLETE cohort=%s donor_state_rows=%d chunks=%d at=%s\n',cohort,nrow(agg),length(files),format(Sys.time(),'%F %T')),file=logfile,append=TRUE)
