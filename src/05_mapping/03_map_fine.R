#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(SingleR);library(Matrix);library(data.table);library(reticulate)})
use_python(Sys.getenv("RETICULATE_PYTHON", unset=Sys.which("python")),required=TRUE)
opts <- commandArgs(trailingOnly=TRUE)
stopifnot(length(opts) %in% c(2L,3L))
worker <- as.integer(opts[1]); nworkers <- as.integer(opts[2])
limit <- if(length(opts)==3L) as.integer(opts[3]) else Inf
stopifnot(!is.na(worker),!is.na(nworkers),worker>=0L,worker<nworkers,nworkers>=1L,
          is.finite(limit) || is.infinite(limit))
args <- commandArgs(trailingOnly=FALSE)
out <- dirname(normalizePath(sub('^--file=','',args[grepl('^--file=',args)][1])))
staged <- file.path(dirname(out),'singler_l2_19_2026-11-12')
stopifnot(file.exists(file.path(out,'PREPARE_MANIFEST.json')))
genes <- fread(file.path(staged,'genes.tsv'))$gene
lineages <- c('T','B','NK','Monocyte')
models <- lapply(lineages,function(x) readRDS(file.path(out,paste0('trained_',x,'.rds'))))
names(models) <- lineages
cat('MODELS_LOADED\n');flush.console()
sp <- import('scipy.sparse',convert=FALSE)
qdir <- file.path(staged,'query_chunks')
files <- sort(list.files(qdir,pattern='^chunk_[0-9]{4}\\.npz$',full.names=TRUE))
stopifnot(length(files)==151L)
ids <- as.integer(sub('^chunk_([0-9]{4})\\.npz$','\\1',basename(files)))
files <- head(files[ids %% nworkers == worker],limit)
dir.create(file.path(out,'predictions'),showWarnings=FALSE)
cat(sprintf('WORKER_START %d/%d assigned=%d\n',worker,nworkers,length(files)));flush.console()
for(f in files) {
  id <- sub('^chunk_([0-9]{4})\\.npz$','\\1',basename(f))
  target <- file.path(out,'predictions',paste0('fine_',id,'.tsv.gz'))
  if(file.exists(target)) {cat('SKIP',id,'\n');flush.console();next}
  tmp <- paste0(target,'.partial')
  stopifnot(!file.exists(tmp))
  qmeta <- fread(file.path(qdir,paste0('chunk_',id,'.tsv.gz')))
  broad <- fread(file.path(out,'broad_chunks',paste0('chunk_',id,'.tsv.gz')))
  stopifnot(identical(qmeta$row_index,broad$row_index),
            identical(qmeta$donor_id,broad$donor_id),
            all(broad$broad_label %in% c(lineages,'Other')))
  q <- as(t(py_to_r(sp$load_npz(f))),'CsparseMatrix')
  stopifnot(nrow(q)==length(genes),ncol(q)==nrow(qmeta))
  libsize <- Matrix::colSums(q)
  q <- as(t(t(q)/pmax(libsize,1)*10000),'CsparseMatrix')
  q@x <- log1p(q@x)
  rownames(q) <- genes
  n <- ncol(q)
  label <- rep('Not_in_scope_Other',n)
  pruned <- rep(NA_character_,n)
  max_score <- rep(NA_real_,n)
  delta <- rep(NA_real_,n)
  for(lineage in lineages) {
    ix <- which(broad$broad_label==lineage)
    if(!length(ix)) next
    pred <- classifySingleR(q[,ix,drop=FALSE],models[[lineage]],
      fine.tune=TRUE,prune=TRUE,num.threads=2)
    label[ix] <- as.character(pred$labels)
    pruned[ix] <- as.character(pred$pruned.labels)
    max_score[ix] <- apply(as.matrix(pred$scores),1,max)
    delta[ix] <- as.numeric(pred$delta.next)
  }
  ans <- data.table(row_index=qmeta$row_index,donor_id=qmeta$donor_id,
    AIFI_L1=qmeta$AIFI_L1,AIFI_L2=qmeta$AIFI_L2,AIFI_L3=qmeta$AIFI_L3,
    broad_label=broad$broad_label,broad_score=broad$broad_score,
    singleR_fine_label=label,singleR_pruned_label=pruned,
    singleR_max_score=max_score,singleR_delta_next=delta,
    target_19=!(label %in% c('Not_in_scope_Other','Other T')))
  fwrite(ans,tmp,sep='\t',compress='gzip')
  stopifnot(file.rename(tmp,target))
  cat(sprintf('DONE %s cells=%d target19=%d pruned=%d\n',id,n,sum(ans$target_19),
    sum(is.na(ans$singleR_pruned_label)&ans$broad_label!='Other')))
  flush.console()
  rm(qmeta,broad,q,ans,libsize)
  if(exists('pred',inherits=FALSE)) rm(pred)
  gc(verbose=FALSE)
}
cat(sprintf('WORKER_COMPLETE %d\n',worker));flush.console()
