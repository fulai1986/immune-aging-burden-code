#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(SingleR);library(Matrix);library(data.table);library(reticulate)})
use_python(Sys.getenv("RETICULATE_PYTHON", unset=Sys.which("python")),required=TRUE)
lineage <- commandArgs(trailingOnly=TRUE)
stopifnot(length(lineage)==1L,lineage %in% c('T','B','NK','Monocyte'))
args <- commandArgs(trailingOnly=FALSE)
out <- dirname(normalizePath(sub('^--file=','',args[grepl('^--file=',args)][1])))
staged <- file.path(dirname(out),'singler_l2_19_2026-11-12')
stopifnot(file.exists(file.path(out,'PREPARE_MANIFEST.json')))
targets <- list(T=c('CD4 Naive','CD4 TCM','CD4 TEM','CD4 CTL','CD4 Proliferating','Treg',
                    'CD8 Naive','CD8 TCM','CD8 TEM','CD8 Proliferating'),
                B=c('B naive','B intermediate','B memory','Plasmablast'),
                NK=c('NK','NK_CD56bright','NK Proliferating'),
                Monocyte=c('CD14 Mono','CD16 Mono'))
target <- file.path(out,paste0('trained_',lineage,'.rds'))
stopifnot(!file.exists(target))
genes <- fread(file.path(staged,'genes.tsv'))$gene
meta <- fread(file.path(staged,'reference_metadata.tsv.gz'),select=c('row_index','donor_id','label'))
stopifnot(nrow(meta)==1208264L,uniqueN(meta$label)==19L)
sp <- import('scipy.sparse',convert=FALSE)
files <- sort(list.files(file.path(staged,'ref_chunks'),pattern='^counts_[0-9]{4}\\.npz$',full.names=TRUE))
stopifnot(length(files)==61L)
parts <- list(); labs <- character(); donor <- character()
for(j in seq_along(files)) {
  lo <- (j-1L)*20000L+1L; hi <- min(j*20000L,nrow(meta))
  ix <- which(meta$label[lo:hi] %in% targets[[lineage]])
  if(!length(ix)) next
  x <- as(t(py_to_r(sp$load_npz(files[j]))),'CsparseMatrix')
  x <- x[,ix,drop=FALSE]
  libsize <- Matrix::colSums(x)
  x <- as(t(t(x)/pmax(libsize,1)*10000),'CsparseMatrix')
  x@x <- log1p(x@x)
  parts[[length(parts)+1L]] <- x
  labs <- c(labs,meta$label[lo:hi][ix])
  donor <- c(donor,meta$donor_id[lo:hi][ix])
  if(j %% 10L==0L) {cat(sprintf('LOAD %s chunk=%d cells=%d\n',lineage,j,length(labs)));flush.console()}
}
if(lineage=='T') {
  other <- fread(file.path(out,'other_t_metadata.tsv.gz'))
  x <- as(t(py_to_r(sp$load_npz(file.path(out,'other_t_counts.npz')))),'CsparseMatrix')
  stopifnot(ncol(x)==nrow(other),nrow(x)==length(genes))
  libsize <- Matrix::colSums(x)
  x <- as(t(t(x)/pmax(libsize,1)*10000),'CsparseMatrix')
  x@x <- log1p(x@x)
  parts[[length(parts)+1L]] <- x
  labs <- c(labs,rep('Other T',ncol(x)))
  donor <- c(donor,other$donor_id)
}
ref <- do.call(cbind,parts)
rm(parts);gc(verbose=FALSE)
stopifnot(nrow(ref)==length(genes),ncol(ref)==length(labs),length(donor)==length(labs),
          uniqueN(donor)>=978L,setequal(unique(labs),c(targets[[lineage]],if(lineage=='T') 'Other T')))
rownames(ref) <- genes
cat(sprintf('TRAIN_START lineage=%s cells=%d donors=%d labels=%d\n',lineage,ncol(ref),uniqueN(donor),uniqueN(labs)))
flush.console()
trained <- trainSingleR(ref,labels=labs,test.genes=genes,
  de.method='classic',aggr.ref=TRUE,num.threads=4)
tmp <- paste0(target,'.partial')
stopifnot(!file.exists(tmp))
saveRDS(trained,tmp,compress=TRUE)
stopifnot(file.rename(tmp,target))
cat(sprintf('TRAIN_COMPLETE lineage=%s bytes=%d\n',lineage,file.info(target)$size));flush.console()
