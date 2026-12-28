#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(Seurat);library(Matrix);library(data.table);library(reticulate)})
use_python(Sys.getenv("RETICULATE_PYTHON", unset=Sys.which("python")),required=TRUE)
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1L)
root <- normalizePath(args[1],mustWork=TRUE)
stage <- file.path(root,'broad_pilot_cap10')
out <- file.path(root,'full_broad_5lineage')
dir.create(out,showWarnings=FALSE)
refpath <- file.path(out,'onek_all981_reference_cap10.rds')
genes <- fread(file.path(stage,'shared_genes.tsv'))$gene
if(!file.exists(refpath)) {
  sp <- import('scipy.sparse',convert=FALSE)
  rmeta <- fread(file.path(stage,'reference_cells.tsv'))
  x <- as(t(py_to_r(sp$load_npz(file.path(stage,'reference_cells_by_genes.npz')))),'CsparseMatrix')
  rownames(x) <- genes
  colnames(x) <- paste0('OneK_',rmeta$row_index)
  md <- as.data.frame(rmeta[,.(donor_id,broad)])
  md$broad[md$broad %in% c('CD4_T','CD8_T')] <- 'T'
  md$broad[rmeta$predicted.celltype.l2 %in% c('gdT','MAIT','dnT')] <- 'T'
  rownames(md) <- colnames(x)
  stopifnot(uniqueN(md$donor_id)==981L)
  ref <- CreateSeuratObject(x,meta.data=md,min.cells=0,min.features=0)
  base::rm(x);gc(verbose=FALSE)
  ref <- NormalizeData(ref,verbose=FALSE)
  ref <- FindVariableFeatures(ref,selection.method='vst',nfeatures=2000,verbose=FALSE)
  ref <- ScaleData(ref,features=VariableFeatures(ref),verbose=FALSE)
  ref <- RunPCA(ref,features=VariableFeatures(ref),npcs=30,verbose=FALSE)
  tmp <- paste0(refpath,'.partial')
  saveRDS(ref,tmp,compress=TRUE)
  if(!file.rename(tmp,refpath)) stop('reference save failed')
} else ref <- readRDS(refpath)
cat(sprintf('REFERENCE cells=%d donors=%d classes=%s\n',ncol(ref),uniqueN(ref$donor_id),paste(sort(unique(ref$broad)),collapse=',')))
flush.console()

ad <- import('anndata',convert=FALSE)
b <- import_builtins(convert=FALSE)
a <- ad$read_h5ad('__WORK__/project/aging/revision_2026-10-14/02_analysis/scphase_immune_aging_2026-10-26/CD8_T/allen_external/raw/cellxgene_mirror/imm-of-aging_all_cells.cellxgene.h5ad',backed='r')
on.exit(a$file$close(),add=TRUE)
allgenes <- py_to_r(a$raw$var$gene_symbols$to_numpy())
cols <- match(genes,allgenes)
stopifnot(!anyNA(cols),length(cols)==nrow(ref))
n <- as.integer(py_to_r(a$n_obs))
block <- 10000L
for(start in seq.int(0L,n-1L,by=block)) {
  end <- min(start+block,n)
  file <- file.path(out,sprintf('pred_%07d_%07d.tsv.gz',start,end))
  if(file.exists(file)) next
  raw <- py_to_r(a$raw$X$`__getitem__`(b$slice(as.integer(start),as.integer(end))))
  qmat <- as(t(raw[,cols,drop=FALSE]),'CsparseMatrix')
  rownames(qmat) <- genes
  colnames(qmat) <- paste0('Allen_',start:(end-1L))
  md <- py_to_r(a$obs$iloc[b$slice(as.integer(start),as.integer(end))])
  md <- md[,c('donor_id','AIFI_L1','AIFI_L2','AIFI_L3'),drop=FALSE]
  rownames(md) <- colnames(qmat)
  query <- CreateSeuratObject(qmat,meta.data=md,min.cells=0,min.features=0)
  query <- NormalizeData(query,verbose=FALSE)
  anchors <- FindTransferAnchors(reference=ref,query=query,normalization.method='LogNormalize',
                                reduction='pcaproject',reference.reduction='pca',
                                features=VariableFeatures(ref),dims=1:30,verbose=FALSE)
  pred <- TransferData(anchorset=anchors,refdata=ref$broad,dims=1:30,verbose=FALSE)
  stopifnot(nrow(pred)==ncol(query))
  result <- cbind(data.table(row_index=start:(end-1L)),as.data.table(md),as.data.table(pred))
  tmp <- paste0(file,'.partial')
  fwrite(result,tmp,sep='\t',compress='gzip')
  if(!file.rename(tmp,file)) stop('chunk rename failed: ',file)
  cat(sprintf('DONE %d-%d mean_score=%.4f\n',start,end,mean(result$prediction.score.max)))
  flush.console()
  base::rm(raw,qmat,md,query,anchors,pred,result);gc(verbose=FALSE)
}
files <- list.files(out,pattern='^pred_[0-9]{7}_[0-9]{7}\\.tsv\\.gz$',full.names=TRUE)
stopifnot(length(files)==length(seq.int(0L,n-1L,by=block)))
summary <- rbindlist(lapply(files,function(f) {
  d <- fread(f,select=c('predicted.id','prediction.score.max'))
  d[,.(n=.N,mean_score=mean(prediction.score.max)),by=predicted.id]
}),use.names=TRUE)
summary <- summary[,.(n=sum(n),mean_score=weighted.mean(mean_score,n)),by=predicted.id]
stopifnot(sum(summary$n)==n)
fwrite(summary,file.path(out,'class_summary.tsv'),sep='\t')
writeLines(sprintf('COMPLETE rows=%d files=%d',n,length(files)),file.path(out,'STATUS.txt'))
