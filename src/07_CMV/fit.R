suppressPackageStartupMessages({library(edgeR); library(Matrix); library(data.table)})
here <- dirname(normalizePath(sub('^--file=', '', commandArgs()[grep('^--file=',commandArgs())])))
parent <- dirname(here)
meta <- fread(file.path(parent,'samples.tsv'),data.table=FALSE)
genes <- fread(file.path(parent,'genes.tsv'),data.table=FALSE)
filter <- fread(file.path(parent,'gene_filter_qc.tsv'),data.table=FALSE)
primary <- fread(file.path(parent,'cmv_gene_results.tsv'),data.table=FALSE)
con <- gzfile(file.path(parent,'counts_genes_by_donor.mtx.gz'),'rt')
counts <- readMM(con); close(con)
stopifnot(nrow(counts)==nrow(genes),ncol(counts)==nrow(meta))
stopifnot(identical(genes$gene_id,filter$gene_id))
stopifnot(all(meta$n_cells>=20),length(unique(meta$donor_id))==223)
counts <- as.matrix(counts)
rownames(counts) <- genes$gene_id
colnames(counts) <- meta$sample_id
meta$cmv <- relevel(factor(meta$cmv),ref='Negative')
meta$sex <- factor(meta$sex)
meta$pool <- factor(meta$pool)
meta$log10_n_cells <- log10(meta$n_cells)
design <- model.matrix(~ cmv + age_years + sex + pool + log10_n_cells,data=meta)
stopifnot(nrow(design)==223,qr(design)$rank==ncol(design),ncol(design)==21)
stopifnot('cmvPositive' %in% colnames(design))
y <- DGEList(counts=counts,genes=genes)
# Identical expression-filtered gene universe to the primary model.
keep <- filter$passed_filter
stopifnot(sum(keep)==11588,setequal(genes$gene_id[keep],primary$gene_id))
y <- y[keep,,keep.lib.sizes=FALSE]
y <- calcNormFactors(y,method='TMM')
y <- estimateDisp(y,design,robust=TRUE)
fit <- glmQLFit(y,design,robust=TRUE)
test <- glmQLFTest(fit,coef='cmvPositive')
tab <- topTags(test,n=Inf,sort.by='none')$table
stopifnot(nrow(tab)==sum(keep),identical(rownames(tab),rownames(y$counts)))
tab$gene_id <- rownames(tab)
tab$FDR <- p.adjust(tab$PValue,method='BH')
tab <- tab[,c('gene_id','gene_symbol','logFC','logCPM','F','PValue','FDR')]
setnames(tab,c('logFC','PValue'),c('log2FC_CMV_positive_vs_negative','P'))
tab <- tab[order(tab$P),]
fwrite(tab,file.path(here,'cmv_gene_results_cellcount_adjusted.tsv'),sep='\t')
cmp <- merge(primary[,c('gene_id','gene_symbol','log2FC_CMV_positive_vs_negative','P','FDR')],
             tab[,c('gene_id','log2FC_CMV_positive_vs_negative','P','FDR')],
             by='gene_id',suffixes=c('_primary','_cellcount'),sort=FALSE)
stopifnot(nrow(cmp)==11588)
cmp$primary_significant <- cmp$FDR_primary<.05
cmp$cellcount_significant <- cmp$FDR_cellcount<.05
cmp$sign_same <- sign(cmp$log2FC_CMV_positive_vs_negative_primary)==
                 sign(cmp$log2FC_CMV_positive_vs_negative_cellcount)
cmp$delta_log2FC <- cmp$log2FC_CMV_positive_vs_negative_cellcount-
                    cmp$log2FC_CMV_positive_vs_negative_primary
fwrite(cmp,file.path(here,'primary_vs_cellcount_gene_comparison.tsv'),sep='\t')
qc <- data.table(cohort='Allen',subtype='CD8 TEM',n_donors=nrow(meta),
                 n_cmv_positive=sum(meta$cmv=='Positive'),
                 n_cmv_negative=sum(meta$cmv=='Negative'),
                 n_genes_tested=nrow(tab),n_sig_primary=sum(cmp$primary_significant),
                 n_sig_cellcount=sum(cmp$cellcount_significant),
                 n_sig_both=sum(cmp$primary_significant & cmp$cellcount_significant),
                 n_sig_primary_only=sum(cmp$primary_significant & !cmp$cellcount_significant),
                 n_sig_cellcount_only=sum(!cmp$primary_significant & cmp$cellcount_significant),
                 n_sign_same=sum(cmp$sign_same),design_columns=ncol(design),
                 design_rank=qr(design)$rank,residual_df=nrow(design)-qr(design)$rank,
                 model='~ cmv + age_years + sex + pool + log10_n_cells',
                 fdr='BH across same 11588 genes as primary model')
fwrite(qc,file.path(here,'model_qc.tsv'),sep='\t')
print(qc)
