suppressPackageStartupMessages({library(edgeR); library(Matrix); library(data.table)})
out <- dirname(normalizePath(sub('^--file=', '', commandArgs()[grep('^--file=',commandArgs())])))
meta <- fread(file.path(out,'samples.tsv'),data.table=FALSE)
genes <- fread(file.path(out,'genes.tsv'),data.table=FALSE)
con <- gzfile(file.path(out,'counts_genes_by_donor.mtx.gz'),'rt')
counts <- readMM(con); close(con)
stopifnot(nrow(counts)==nrow(genes),ncol(counts)==nrow(meta))
stopifnot(all(counts@x >= 0),all(counts@x == floor(counts@x)))
counts <- as.matrix(counts)
rownames(counts) <- genes$gene_id
colnames(counts) <- meta$sample_id
meta$cmv <- relevel(factor(meta$cmv),ref='Negative')
meta$sex <- factor(meta$sex)
meta$pool <- factor(meta$pool)
design <- model.matrix(~ cmv + age_years + sex + pool,data=meta)
stopifnot(nrow(design)==223,qr(design)$rank==ncol(design),ncol(design)==20)
stopifnot('cmvPositive' %in% colnames(design))
y <- DGEList(counts=counts,genes=genes)
keep <- filterByExpr(y,design=design)
stopifnot(sum(keep)>1000)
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
fwrite(tab,file.path(out,'cmv_gene_results.tsv'),sep='\t')
fwrite(data.table(gene_id=genes$gene_id,gene_symbol=genes$gene_symbol,
                  passed_filter=keep),file.path(out,'gene_filter_qc.tsv'),sep='\t')
qc <- data.table(cohort='Allen',subtype='CD8 TEM',n_donors=nrow(meta),
                 n_cmv_positive=sum(meta$cmv=='Positive'),
                 n_cmv_negative=sum(meta$cmv=='Negative'),
                 n_genes_raw=nrow(genes),n_genes_tested=sum(keep),
                 n_genes_fdr_0_05=sum(tab$FDR<.05),
                 design_columns=ncol(design),design_rank=qr(design)$rank,
                 residual_df=nrow(design)-qr(design)$rank,
                 model='~ cmv + age_years + sex + pool',
                 test='edgeR robust quasi-likelihood F test',
                 fdr='BH across expression-filtered genes')
fwrite(qc,file.path(out,'model_qc.tsv'),sep='\t')
print(qc)
