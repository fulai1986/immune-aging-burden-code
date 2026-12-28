#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(sandwich)})
args <- commandArgs(trailingOnly=TRUE)
outdir <- normalizePath(dirname(sub('--file=', '', commandArgs()[grep('--file=', commandArgs())][1])), mustWork=TRUE)
base <- '__WORK__/project/aging/revision_2026-10-14/02_analysis/allen_to_onek1k_hierarchical_2026-11-09/singler_after_seurat_broad_l2_19_2026-11-12/02_allen_feature_construction'
onek <- read.delim(file.path(outdir,'onek1k_composition_12_donor_counts.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
allen <- read.delim(file.path(base,'allen_donor_lineage_l2_counts.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
allen_meta <- read.delim(file.path(base,'allen_composition_12_donor.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
allen <- merge(allen, allen_meta[,c('donor_id','age_years','sex','pool')], by='donor_id', all=FALSE, sort=FALSE)
# Harmonize Allen count fields to the frozen OneK1K nomenclature. Its n_NK field is
# the full lineage total, so NK main is the residual after the two explicit NK subtypes.
allen$n_all_cells <- allen$n_all_mapped_cells
allen$n_CD4_T <- allen[['n_CD4+_T']]
allen$n_CD8_T <- allen[['n_CD8+_T']]
allen$n_NK_main <- allen$n_NK - allen$n_NK_CD56bright - allen$n_NK_Proliferating
allen$n_CD16_Monocytes <- allen$n_CD16_Mono
features <- c('CD4_T_per_PBMC','CD8_T_per_PBMC','NK_per_PBMC','B_lineage_per_PBMC','Monocytes_per_PBMC',
              'CD4_Naive_within_CD4_T','CD4_CTL_within_CD4_T','Treg_within_CD4_T','CD8_Naive_within_CD8_T',
              'NK_main_within_NK','B_memory_within_B_lineage','CD16_Mono_within_Monocytes')
# numerator and denominator columns are derived only from frozen lineage/subtype definitions.
numden <- list(
 CD4_T_per_PBMC=c('n_CD4_T','n_all_cells'), CD8_T_per_PBMC=c('n_CD8_T','n_all_cells'),
 NK_per_PBMC=c('n_NK','n_all_cells'), B_lineage_per_PBMC=c('n_B_lineage','n_all_cells'),
 Monocytes_per_PBMC=c('n_Monocytes','n_all_cells'), CD4_Naive_within_CD4_T=c('n_CD4_Naive','n_CD4_T'),
 CD4_CTL_within_CD4_T=c('n_CD4_CTL','n_CD4_T'), Treg_within_CD4_T=c('n_Treg','n_CD4_T'),
 CD8_Naive_within_CD8_T=c('n_CD8_Naive','n_CD8_T'), NK_main_within_NK=c('n_NK_main','n_NK'),
 B_memory_within_B_lineage=c('n_B_memory','n_B_lineage'), CD16_Mono_within_Monocytes=c('n_CD16_Monocytes','n_Monocytes'))
# L1 OneK1K lineage totals are sums of the locked L2 labels.
for (d in list(onek,allen)) {
  d$age_years <- as.numeric(d$age_years)
}
onek$n_CD4_T <- with(onek,n_CD4_Naive+n_CD4_TCM+n_CD4_TEM+n_CD4_CTL+n_CD4_Proliferating+n_Treg)
onek$n_CD8_T <- with(onek,n_CD8_Naive+n_CD8_TCM+n_CD8_TEM+n_CD8_Proliferating)
onek$n_NK <- with(onek,n_NK_main+n_NK_CD56bright+n_NK_Proliferating)
onek$n_B_lineage <- with(onek,n_B_naive+n_B_intermediate+n_B_memory+n_Plasmablast)
onek$n_Monocytes <- with(onek,n_CD14_Mono+n_CD16_Monocytes)
# Ensure oneK aggregation reproduces the archived donor reference values before analysis.
ref <- read.delim(file.path(base,'onek_composition_12_donor_reference.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
onek$age_years <- as.numeric(onek$age_years)
for (f in features) {
  nd <- numden[[f]]
  onek[[f]] <- 100 * onek[[nd[1]]] / onek[[nd[2]]]
}
chk <- merge(onek[,c('donor_id',features)],ref[,c('donor_id',features)],by='donor_id',suffixes=c('_rebuilt','_reference'))
maxdiff <- max(unlist(lapply(features,function(f) abs(chk[[paste0(f,'_rebuilt')]]-chk[[paste0(f,'_reference')]]))),na.rm=TRUE)
if (!is.finite(maxdiff) || maxdiff > 1e-7) stop(sprintf('OneK1K reference reconstruction mismatch: %.8g percentage points',maxdiff))
# Harmonize sex capitalization; preserve each cohort's own pool/batch variable.
onek$sex <- factor(tolower(onek$sex))
allen$sex <- factor(tolower(allen$sex))
onek$pool <- factor(onek$pool)
allen$pool <- trimws(as.character(allen$pool))
allen$pool[allen$pool==''] <- NA_character_
allen$pool <- factor(allen$pool)
allen$age_years <- as.numeric(allen$age_years)
# Compose exactly the requested three analysis sets.
sets <- list(
 'OneK1K_full' = onek[!is.na(onek$age_years),],
 'OneK1K_40_89' = onek[!is.na(onek$age_years) & onek$age_years>=40 & onek$age_years<=89,],
 'Allen_40_89' = allen[!is.na(allen$age_years) & allen$age_years>=40 & allen$age_years<=89,])
# Predefined orientation: +1 means raw feature increases with age in the locked burden direction.
orient <- c(-1,-1,1,-1,1,-1,1,1,-1,1,-1,1); names(orient)<-features
res <- list(); idx<-1
for (setname in names(sets)) {
 d <- sets[[setname]]
 for (f in features) {
   nd <- numden[[f]]; num <- as.numeric(d[[nd[1]]]); den <- as.numeric(d[[nd[2]]])
   pct <- 100*num/den
   valid_s <- is.finite(d$age_years) & is.finite(pct) & is.finite(den) & den>0
   rho <- p_s <- NA_real_
   if (sum(valid_s)>=4 && length(unique(pct[valid_s]))>1 && length(unique(d$age_years[valid_s]))>1) {
     ct <- suppressWarnings(cor.test(d$age_years[valid_s],pct[valid_s],method='spearman',exact=FALSE))
     rho <- unname(ct$estimate); p_s <- ct$p.value
   }
   valid_m <- valid_s & !is.na(d$sex) & !is.na(d$pool) & num>=0 & num<=den
   beta <- se <- lo <- hi <- p_m <- NA_real_
   n_m <- sum(valid_m)
   if (n_m>=10 && length(unique(d$age_years[valid_m]))>1) {
     dm <- data.frame(y=log((num[valid_m]+0.5)/(den[valid_m]-num[valid_m]+0.5)),
                      age_decade=d$age_years[valid_m]/10, sex=droplevels(d$sex[valid_m]), pool=droplevels(d$pool[valid_m]))
     fit <- try(lm(y~age_decade+sex+pool,data=dm),silent=TRUE)
     if (!inherits(fit,'try-error') && 'age_decade' %in% names(coef(fit)) && !is.na(coef(fit)['age_decade'])) {
       V <- sandwich::vcovHC(fit,type='HC1'); beta <- unname(coef(fit)['age_decade']); se <- sqrt(V['age_decade','age_decade'])
       z <- beta/se; p_m <- 2*pnorm(-abs(z)); lo <- beta-qnorm(.975)*se; hi <- beta+qnorm(.975)*se
     }
   }
   res[[idx]] <- data.frame(analysis=setname,feature_id=f,n_spearman=sum(valid_s),spearman_rho=rho,spearman_p=p_s,
      n_adjusted=n_m,age_effect_logit_per_10y=beta,robust_se=se,ci95_low=lo,ci95_high=hi,adjusted_p=p_m,
      frozen_burden_direction=ifelse(orient[[f]]>0,'increasing feature is older-oriented','decreasing feature is older-oriented'),
      oriented_age_effect=beta*orient[[f]], stringsAsFactors=FALSE)
   idx<-idx+1
 }
}
out <- do.call(rbind,res)
out$spearman_fdr <- ave(out$spearman_p,out$analysis,FUN=function(x)p.adjust(x,'BH'))
out$adjusted_fdr <- ave(out$adjusted_p,out$analysis,FUN=function(x)p.adjust(x,'BH'))
out$raw_spearman_direction <- ifelse(out$spearman_rho>0,'positive',ifelse(out$spearman_rho<0,'negative','zero/NA'))
out$adjusted_effect_direction <- ifelse(out$age_effect_logit_per_10y>0,'positive',ifelse(out$age_effect_logit_per_10y<0,'negative','zero/NA'))
write.table(out,file.path(outdir,'composition_12_age_association_results.tsv'),sep='\t',quote=FALSE,row.names=FALSE,na='NA')
# Pairwise sign concordance, unadjusted and adjusted; report counts and features.
pairs <- list(c('OneK1K_full','OneK1K_40_89'),c('OneK1K_40_89','Allen_40_89'))
conc <- list(); ci<-1
for (pair in pairs) for (method in c('spearman_rho','age_effect_logit_per_10y')) {
 a<-out[out$analysis==pair[1],c('feature_id',method)]; b<-out[out$analysis==pair[2],c('feature_id',method)]
 m<-merge(a,b,by='feature_id',suffixes=c('_a','_b')); va<-m[[paste0(method,'_a')]]; vb<-m[[paste0(method,'_b')]]
 ok<-is.finite(va)&is.finite(vb); same<-ok & sign(va)==sign(vb)
 conc[[ci]]<-data.frame(comparison=paste(pair,collapse=' vs '),method=method,n_compared=sum(ok),n_same_direction=sum(same),direction_concordance=sum(same)/sum(ok),features_same_direction=paste(m$feature_id[same],collapse=';'),features_opposite_direction=paste(m$feature_id[ok & !same],collapse=';'));ci<-ci+1
}
write.table(do.call(rbind,conc),file.path(outdir,'composition_12_direction_concordance.tsv'),sep='\t',quote=FALSE,row.names=FALSE,na='NA')
# Cohort/set coverage and processing summary.
coverage <- do.call(rbind,lapply(names(sets),function(nm){
 d<-sets[[nm]]
 data.frame(analysis=nm,n_donors=nrow(d),n_age=sum(!is.na(d$age_years)),
  age_min=min(d$age_years,na.rm=TRUE),age_max=max(d$age_years,na.rm=TRUE),
  n_sex=sum(!is.na(d$sex)),n_pool=sum(!is.na(d$pool)),
  n_unique_pool=length(unique(na.omit(d$pool))),
  n_adjusted_complete=sum(!is.na(d$age_years)&!is.na(d$sex)&!is.na(d$pool)))
}))
write.table(coverage,file.path(outdir,'composition_12_analysis_coverage.tsv'),sep='\t',quote=FALSE,row.names=FALSE)
writeLines(sprintf('OneK1K reconstruction maximum absolute discrepancy against archived donor proportions: %.12g percentage points.',maxdiff),file.path(outdir,'onek_reference_reconstruction_check.txt'))
cat('Max reference discrepancy:',format(maxdiff,digits=12),'\n')
print(coverage)
print(out[!is.na(out$adjusted_fdr) & out$adjusted_fdr<0.05,c('analysis','feature_id','spearman_rho','spearman_fdr','age_effect_logit_per_10y','ci95_low','ci95_high','adjusted_fdr')],row.names=FALSE)
print(do.call(rbind,conc),row.names=FALSE)
