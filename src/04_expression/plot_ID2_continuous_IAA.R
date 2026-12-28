#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(edgeR)
  library(ggplot2)
  library(patchwork)
  library(svglite)
})

base <- normalizePath(file.path(dirname(sub('--file=', '', commandArgs(FALSE)[grep('--file=', commandArgs(FALSE))][1])), '..', '..'), mustWork=TRUE)
out <- dirname(normalizePath(file.path(dirname(sub('--file=', '', commandArgs(FALSE)[grep('--file=', commandArgs(FALSE))][1])), 'placeholder'), mustWork=FALSE))
# Resolve inputs from the established continuous-IAA analysis directory.
base <- normalizePath(file.path(dirname(sub('--file=', '', commandArgs(FALSE)[grep('--file=', commandArgs(FALSE))][1])), '..', '..'), mustWork=TRUE)
out <- normalizePath(dirname(sub('--file=', '', commandArgs(FALSE)[grep('--file=', commandArgs(FALSE))][1])), mustWork=TRUE)

manifest <- read.delim(file.path(base, 'eligible_donor_subtype_samples.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
genes <- read.delim(file.path(base, 'gene_annotation.tsv'), check.names=FALSE, stringsAsFactors=FALSE)
expected <- read.delim(gzfile(file.path(base, 'continuous_iaa_all_tested_results.tsv.gz')), check.names=FALSE, stringsAsFactors=FALSE)
extreme <- read.delim(gzfile(file.path(dirname(base), 'global_globin_exclusion', 'all_tested_globins_excluded.tsv.gz')), check.names=FALSE, stringsAsFactors=FALSE)

symbol_rows <- genes[genes$gene_name == 'ID2', , drop=FALSE]
stopifnot(nrow(symbol_rows) == 1L)
gene_id <- symbol_rows$gene_id[[1]]
stopifnot(gene_id == 'ENSG00000115738')
subtypes <- c('CD8 Naive', 'CD8 TEM')
colors <- c('CD8 Naive'='#4F81BD', 'CD8 TEM'='#D95F63')

read_counts <- function(st, d, genes) {
  fname <- paste0(gsub('[^A-Za-z0-9]+', '_', st), '.int32.bin')
  con <- file(file.path(base, 'pseudobulk_counts', fname), 'rb')
  on.exit(close(con))
  v <- readBin(con, integer(), n=nrow(d)*nrow(genes), size=4, endian=.Platform$endian)
  stopifnot(length(v) == nrow(d)*nrow(genes), all(v >= 0L))
  m <- t(matrix(v, nrow=nrow(d), ncol=nrow(genes), byrow=TRUE))
  rownames(m) <- genes$gene_id
  colnames(m) <- d$sample_id
  stopifnot(all(as.numeric(colSums(m)) == d$library_size))
  m
}

plot_rows <- list(); pred_rows <- list(); summary_rows <- list()
for (st in subtypes) {
  d <- manifest[manifest$subtype == st, , drop=FALSE]
  d <- d[order(d$sample_id), , drop=FALSE]
  stopifnot(nrow(d) == length(unique(d$donor_id)), all(d$n_cells >= 20),
            all(complete.cases(d[, c('immune_age_acceleration','age','sex','pool')])))
  d$age <- as.numeric(d$age)
  d$IAA10 <- as.numeric(d$immune_age_acceleration) / 10
  d$sex <- droplevels(factor(d$sex))
  d$pool <- droplevels(factor(d$pool))
  design <- model.matrix(~ IAA10 + age + sex + pool, data=d)
  stopifnot(qr(design)$rank == ncol(design), nrow(design)-ncol(design) >= 20)

  cat('Starting', st, 'with', nrow(d), 'donors\n'); flush.console()
  counts <- read_counts(st, d, genes)
  y <- DGEList(counts=counts, genes=genes)
  keep <- filterByExpr(y, design=design)
  y <- y[keep, , keep.lib.sizes=FALSE]
  stopifnot(gene_id %in% rownames(y))
  y <- calcNormFactors(y, method='TMM')
  cat('Estimating dispersion for', st, '\n'); flush.console()
  y <- estimateDisp(y, design=design, robust=TRUE)
  cat('Fitting QL model for', st, '\n'); flush.console()
  fit <- glmQLFit(y, design=design, robust=TRUE)
  test <- glmQLFTest(fit, coef=match('IAA10', colnames(design)))
  id2_i <- match(gene_id, rownames(y))
  tab <- test$table[id2_i, , drop=FALSE]
  beta_log2 <- unname(tab$logFC)
  pvalue <- unname(tab$PValue)
  full <- expected[expected$gene_id == gene_id & expected$subtype == st, , drop=FALSE]
  cat('Re-fit check', st, 'beta=', beta_log2, 'P=', pvalue, '\n'); flush.console()
  stopifnot(nrow(full) == 1L,
            isTRUE(all.equal(beta_log2, full$beta_IAA10, tolerance=1e-6)),
            isTRUE(all.equal(pvalue, full$PValue, tolerance=1e-6)),
            nrow(d) == full$n_donors)

  # edgeR's robust QL coefficient covariance is on the natural-log scale;
  # s2.post supplies the empirical-Bayes QL variance. Convert to log2 units.
  coef_nat <- as.numeric(fit$coefficients[id2_i, ])
  names(coef_nat) <- colnames(fit$coefficients)
  stopifnot(length(fit$s2.post) %in% c(1L, nrow(fit$coefficients)),
            length(fit$average.ql.dispersion) %in% c(1L, nrow(fit$coefficients)),
            length(fit$dispersion) %in% c(1L, nrow(fit$coefficients)))
  s2_i <- rep_len(fit$s2.post, nrow(fit$coefficients))[id2_i]
  ql_i <- rep_len(fit$average.ql.dispersion, nrow(fit$coefficients))[id2_i]
  disp_i <- rep_len(fit$dispersion, nrow(fit$coefficients))[id2_i]
  mu_fit <- as.numeric(fit$fitted.values[id2_i, ])
  # Preserve compact model quantities so figure generation can resume without refitting.
  saveRDS(list(gene_id=gene_id, subtype=st, coefficients=coef_nat,
       design=design, fitted_mu=mu_fit, dispersion=disp_i, average_ql_dispersion=ql_i,
       s2_post=s2_i), file.path(out,paste0('ID2_fit_checkpoint_',gsub('[^A-Za-z0-9]+','_',st),'.rds')))
  phi_fit <- disp_i / ql_i
  w_fit <- mu_fit / (1 + phi_fit * mu_fit)
  cov_nat <- solve(crossprod(design, design * w_fit)) * s2_i
  dimnames(cov_nat) <- list(colnames(design), colnames(design))
  cov_log2 <- cov_nat / (log(2)^2)
  se_beta <- sqrt(cov_log2['IAA10','IAA10'])
  ci_beta <- beta_log2 + c(-1,1)*qnorm(.975)*se_beta

  eff_lib <- y$samples$lib.size * y$samples$norm.factors
  cpm <- cpm(y, log=FALSE, normalized.lib.sizes=TRUE)
  id2_counts <- as.numeric(counts[gene_id, ])
  id2_cpm <- as.numeric(cpm[gene_id, ])
  stopifnot(all(is.finite(id2_cpm)), all(id2_cpm > 0))
  donor_dat <- data.frame(donor_id=d$donor_id, sample_id=d$sample_id, subtype=st,
    IAA_years=d$immune_age_acceleration, IAA10=d$IAA10, age=d$age, sex=d$sex, pool=d$pool,
    n_cells=d$n_cells, library_size=d$library_size, effective_library_size=eff_lib,
    ID2_raw_count=id2_counts, ID2_normalized_CPM=id2_cpm,
    ID2_log2_normalized_CPM=log2(id2_cpm), stringsAsFactors=FALSE)

  # Conditional model predictions at median age and modal sex/pool. The edgeR
  # offset (effective library size) cancels when expressing fitted abundance as CPM.
  modal <- function(x) names(which.max(table(x)))[1]
  age_ref <- median(d$age)
  sex_ref <- modal(d$sex)
  pool_ref <- modal(d$pool)
  xr <- range(d$immune_age_acceleration)
  grid <- data.frame(IAA10=seq(xr[1]/10, xr[2]/10, length.out=200), age=age_ref,
    sex=factor(sex_ref, levels=levels(d$sex)), pool=factor(pool_ref, levels=levels(d$pool)))
  X <- model.matrix(~ IAA10 + age + sex + pool, data=grid,
                    contrasts.arg=attr(design, 'contrasts'))
  X <- X[, names(coef_nat), drop=FALSE]
  eta <- as.numeric(X %*% coef_nat)
  se_eta <- sqrt(pmax(0, rowSums((X %*% cov_nat) * X)))
  pred <- data.frame(subtype=st, IAA_years=grid$IAA10*10,
    predicted_log2_CPM=log2(1e6) + eta/log(2),
    lower_log2_CPM=log2(1e6) + (eta-1.96*se_eta)/log(2),
    upper_log2_CPM=log2(1e6) + (eta+1.96*se_eta)/log(2),
    age_reference=age_ref, sex_reference=sex_ref, pool_reference=pool_ref)

  # Partial-response version: subtract estimated age/sex/pool contributions,
  # retaining the intercept and IAA component from the same edgeR model.
  nuis <- setdiff(names(coef_nat), c('(Intercept)','IAA10'))
  X_obs <- model.matrix(~ IAA10 + age + sex + pool, data=d,
                        contrasts.arg=attr(design, 'contrasts'))
  X_obs <- X_obs[, names(coef_nat), drop=FALSE]
  nuisance_log2 <- if (length(nuis)) as.numeric(X_obs[,nuis,drop=FALSE] %*% coef_nat[nuis])/log(2) else rep(0,nrow(d))
  donor_dat$ID2_covariate_adjusted_log2_CPM <- donor_dat$ID2_log2_normalized_CPM - nuisance_log2
  pred$adjusted_response_fit <- log2(1e6) + (coef_nat['(Intercept)'] + coef_nat['IAA10']*grid$IAA10)/log(2)
  x_design <- cbind('(Intercept)'=1, IAA10=grid$IAA10)
  vc_sub <- cov_nat[c('(Intercept)','IAA10'), c('(Intercept)','IAA10'), drop=FALSE]
  pred_se_adj <- sqrt(pmax(0,rowSums((x_design %*% vc_sub)*x_design))) / log(2)
  pred$adjusted_response_lower <- pred$adjusted_response_fit - 1.96*pred_se_adj
  pred$adjusted_response_upper <- pred$adjusted_response_fit + 1.96*pred_se_adj

  ex <- extreme[extreme$gene_id == gene_id & extreme$subtype == st, , drop=FALSE]
  stopifnot(nrow(ex) == 1L)
  summary_rows[[st]] <- data.frame(gene_id=gene_id, gene_name='ID2', subtype=st,
    n_donors=nrow(d), n_cells=sum(d$n_cells), median_cells_per_donor_L2=median(d$n_cells),
    min_cells_per_donor_L2=min(d$n_cells), max_cells_per_donor_L2=max(d$n_cells),
    IAA_min=min(d$immune_age_acceleration), IAA_max=max(d$immune_age_acceleration),
    ID2_detected_donors=sum(id2_counts>0), ID2_detection_fraction=mean(id2_counts>0),
    extreme_n_low=ex$n_low, extreme_n_high=ex$n_high, extreme_logFC=ex$logFC,
    extreme_FDR_global=ex$FDR_global, continuous_beta_IAA10=beta_log2,
    continuous_SE=se_beta, continuous_CI_lower=ci_beta[1], continuous_CI_upper=ci_beta[2],
    continuous_PValue=pvalue, continuous_FDR_global=full$FDR_global,
    direction_concordant=sign(ex$logFC)==sign(beta_log2), age_reference=age_ref,
    sex_reference=sex_ref, pool_reference=pool_ref, stringsAsFactors=FALSE)

  plot_rows[[st]] <- donor_dat
  pred_rows[[st]] <- pred
  # Write verified subtype-level checkpoints before fitting the next subtype.
  write.table(do.call(rbind, plot_rows), file.path(out,'ID2_donor_level_plot_data.tsv'), sep='\t', quote=FALSE, row.names=FALSE)
  write.table(do.call(rbind, pred_rows), file.path(out,'ID2_model_prediction_data.tsv'), sep='\t', quote=FALSE, row.names=FALSE)
  write.table(do.call(rbind, summary_rows), file.path(out,'ID2_IAA_effect_summary.tsv'), sep='\t', quote=FALSE, row.names=FALSE)
  cat('Completed', st, '\n'); flush.console()
  rm(counts,y,fit,test)
  gc(verbose=FALSE)
}

plot_data <- do.call(rbind, plot_rows)
pred_data <- do.call(rbind, pred_rows)
effect <- do.call(rbind, summary_rows)
write.table(plot_data, file.path(out,'ID2_donor_level_plot_data.tsv'), sep='\t', quote=FALSE, row.names=FALSE)
write.table(pred_data, file.path(out,'ID2_model_prediction_data.tsv'), sep='\t', quote=FALSE, row.names=FALSE)
write.table(effect, file.path(out,'ID2_IAA_effect_summary.tsv'), sep='\t', quote=FALSE, row.names=FALSE)

# Two panels share axes and the true donor-level support; no pseudo-replicated cells.
font_family <- 'Arial'
common_x <- range(plot_data$IAA_years)
common_y <- range(c(plot_data$ID2_log2_normalized_CPM,
                    pred_data$lower_log2_CPM, pred_data$upper_log2_CPM,
                    plot_data$ID2_covariate_adjusted_log2_CPM,
                    pred_data$adjusted_response_lower, pred_data$adjusted_response_upper))
y_pad <- diff(common_y)*.06
common_y <- common_y + c(-y_pad,y_pad)

make_panel <- function(st, adjusted=FALSE) {
  dd <- plot_data[plot_data$subtype==st,]
  pp <- pred_data[pred_data$subtype==st,]
  rr <- effect[effect$subtype==st,]
  col <- colors[[st]]
  beta_lab <- sprintf('β / 10 IAA years = %+.3f', rr$continuous_beta_IAA10)
  fdr_lab <- sprintf('Global FDR = %.3g', rr$continuous_FDR_global)
  n_lab <- sprintf('n = %d donors', rr$n_donors)
  ext_lab <- sprintf('Extreme-group log₂FC = %+.3f', rr$extreme_logFC)
  label <- paste(beta_lab, fdr_lab, n_lab, ext_lab, sep='\n')
  if (!adjusted) {
    ggplot(dd, aes(IAA_years, ID2_log2_normalized_CPM)) +
      geom_ribbon(data=pp, aes(x=IAA_years, ymin=lower_log2_CPM, ymax=upper_log2_CPM),
                  inherit.aes=FALSE, fill=col, alpha=.18) +
      geom_point(color=col, size=.65, alpha=.42) +
      geom_line(data=pp, aes(x=IAA_years,y=predicted_log2_CPM), inherit.aes=FALSE,
                color=col, linewidth=.8) +
      labs(title=st, x='Immune age acceleration (years)',
           y=if (st=='CD8 Naive') 'ID2 expression (log₂ normalized CPM)' else NULL) +
      annotate('label', x=common_x[1]+1, y=common_y[2]-.05*diff(common_y), label=label,
               hjust=0, vjust=1, size=2.6, label.size=0, fill='white', alpha=.88,
               lineheight=1.08) +
      coord_cartesian(xlim=common_x, ylim=common_y, clip='on') +
      theme_classic(base_size=8.5, base_family=font_family) +
      theme(plot.title=element_text(face='bold', size=10, hjust=.5),
            axis.title=element_text(face='bold', size=8.5),
            axis.text=element_text(color='#24292e', size=7.5),
            axis.ticks=element_line(linewidth=.35), axis.line=element_line(linewidth=.4),
            plot.margin=margin(4,5,4,5))
  } else {
    ggplot(dd, aes(IAA_years, ID2_covariate_adjusted_log2_CPM)) +
      geom_ribbon(data=pp, aes(x=IAA_years, ymin=adjusted_response_lower,
                               ymax=adjusted_response_upper), inherit.aes=FALSE,
                  fill=col, alpha=.18) +
      geom_point(color=col, size=.65, alpha=.42) +
      geom_line(data=pp, aes(x=IAA_years,y=adjusted_response_fit), inherit.aes=FALSE,
                color=col, linewidth=.8) +
      labs(title=st, x='Immune age acceleration (years)',
           y=if (st=='CD8 Naive') 'Covariate-adjusted ID2 expression (log₂ CPM)' else NULL) +
      annotate('label', x=common_x[1]+1, y=common_y[2]-.05*diff(common_y), label=label,
               hjust=0, vjust=1, size=2.6, label.size=0, fill='white', alpha=.88,
               lineheight=1.08) +
      coord_cartesian(xlim=common_x, ylim=common_y, clip='on') +
      theme_classic(base_size=8.5, base_family=font_family) +
      theme(plot.title=element_text(face='bold', size=10, hjust=.5),
            axis.title=element_text(face='bold', size=8.5),
            axis.text=element_text(color='#24292e', size=7.5),
            axis.ticks=element_line(linewidth=.35), axis.line=element_line(linewidth=.4),
            plot.margin=margin(4,5,4,5))
  }
}

fig_a <- make_panel(subtypes[1], FALSE) + make_panel(subtypes[2], FALSE) + plot_layout(ncol=2)
fig_b <- make_panel(subtypes[1], TRUE) + make_panel(subtypes[2], TRUE) + plot_layout(ncol=2)

# 180 mm wide, with vector text/points in SVG/PDF.
svg(file.path(out,'ID2_continuous_IAA_two_L2.svg'), width=180/25.4, height=92/25.4, bg='white')
print(fig_a); dev.off()
ggsave(file.path(out,'ID2_continuous_IAA_two_L2.pdf'), fig_a, width=180/25.4, height=92/25.4, device=cairo_pdf, bg='white')
ggsave(file.path(out,'ID2_continuous_IAA_two_L2.png'), fig_a, width=180/25.4, height=92/25.4, dpi=600, bg='white')
svg(file.path(out,'ID2_continuous_IAA_two_L2_adjusted_response.svg'), width=180/25.4, height=92/25.4, bg='white')
print(fig_b); dev.off()
ggsave(file.path(out,'ID2_continuous_IAA_two_L2_adjusted_response.pdf'), fig_b, width=180/25.4, height=92/25.4, device=cairo_pdf, bg='white')
ggsave(file.path(out,'ID2_continuous_IAA_two_L2_adjusted_response.png'), fig_b, width=180/25.4, height=92/25.4, dpi=600, bg='white')

cat('ID2 gene ID:',gene_id,'\n')
print(effect, row.names=FALSE)
cat('Created Version A (raw log2 CPM + adjusted edgeR prediction) and Version B (partial response visualization).\n')
