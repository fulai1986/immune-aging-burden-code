library(data.table)

root <- '__WORK__/onek'
dt <- fread(file.path(root, 'oneK1K_19_subtypes_donor_counts.tsv'))
stopifnot(uniqueN(dt$donor_id) == 981L, all(dt$n_pools == 1L), uniqueN(dt$subtype) == 19L)

results <- rbindlist(lapply(split(dt, dt$subtype), function(x) {
  x <- x[lineage_cells > 0]
  x[, age_decade := age / 10]
  x[, logit_fraction := qlogis((subtype_cells + 0.5) / (lineage_cells + 1))]
  cor_test <- suppressWarnings(cor.test(x$age, x$within_lineage_fraction, method = 'spearman', exact = FALSE))
  fit <- lm(logit_fraction ~ age_decade + sex + factor(pool), data = x)
  coef <- summary(fit)$coefficients['age_decade', ]
  ci <- confint(fit, 'age_decade')
  data.table(lineage = x$lineage[1], subtype = x$subtype[1], n_donors = nrow(x),
             total_subtype_cells = sum(x$subtype_cells),
             median_lineage_cells = median(x$lineage_cells),
             spearman_rho = unname(cor_test$estimate), spearman_p = cor_test$p.value,
             adjusted_beta_logit_per_10y = coef['Estimate'],
             adjusted_ci_low = ci[1], adjusted_ci_high = ci[2],
             adjusted_p = coef['Pr(>|t|)'])
}))
results[, spearman_fdr_19 := p.adjust(spearman_p, method = 'BH')]
results[, adjusted_fdr_19 := p.adjust(adjusted_p, method = 'BH')]
results[, lineage := factor(lineage, levels = c('CD4', 'CD8', 'NK', 'B', 'Monocyte'))]
setorder(results, lineage, subtype)
results[, lineage := as.character(lineage)]
fwrite(results, file.path(root, 'oneK1K_19_subtypes_age_associations.tsv'), sep = '\t')
print(results[, .(lineage, subtype, n_donors, spearman_rho, spearman_p, spearman_fdr_19,
                  adjusted_beta_logit_per_10y, adjusted_ci_low, adjusted_ci_high,
                  adjusted_p, adjusted_fdr_19)], digits = 4)
