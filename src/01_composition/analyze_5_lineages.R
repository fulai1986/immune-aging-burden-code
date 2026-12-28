library(data.table)
root <- '__WORK__/onek'
d <- fread(file.path(root, 'oneK1K_19_subtypes_donor_counts.tsv'))
m <- fread('__WORK__/project/onek1k_vte_data/immune_aging/donor_metadata.tsv')[, .(donor_id, pbmc_cells = n_cells)]
x <- unique(d[, .(donor_id, age, sex, pool, lineage, lineage_cells)])
x <- merge(x, m, by = 'donor_id', all.x = TRUE)
stopifnot(nrow(x) == 981L * 5L, all(x$lineage_cells <= x$pbmc_cells))
x[, fraction := lineage_cells / pbmc_cells]

r <- rbindlist(lapply(split(x, x$lineage), function(z) {
  z[, age_decade := age / 10]
  z[, logit_fraction := qlogis((lineage_cells + 0.5) / (pbmc_cells + 1))]
  ct <- suppressWarnings(cor.test(z$age, z$fraction, method = 'spearman', exact = FALSE))
  fit <- lm(logit_fraction ~ age_decade + sex + factor(pool), data = z)
  co <- summary(fit)$coefficients['age_decade', ]
  ci <- confint(fit, 'age_decade')
  data.table(lineage = z$lineage[1], n_donors = nrow(z),
             total_lineage_cells = sum(z$lineage_cells), median_fraction = median(z$fraction),
             spearman_rho = unname(ct$estimate), spearman_p = ct$p.value,
             adjusted_beta_logit_per_10y = co['Estimate'],
             adjusted_ci_low = ci[1], adjusted_ci_high = ci[2],
             adjusted_p = co['Pr(>|t|)'])
}))
r[, spearman_fdr_5 := p.adjust(spearman_p, 'BH')]
r[, adjusted_fdr_5 := p.adjust(adjusted_p, 'BH')]
r[, lineage := factor(lineage, levels = c('CD4','CD8','NK','B','Monocyte'))]
setorder(r, lineage)
r[, lineage := as.character(lineage)]
fwrite(r, file.path(root, 'oneK1K_5_lineages_PBMC_age_associations.tsv'), sep = '\t')
print(r, digits = 4)
