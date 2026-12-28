library(data.table)
root <- '__WORK__/onek'
d <- fread(file.path(root, 'oneK1K_19_subtypes_donor_counts.tsv'))
m <- fread('__WORK__/project/onek1k_vte_data/immune_aging/donor_metadata.tsv')[, .(donor_id, pbmc_cells = n_cells)]
l1 <- fread(file.path(root, 'oneK1K_5_lineages_PBMC_age_associations.tsv'))
l2 <- fread(file.path(root, 'oneK1K_19_subtypes_age_associations.tsv'))

x <- merge(d, m, by = 'donor_id')
f1 <- unique(x[, .(donor_id, lineage, lineage_cells, pbmc_cells)])
f1[, `:=`(feature = paste0('L1_', lineage), value = lineage_cells / pbmc_cells)]
f2 <- x[, .(donor_id, feature = paste0('L2_', subtype), value = within_lineage_fraction)]
features <- rbindlist(list(f1[, .(donor_id, feature, value)], f2))
wide <- dcast(features, donor_id ~ feature, value.var = 'value')
fwrite(wide, file.path(root, 'oneK1K_24_composition_feature_matrix.tsv'), sep = '\t')

a1 <- l1[, .(feature = paste0('L1_', lineage), layer = 'L1', age_rho = spearman_rho,
             correlation_p = spearman_p, adjusted_beta = adjusted_beta_logit_per_10y,
             adjusted_p)]
a2 <- l2[, .(feature = paste0('L2_', subtype), layer = 'L2', age_rho = spearman_rho,
             correlation_p = spearman_p, adjusted_beta = adjusted_beta_logit_per_10y,
             adjusted_p)]
a <- rbindlist(list(a1, a2))
a[, `:=`(correlation_fdr_24 = p.adjust(correlation_p, 'BH'),
         adjusted_fdr_24 = p.adjust(adjusted_p, 'BH'))]
a[, passes_both := correlation_fdr_24 < 0.05 & adjusted_fdr_24 < 0.05]

mat <- as.matrix(wide[, -'donor_id'])
colnames(mat) <- names(wide)[-1]
cmat <- cor(mat, method = 'spearman', use = 'pairwise.complete.obs')
fwrite(data.table(feature = rownames(cmat), cmat),
       file.path(root, 'oneK1K_24_feature_spearman_matrix.tsv'), sep = '\t')

# Greedy pruning: stronger absolute age association wins, then adjusted FDR,
# then positive age direction, then lexicographic feature name. For exactly
# complementary monocyte fractions, this retains the age-expanding CD16 axis.
a[, abs_age_rho := abs(age_rho)]
setorder(a, -passes_both, -abs_age_rho, adjusted_fdr_24, -age_rho, feature)
selected <- character()
a[, `:=`(decision = fifelse(passes_both, 'pending', 'FDR_not_passed'),
         redundant_with = NA_character_, max_abs_rho_with_selected = NA_real_)]
for (i in seq_len(nrow(a))) {
  if (!a$passes_both[i]) next
  if (length(selected)) {
    cors <- abs(cmat[a$feature[i], selected])
    j <- which.max(cors)
    a$max_abs_rho_with_selected[i] <- cors[j]
    if (cors[j] >= 0.80) {
      a$decision[i] <- 'redundant_rho_ge_0.80'
      a$redundant_with[i] <- selected[j]
      next
    }
  }
  a$decision[i] <- 'selected'
  selected <- c(selected, a$feature[i])
}
fwrite(a, file.path(root, 'oneK1K_24_feature_screening.tsv'), sep = '\t')
fwrite(wide[, c('donor_id', selected), with = FALSE],
       file.path(root, 'oneK1K_12_selected_composition_features.tsv'), sep = '\t')
cat('FDR passed:', sum(a$passes_both), 'selected:', length(selected), '\n')
print(a[, .(feature, layer, age_rho, correlation_fdr_24, adjusted_fdr_24,
             decision, redundant_with, max_abs_rho_with_selected)], digits = 3)
