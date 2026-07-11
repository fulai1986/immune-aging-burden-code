#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(Matrix)
})

root <- Sys.getenv("AGING_PROJECT_DIR", unset = getwd())
out_dir <- file.path(root, "external_rf_highlow_pathway")
table_dir <- file.path(out_dir, "tables")
figure_dir <- file.path(out_dir, "figures")
report_dir <- file.path(out_dir, "reports")
allen_dir <- file.path(out_dir, "allen_5lineage_pseudobulk")
if (!dir.exists(allen_dir)) {
  allen_dir <- file.path(root, "external_validation", "allen_state_pathway_aucell")
}
gmt_path <- file.path(root, "cache", "gene_sets", "MSigDB_Hallmark_2020.enrichr.gmt")

dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)

parse_gmt <- function(path) {
  lines <- readLines(path, warn = FALSE)
  sets <- list()
  for (line in lines) {
    parts <- strsplit(line, "\t", fixed = TRUE)[[1]]
    if (length(parts) < 3) next
    name <- parts[1]
    genes <- unique(parts[parts != ""][-c(1, 2)])
    sets[[name]] <- genes
  }
  sets
}

hallmark_aging <- c(
  "TNF-alpha Signaling via NF-kB",
  "Inflammatory Response",
  "IL-6/JAK/STAT3 Signaling",
  "Interferon Alpha Response",
  "Interferon Gamma Response",
  "Complement",
  "Allograft Rejection",
  "Apoptosis",
  "p53 Pathway",
  "Reactive Oxygen Species Pathway",
  "mTORC1 Signaling",
  "Hypoxia",
  "Oxidative Phosphorylation",
  "G2-M Checkpoint",
  "E2F Targets"
)

lineages <- c("CD8_T", "CD4_T", "NK", "B", "Mono")

genes <- read.delim(file.path(allen_dir, "genes.tsv"), stringsAsFactors = FALSE, check.names = FALSE)
profiles <- read.delim(file.path(allen_dir, "profiles.tsv"), stringsAsFactors = FALSE, check.names = FALSE)
groups <- read.delim(
  file.path(table_dir, "allen_rf_acceleration_group_assignments.tsv"),
  stringsAsFactors = FALSE, check.names = FALSE
)

expr <- readMM(file.path(allen_dir, "expr_genes_by_profiles.mtx"))
if (nrow(expr) != nrow(genes) || ncol(expr) != nrow(profiles)) {
  stop("Expression matrix dimensions do not match genes/profiles metadata.")
}
rownames(expr) <- genes$gene
colnames(expr) <- profiles$profile_id

profile_meta <- profiles %>%
  left_join(groups %>% select(sample_id, rf_acceleration_group, high_low_group,
                              immune_age_acceleration_random_forest,
                              total_cells),
            by = "sample_id") %>%
  mutate(
    high_low_group = factor(high_low_group, levels = c("Low", "High")),
    sex = factor(sex, levels = c("Female", "Male")),
    cmv = factor(cmv, levels = c("Negative", "Positive", "Equivocal")),
    log_lineage_total_cells = log(lineage_total_cells)
  )

gmt <- parse_gmt(gmt_path)
missing_sets <- setdiff(hallmark_aging, names(gmt))
if (length(missing_sets) > 0) {
  stop("Missing Hallmark gene sets: ", paste(missing_sets, collapse = ", "))
}

gene_match_rows <- list()
score_rows <- list()

for (set_name in hallmark_aging) {
  requested <- gmt[[set_name]]
  matched <- intersect(requested, rownames(expr))
  gene_match_rows[[length(gene_match_rows) + 1]] <- data.frame(
    hallmark_pathway = set_name,
    n_genes_requested = length(requested),
    n_genes_matched = length(matched),
    genes_matched = paste(matched, collapse = ","),
    stringsAsFactors = FALSE
  )
  if (length(matched) < 10) next
  for (lin in lineages) {
    idx <- which(profile_meta$lineage == lin)
    if (length(idx) < 10) next
    raw_score <- Matrix::colMeans(expr[matched, idx, drop = FALSE])
    z_score <- as.numeric(scale(raw_score))
    score_rows[[length(score_rows) + 1]] <- data.frame(
      profile_id = profile_meta$profile_id[idx],
      sample_id = profile_meta$sample_id[idx],
      subject_id = profile_meta$subject_id[idx],
      age = profile_meta$age[idx],
      sex = as.character(profile_meta$sex[idx]),
      cmv = as.character(profile_meta$cmv[idx]),
      lineage = lin,
      lineage_total_cells = profile_meta$lineage_total_cells[idx],
      log_lineage_total_cells = profile_meta$log_lineage_total_cells[idx],
      rf_acceleration_group = profile_meta$rf_acceleration_group[idx],
      high_low_group = as.character(profile_meta$high_low_group[idx]),
      immune_age_acceleration_random_forest = profile_meta$immune_age_acceleration_random_forest[idx],
      hallmark_pathway = set_name,
      n_genes_matched = length(matched),
      raw_hallmark_score = as.numeric(raw_score),
      z_hallmark_score = z_score,
      stringsAsFactors = FALSE
    )
  }
}

gene_match <- bind_rows(gene_match_rows)
scores <- bind_rows(score_rows)

write.table(
  gene_match,
  file.path(table_dir, "allen_hallmark_aging_pathway_gene_matching.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)
write.table(
  scores,
  file.path(table_dir, "allen_hallmark_aging_pathway_scores.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

fit_one <- function(set_name, lin) {
  df <- scores %>%
    filter(hallmark_pathway == set_name, lineage == lin,
           !is.na(high_low_group), cmv %in% c("Negative", "Positive")) %>%
    mutate(
      high_low_group = factor(high_low_group, levels = c("Low", "High")),
      sex = factor(sex, levels = c("Female", "Male")),
      cmv = factor(cmv, levels = c("Negative", "Positive"))
    )
  if (nrow(df) < 20 || length(unique(df$high_low_group)) < 2) return(NULL)
  fit <- lm(z_hallmark_score ~ high_low_group + age + sex + cmv + log_lineage_total_cells, data = df)
  coefs <- summary(fit)$coefficients
  term <- "high_low_groupHigh"
  ci <- confint(fit, parm = term)
  high_vals <- df$z_hallmark_score[df$high_low_group == "High"]
  low_vals <- df$z_hallmark_score[df$high_low_group == "Low"]
  pooled_sd <- sqrt(((length(high_vals) - 1) * var(high_vals, na.rm = TRUE) +
                     (length(low_vals) - 1) * var(low_vals, na.rm = TRUE)) /
                    (length(high_vals) + length(low_vals) - 2))
  data.frame(
    hallmark_pathway = set_name,
    lineage = lin,
    n_model = nobs(fit),
    n_high = sum(df$high_low_group == "High"),
    n_low = sum(df$high_low_group == "Low"),
    high_mean = mean(high_vals, na.rm = TRUE),
    low_mean = mean(low_vals, na.rm = TRUE),
    raw_difference_high_minus_low = mean(high_vals, na.rm = TRUE) - mean(low_vals, na.rm = TRUE),
    raw_cohen_d = (mean(high_vals, na.rm = TRUE) - mean(low_vals, na.rm = TRUE)) / pooled_sd,
    adjusted_beta_high_vs_low = coefs[term, "Estimate"],
    adjusted_se = coefs[term, "Std. Error"],
    adjusted_t = coefs[term, "t value"],
    adjusted_p = coefs[term, "Pr(>|t|)"],
    adjusted_ci_low = ci[1],
    adjusted_ci_high = ci[2],
    stringsAsFactors = FALSE
  )
}

effects <- bind_rows(lapply(hallmark_aging, function(set_name) {
  bind_rows(lapply(lineages, function(lin) fit_one(set_name, lin)))
})) %>%
  left_join(gene_match %>% select(hallmark_pathway, n_genes_requested, n_genes_matched), by = "hallmark_pathway") %>%
  group_by(lineage) %>%
  mutate(fdr_within_lineage = p.adjust(adjusted_p, method = "BH")) %>%
  ungroup() %>%
  mutate(
    fdr_all_tests = p.adjust(adjusted_p, method = "BH"),
    direction = ifelse(adjusted_beta_high_vs_low > 0, "Higher in RF high acceleration", "Lower in RF high acceleration")
  ) %>%
  arrange(fdr_all_tests, adjusted_p)

write.table(
  effects,
  file.path(table_dir, "allen_highlow_hallmark_aging_pathway_effects.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

summary <- effects %>%
  summarise(
    n_tests = n(),
    n_positive_direction = sum(adjusted_beta_high_vs_low > 0, na.rm = TRUE),
    n_fdr_all_0p05 = sum(fdr_all_tests < 0.05, na.rm = TRUE),
    n_fdr_lineage_0p05 = sum(fdr_within_lineage < 0.05, na.rm = TRUE),
    min_p = min(adjusted_p, na.rm = TRUE),
    min_fdr_all_tests = min(fdr_all_tests, na.rm = TRUE)
  )

write.table(
  summary,
  file.path(table_dir, "allen_hallmark_aging_pathway_summary.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

top_plot <- effects %>%
  arrange(fdr_all_tests, desc(abs(adjusted_beta_high_vs_low))) %>%
  slice_head(n = 20) %>%
  mutate(
    label = paste0(lineage, " | ", hallmark_pathway),
    label = factor(label, levels = rev(label)),
    fdr_label = ifelse(fdr_all_tests < 0.001, "FDR <0.001", paste0("FDR ", signif(fdr_all_tests, 2)))
  )

p1 <- ggplot(top_plot, aes(x = adjusted_beta_high_vs_low, y = label, color = lineage)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey35", linewidth = 0.5) +
  geom_errorbarh(aes(xmin = adjusted_ci_low, xmax = adjusted_ci_high), height = 0, linewidth = 0.75) +
  geom_point(aes(size = -log10(fdr_all_tests)), alpha = 0.95) +
  scale_color_manual(values = c("CD8_T" = "#C9354C", "CD4_T" = "#2C6FB7", "NK" = "#3F8F45", "B" = "#D18B18", "Mono" = "#6B4FA3")) +
  labs(
    title = "Hallmark aging-related pathway shifts",
    subtitle = "Top 20 lineage-pathway effects in Allen RF high vs low acceleration",
    x = "Adjusted high-vs-low effect on Hallmark activity",
    y = NULL,
    color = NULL,
    size = "-log10(FDR)"
  ) +
  theme_classic(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(size = 9.5, color = "grey30"),
    axis.text.y = element_text(size = 8.6),
    legend.position = "bottom"
  )

heat_df <- effects %>%
  mutate(
    pathway_clean = gsub(" Signaling| Response| Pathway", "", hallmark_pathway),
    pathway_clean = factor(pathway_clean, levels = rev(unique(pathway_clean[order(hallmark_pathway)]))),
    lineage = factor(lineage, levels = lineages)
  )

p2 <- ggplot(heat_df, aes(x = lineage, y = pathway_clean, fill = adjusted_beta_high_vs_low)) +
  geom_tile(color = "white", linewidth = 0.35) +
  geom_text(aes(label = ifelse(fdr_all_tests < 0.05, "*", "")), size = 4.0, color = "black") +
  scale_fill_gradient2(low = "#3B6EA8", mid = "white", high = "#C43A4B", midpoint = 0) +
  labs(
    title = "Hallmark pathway effect map",
    subtitle = "Asterisks indicate FDR < 0.05 across all lineage-pathway tests",
    x = NULL,
    y = NULL,
    fill = "Adjusted beta"
  ) +
  theme_classic(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(size = 9.5, color = "grey30"),
    axis.text.x = element_text(angle = 0, hjust = 0.5),
    axis.text.y = element_text(size = 8.2),
    legend.position = "right"
  )

ggsave(
  file.path(figure_dir, "allen_hallmark_aging_pathway_top_effects.png"),
  p1, width = 8.8, height = 6.3, dpi = 320
)
ggsave(
  file.path(figure_dir, "allen_hallmark_aging_pathway_top_effects.pdf"),
  p1, width = 8.8, height = 6.3
)
ggsave(
  file.path(figure_dir, "allen_hallmark_aging_pathway_effect_heatmap.png"),
  p2, width = 7.4, height = 6.6, dpi = 320
)
ggsave(
  file.path(figure_dir, "allen_hallmark_aging_pathway_effect_heatmap.pdf"),
  p2, width = 7.4, height = 6.6
)

report <- c(
  "# Allen Hallmark aging-related pathway characterization",
  "",
  "Hallmark pathway activity was calculated from Allen donor-lineage pseudobulk expression.",
  "High/low groups were defined by transferred RF immune age acceleration, while Hallmark pathways were not RF model inputs.",
  "Models adjusted for age, sex, CMV status, and log(lineage cell count).",
  "",
  "## Summary",
  paste(capture.output(print(summary)), collapse = "\n"),
  "",
  "## Top effects",
  paste(capture.output(print(effects[, c('lineage', 'hallmark_pathway', 'adjusted_beta_high_vs_low', 'adjusted_p', 'fdr_all_tests', 'fdr_within_lineage')])), collapse = "\n")
)

writeLines(report, file.path(report_dir, "allen_hallmark_aging_pathway_characterization.md"))

message("Wrote Hallmark aging pathway outputs to: ", out_dir)
