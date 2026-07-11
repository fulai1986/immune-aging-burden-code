#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(AUCell)
  library(Matrix)
  library(data.table)
  library(ggplot2)
})

input_dir <- "aging/official_aucell_inputs"
tables_dir <- "aging/tables"
figures_dir <- "aging/figures"
reports_dir <- "aging/reports"
dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(reports_dir, recursive = TRUE, showWarnings = FALSE)

feature_order <- c(
  "naive_CD4_loss_state",
  "naive_CD8_loss_state",
  "cytotoxic_CD8_burden",
  "cytotoxic_NK_burden",
  "ISG_mono_burden",
  "inflammatory_mono_burden",
  "B_aging_burden"
)
feature_labels <- c(
  naive_CD4_loss_state = "Naive CD4 state loss",
  naive_CD8_loss_state = "Naive CD8 state loss",
  cytotoxic_CD8_burden = "CD8 cytotoxicity",
  cytotoxic_NK_burden = "NK cytotoxicity",
  ISG_mono_burden = "Mono ISG",
  inflammatory_mono_burden = "Mono inflammation",
  B_aging_burden = "B aging-like"
)
lineage_colors <- c(CD4_T = "#3B6FB6", CD8_T = "#C94F5D", NK = "#5D9651", B = "#D59A2E", Mono = "#7A5AA6")

bh <- function(p) p.adjust(p, method = "BH")
fmt_p <- function(p) ifelse(is.na(p), "NA", ifelse(p < 1e-3, formatC(p, format = "e", digits = 1), sprintf("%.3f", p)))
z <- function(x) (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)

markdown_table <- function(dt) {
  dt <- as.data.table(dt)
  mat <- as.data.frame(lapply(dt, as.character))
  header <- paste0("| ", paste(names(mat), collapse = " | "), " |")
  sep <- paste0("| ", paste(rep("---", ncol(mat)), collapse = " | "), " |")
  rows <- apply(mat, 1, function(x) paste0("| ", paste(x, collapse = " | "), " |"))
  paste(c(header, sep, rows), collapse = "\n")
}

read_group <- function(lineage) {
  group_dir <- file.path(input_dir, lineage)
  expr <- readMM(file.path(group_dir, "expr_genes_by_cells.mtx"))
  genes <- fread(file.path(group_dir, "genes.tsv"))
  cells <- fread(file.path(group_dir, "cells.tsv"))
  gene_sets <- fread(file.path(group_dir, "gene_sets.tsv"))
  rownames(expr) <- genes$gene
  colnames(expr) <- cells$cell_id
  list(expr = as(expr, "dgCMatrix"), cells = cells, gene_sets = gene_sets)
}

mean_zscore_scores <- function(expr, genes) {
  genes <- intersect(genes, rownames(expr))
  sub <- expr[genes, , drop = FALSE]
  mu <- Matrix::rowMeans(sub)
  mu2 <- Matrix::rowMeans(sub ^ 2)
  sdv <- sqrt(pmax(mu2 - mu ^ 2, 1e-12))
  scaled_sum <- Matrix::colSums(Diagonal(x = 1 / sdv) %*% sub)
  centered <- scaled_sum - sum(mu / sdv)
  as.numeric(centered / length(genes))
}

summarize_feature <- function(cells, feature, lineage, auc_raw, mean_raw, direction) {
  auc_z <- direction * z(auc_raw)
  mean_score <- direction * mean_raw
  dt <- copy(cells)
  dt[, feature := feature]
  dt[, lineage := lineage]
  dt[, AUCell_z := auc_z]
  dt[, mean_zscore_score := mean_score]
  out <- dt[, .(
    age = first(age),
    sex = first(sex),
    n_cells_total = .N,
    n_cells_high = sum(AUCell_z > 1, na.rm = TRUE),
    mean_AUCell_z = mean(AUCell_z, na.rm = TRUE),
    high_fraction_AUCell = mean(AUCell_z > 1, na.rm = TRUE),
    mean_zscore_score = mean(mean_zscore_score, na.rm = TRUE),
    high_fraction_zscore = mean(mean_zscore_score > 1, na.rm = TRUE)
  ), by = donor_id]
  out[, module := feature]
  out[, lineage := lineage]
  out[, primary_pass_min30 := n_cells_total >= 30]
  out[, sensitivity_pass_min50 := n_cells_total >= 50]
  setcolorder(out, c("donor_id", "age", "sex", "lineage", "module", "n_cells_total", "n_cells_high", "mean_AUCell_z", "high_fraction_AUCell", "mean_zscore_score", "high_fraction_zscore", "primary_pass_min30", "sensitivity_pass_min50"))
  out
}

run_models <- function(long, min_cells, analysis_set, y_col) {
  rows <- list()
  for (feature in feature_order) {
    dt <- long[module == feature & n_cells_total >= min_cells]
    if (nrow(dt) < 30) next
    dt[, sex := factor(sex)]
    dt[, log10_lineage_cells := log10(n_cells_total)]
    fit <- lm(as.formula(paste0(y_col, " ~ age + sex + log10_lineage_cells")), data = dt)
    fit_int <- lm(as.formula(paste0(y_col, " ~ age + sex + age:sex + log10_lineage_cells")), data = dt)
    coef_main <- as.data.table(summary(fit)$coefficients, keep.rownames = "term")
    setnames(coef_main, c("Estimate", "Std. Error", "t value", "Pr(>|t|)"), c("estimate", "std_error", "statistic", "p_value"))
    age_row <- coef_main[term == "age"]
    coef_int <- as.data.table(summary(fit_int)$coefficients, keep.rownames = "term")
    setnames(coef_int, c("Estimate", "Std. Error", "t value", "Pr(>|t|)"), c("estimate", "std_error", "statistic", "p_value"))
    int_row <- coef_int[grepl("^age:sex", term)]
    rows[[length(rows) + 1]] <- data.table(
      feature = feature,
      lineage = unique(dt$lineage),
      score = y_col,
      analysis_set = analysis_set,
      min_cells = min_cells,
      n_donors = nrow(dt),
      age_beta_per_year = age_row$estimate,
      age_beta_per_decade = age_row$estimate * 10,
      age_se = age_row$std_error,
      age_p = age_row$p_value,
      interaction_age_sex_beta_per_decade = if (nrow(int_row)) int_row$estimate[1] * 10 else NA_real_,
      interaction_age_sex_p = if (nrow(int_row)) int_row$p_value[1] else NA_real_
    )
  }
  out <- rbindlist(rows, use.names = TRUE)
  out[, age_fdr := bh(age_p)]
  out[, interaction_age_sex_fdr := bh(interaction_age_sex_p)]
  out[, direction := ifelse(age_beta_per_decade > 0, "increases_with_age", "decreases_with_age")]
  out
}

long_path <- file.path(tables_dir, "donor_lineage_aging_burden_long.official_AUCell.tsv")
feature_qc <- list()
if (Sys.getenv("POSTPROCESS_ONLY") == "1" && file.exists(long_path)) {
  message("POSTPROCESS_ONLY=1: reading existing official AUCell long table")
  long <- fread(long_path)
  for (lineage in c("CD4_T", "CD8_T", "NK", "Mono", "B")) {
    group_dir <- file.path(input_dir, lineage)
    genes <- fread(file.path(group_dir, "genes.tsv"))
    cells <- fread(file.path(group_dir, "cells.tsv"))
    gene_sets <- fread(file.path(group_dir, "gene_sets.tsv"))
    for (feat in gene_sets$feature) {
      module_genes <- strsplit(gene_sets[feature == feat]$genes, ",")[[1]]
      feature_qc[[feat]] <- data.table(
        feature = feat,
        lineage = lineage,
        n_genes_universe = nrow(genes),
        n_cells = nrow(cells),
        aucMaxRank = ceiling(0.05 * nrow(genes)),
        genes = paste(module_genes, collapse = ","),
        n_genes = length(module_genes)
      )
    }
  }
} else {
  all_long <- list()
  for (lineage in c("CD4_T", "CD8_T", "NK", "Mono", "B")) {
    message("Reading ", lineage)
    group <- read_group(lineage)
    expr <- group$expr
    cells <- group$cells
    gene_sets <- group$gene_sets
    message("Running AUCell rankings for ", lineage, ": ", nrow(expr), " genes x ", ncol(expr), " cells")
    rankings <- AUCell_buildRankings(expr, plotStats = FALSE, splitByBlocks = TRUE, nCores = 1, verbose = TRUE)
    sets <- setNames(strsplit(gene_sets$genes, ","), gene_sets$feature)
    auc <- AUCell_calcAUC(sets, rankings, nCores = 1, normAUC = TRUE, aucMaxRank = ceiling(0.05 * nrow(rankings)), verbose = TRUE)
    auc_mat <- as.data.frame(t(getAUC(auc)))
    for (feat in gene_sets$feature) {
      genes <- strsplit(gene_sets[feature == feat]$genes, ",")[[1]]
      direction <- gene_sets[feature == feat]$older_direction[1]
      mean_score <- mean_zscore_scores(expr, genes)
      all_long[[feat]] <- summarize_feature(cells, feat, lineage, auc_mat[[feat]], mean_score, direction)
      feature_qc[[feat]] <- data.table(
        feature = feat,
        lineage = lineage,
        n_genes_universe = nrow(expr),
        n_cells = ncol(expr),
        aucMaxRank = ceiling(0.05 * nrow(rankings)),
        genes = paste(genes, collapse = ","),
        n_genes = length(genes)
      )
    }
    rm(rankings, auc, auc_mat, expr, cells, gene_sets, group)
    gc()
  }

  long <- rbindlist(all_long, use.names = TRUE)
  long[, module := factor(module, levels = feature_order)]
  setorder(long, donor_id, module)
  fwrite(long, long_path, sep = "\t")
}

wide_auc <- dcast(long, donor_id + age + sex ~ module, value.var = "mean_AUCell_z")
setorder(wide_auc, age, donor_id)
fwrite(wide_auc, file.path(tables_dir, "donor_lineage_aging_burden_wide.official_AUCell.tsv"), sep = "\t")

wide_mean <- dcast(long, donor_id + age + sex ~ module, value.var = "mean_zscore_score")
setorder(wide_mean, age, donor_id)
fwrite(wide_mean, file.path(tables_dir, "donor_lineage_aging_burden_wide.mean_zscore.tsv"), sep = "\t")

qc <- long[, .(
  n_donors_total = uniqueN(donor_id),
  n_donors_min30 = sum(primary_pass_min30),
  n_donors_min50 = sum(sensitivity_pass_min50),
  median_lineage_cells = as.numeric(median(n_cells_total))
), by = .(module, lineage)]
setorder(qc, module)
fwrite(qc, file.path(tables_dir, "part2_burden_cell_count_qc.official_AUCell.tsv"), sep = "\t")
fwrite(rbindlist(feature_qc), file.path(tables_dir, "part2_official_AUCell_run_qc.tsv"), sep = "\t")

assoc <- rbindlist(list(
  run_models(long, 30, "primary_min30", "mean_AUCell_z"),
  run_models(long, 50, "sensitivity_min50", "mean_AUCell_z"),
  run_models(long, 30, "primary_min30", "mean_zscore_score"),
  run_models(long, 50, "sensitivity_min50", "mean_zscore_score")
), use.names = TRUE)
setorder(assoc, score, analysis_set, age_fdr)
fwrite(assoc, file.path(tables_dir, "burden_age_association.official_AUCell_and_mean.tsv"), sep = "\t")

comparison <- dcast(assoc[analysis_set == "primary_min30"], feature + lineage ~ score, value.var = c("age_beta_per_decade", "age_fdr", "n_donors"))
fwrite(comparison, file.path(tables_dir, "part2_AUCell_vs_mean_sensitivity.tsv"), sep = "\t")

primary_auc <- assoc[score == "mean_AUCell_z" & analysis_set == "primary_min30"]
primary_auc[, feature_label := factor(feature_labels[feature], levels = rev(feature_labels[feature_order]))]
primary_auc[, lower := age_beta_per_decade - 1.96 * age_se * 10]
primary_auc[, upper := age_beta_per_decade + 1.96 * age_se * 10]
primary_auc[, fdr_label := paste0("FDR ", fmt_p(age_fdr), ", n=", n_donors)]

p <- ggplot(primary_auc, aes(x = age_beta_per_decade, y = feature_label)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#666666") +
  geom_errorbar(aes(xmin = lower, xmax = upper, color = lineage), orientation = "y", width = 0.16, linewidth = 0.8) +
  geom_point(aes(color = lineage), size = 2.2) +
  geom_text(aes(x = max(upper, na.rm = TRUE) + 0.05, label = fdr_label), hjust = 0, size = 2.4) +
  scale_color_manual(values = lineage_colors) +
  labs(
    title = "Official AUCell lineage-specific aging burden age effects",
    subtitle = "Direction-aligned official AUCell z score; adjusted for sex and lineage cell count.",
    x = "Age coefficient per 10 years",
    y = NULL
  ) +
  coord_cartesian(xlim = c(min(primary_auc$lower, na.rm = TRUE) - 0.05, max(primary_auc$upper, na.rm = TRUE) + 0.42), clip = "off") +
  theme_classic(base_size = 9) +
  theme(legend.position = "bottom", plot.margin = margin(5.5, 58, 5.5, 5.5))
ggsave(file.path(figures_dir, "part2_official_AUCell_age_effect_forest.png"), p, width = 6.5, height = 3.8, dpi = 450)
ggsave(file.path(figures_dir, "part2_official_AUCell_age_effect_forest.pdf"), p, width = 6.5, height = 3.8)

plot_dt <- long[primary_pass_min30 == TRUE]
plot_dt[, feature_label := factor(feature_labels[as.character(module)], levels = feature_labels[feature_order])]
annot <- primary_auc[, .(module = feature, label = paste0("b/10y=", sprintf("%+.2f", age_beta_per_decade), "\nFDR=", fmt_p(age_fdr)))]
p2 <- ggplot(plot_dt, aes(x = age, y = mean_AUCell_z, color = lineage)) +
  geom_point(alpha = 0.22, size = 0.55) +
  geom_smooth(method = "lm", color = "#222222", fill = "#AFC7DB", se = TRUE, linewidth = 0.65) +
  geom_text(data = annot, aes(x = 23, y = Inf, label = label), inherit.aes = FALSE, hjust = 0, vjust = 1.15, size = 2.3) +
  facet_wrap(~ feature_label, ncol = 4, scales = "free_y") +
  scale_color_manual(values = lineage_colors) +
  labs(
    title = "Official AUCell donor-level aging-state burdens versus age",
    x = "Age",
    y = "Official AUCell burden z"
  ) +
  theme_classic(base_size = 9) +
  theme(legend.position = "bottom")
ggsave(file.path(figures_dir, "part2_official_AUCell_age_trends.png"), p2, width = 8.0, height = 4.8, dpi = 450)
ggsave(file.path(figures_dir, "part2_official_AUCell_age_trends.pdf"), p2, width = 8.0, height = 4.8)

primary_mean <- assoc[score == "mean_zscore_score" & analysis_set == "primary_min30"]
primary_mean[, feature_label := factor(feature_labels[feature], levels = rev(feature_labels[feature_order]))]
primary_mean[, lower := age_beta_per_decade - 1.96 * age_se * 10]
primary_mean[, upper := age_beta_per_decade + 1.96 * age_se * 10]
primary_mean[, fdr_label := paste0("FDR ", fmt_p(age_fdr), ", n=", n_donors)]

p_mean <- ggplot(primary_mean, aes(x = age_beta_per_decade, y = feature_label)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#666666") +
  geom_errorbar(aes(xmin = lower, xmax = upper, color = lineage), orientation = "y", width = 0.16, linewidth = 0.8) +
  geom_point(aes(color = lineage), size = 2.2) +
  geom_text(aes(x = max(upper, na.rm = TRUE) + 0.03, label = fdr_label), hjust = 0, size = 2.4) +
  scale_color_manual(values = lineage_colors) +
  labs(
    title = "Mean z-score lineage-specific aging burden age effects",
    subtitle = "Direction-aligned mean z-score module score; adjusted for sex and lineage cell count.",
    x = "Age coefficient per 10 years",
    y = NULL
  ) +
  coord_cartesian(xlim = c(min(primary_mean$lower, na.rm = TRUE) - 0.05, max(primary_mean$upper, na.rm = TRUE) + 0.32), clip = "off") +
  theme_classic(base_size = 9) +
  theme(legend.position = "bottom", plot.margin = margin(5.5, 58, 5.5, 5.5))
ggsave(file.path(figures_dir, "part2_mean_zscore_age_effect_forest.png"), p_mean, width = 6.5, height = 3.8, dpi = 450)
ggsave(file.path(figures_dir, "part2_mean_zscore_age_effect_forest.pdf"), p_mean, width = 6.5, height = 3.8)

annot_mean <- primary_mean[, .(module = feature, label = paste0("b/10y=", sprintf("%+.2f", age_beta_per_decade), "\nFDR=", fmt_p(age_fdr)))]
p2_mean <- ggplot(plot_dt, aes(x = age, y = mean_zscore_score, color = lineage)) +
  geom_point(alpha = 0.22, size = 0.55) +
  geom_smooth(method = "lm", color = "#222222", fill = "#AFC7DB", se = TRUE, linewidth = 0.65) +
  geom_text(data = annot_mean, aes(x = 23, y = Inf, label = label), inherit.aes = FALSE, hjust = 0, vjust = 1.15, size = 2.3) +
  facet_wrap(~ feature_label, ncol = 4, scales = "free_y") +
  scale_color_manual(values = lineage_colors) +
  labs(
    title = "Mean z-score donor-level aging-state burdens versus age",
    x = "Age",
    y = "Mean z-score burden"
  ) +
  theme_classic(base_size = 9) +
  theme(legend.position = "bottom")
ggsave(file.path(figures_dir, "part2_mean_zscore_age_trends.png"), p2_mean, width = 8.0, height = 4.8, dpi = 450)
ggsave(file.path(figures_dir, "part2_mean_zscore_age_trends.pdf"), p2_mean, width = 8.0, height = 4.8)

report_assoc <- primary_auc[order(age_fdr), .(
  feature,
  lineage,
  n_donors,
  beta_per_10y = round(age_beta_per_decade, 3),
  p_value = signif(age_p, 3),
  fdr = signif(age_fdr, 3),
  direction
)]
mean_assoc <- assoc[score == "mean_zscore_score" & analysis_set == "primary_min30"]
mean_assoc <- mean_assoc[match(primary_auc$feature, mean_assoc$feature), .(
  feature,
  mean_beta_per_10y = round(age_beta_per_decade, 3),
  mean_fdr = signif(age_fdr, 3),
  mean_direction = direction
)]
report <- c(
  "# Part 2 Official AUCell State/Pathway Burden and Mean-Score Sensitivity",
  "",
  "## Scope",
  "",
  "This run uses fresh matrices exported from the OneK1K h5ad and scores CD4_T, CD8_T, NK, Mono, and B state/pathway burden features with official Bioconductor `AUCell`. It does not use previous module-score outputs and excludes DC and Other from downstream burden construction.",
  "",
  "For memory tractability, each broad-lineage AUCell run uses the module genes plus a fixed 1000-gene background selected from h5ad variable-gene statistics. The same exported expression matrices are used for mean z-score sensitivity analysis.",
  "",
  "## Primary Official AUCell Age Associations",
  "",
  markdown_table(report_assoc),
  "",
  "## Mean Z-Score Sensitivity",
  "",
  markdown_table(mean_assoc),
  "",
  "## Outputs",
  "",
  "- `tables/donor_lineage_aging_burden_long.official_AUCell.tsv`",
  "- `tables/donor_lineage_aging_burden_wide.official_AUCell.tsv`",
  "- `tables/donor_lineage_aging_burden_wide.mean_zscore.tsv`",
  "- `tables/burden_age_association.official_AUCell_and_mean.tsv`",
  "- `tables/part2_AUCell_vs_mean_sensitivity.tsv`",
  "- `figures/part2_official_AUCell_age_effect_forest.png/.pdf`",
  "- `figures/part2_official_AUCell_age_trends.png/.pdf`",
  "- `figures/part2_mean_zscore_age_effect_forest.png/.pdf`",
  "- `figures/part2_mean_zscore_age_trends.png/.pdf`"
)
writeLines(report, file.path(reports_dir, "PART2_OFFICIAL_AUCELL_AND_MEAN_SENSITIVITY.md"))
message("Official AUCell Part 2 complete.")
