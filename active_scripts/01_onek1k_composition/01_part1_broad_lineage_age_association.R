#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

project_dir <- normalizePath(file.path(getwd(), "aging"), mustWork = FALSE)
source_dir <- normalizePath(file.path(getwd(), "onek1k_vte_data", "immune_aging"), mustWork = TRUE)
tables_dir <- file.path(project_dir, "tables")
figures_dir <- file.path(project_dir, "figures")
reports_dir <- file.path(project_dir, "reports")
dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(reports_dir, recursive = TRUE, showWarnings = FALSE)

meta_path <- file.path(source_dir, "donor_metadata.tsv")
l2_path <- file.path(source_dir, "donor_predicted_l2_proportions.tsv")
if (!file.exists(meta_path)) stop("Missing donor metadata: ", meta_path)
if (!file.exists(l2_path)) stop("Missing predicted L2 proportions: ", l2_path)

age_order <- c("young", "middle", "young-old", "old", "oldest-old")
age_labels <- c(
  young = "19-39",
  middle = "40-59",
  "young-old" = "60-74",
  old = "75-84",
  "oldest-old" = "85-97"
)
lineage_order <- c("CD4_T", "CD8_T", "NK", "B", "Mono", "DC", "Other")
lineage_colors <- c(
  CD4_T = "#3B6FB6",
  CD8_T = "#C94F5D",
  NK = "#5D9651",
  B = "#D59A2E",
  Mono = "#7A5AA6",
  DC = "#42A6A4",
  Other = "#8A8A8A"
)

mapping <- data.table(
  predicted_celltype_l2 = c(
    "CD4 Naive", "CD4 TCM", "CD4 TEM", "CD4 CTL", "CD4 Proliferating", "Treg",
    "CD8 Naive", "CD8 TCM", "CD8 TEM", "CD8 Proliferating",
    "NK", "NK_CD56bright", "NK Proliferating", "ILC",
    "B naive", "B memory", "B intermediate", "Plasmablast",
    "CD14 Mono", "CD16 Mono",
    "cDC1", "cDC2", "pDC",
    "MAIT", "gdT", "dnT", "HSPC", "Platelet", "Eryth", "Doublet", "ASDC"
  ),
  broad_lineage = c(
    rep("CD4_T", 6),
    rep("CD8_T", 4),
    rep("NK", 4),
    rep("B", 4),
    rep("Mono", 2),
    rep("DC", 3),
    rep("Other", 8)
  )
)
fwrite(mapping, file.path(tables_dir, "broad_lineage_mapping.tsv"), sep = "\t")

meta <- fread(meta_path)
l2 <- fread(l2_path)
setnames(l2, "cell_type", "predicted_celltype_l2")

needed_meta <- c("donor_id", "age", "age_group", "sex", "n_cells")
missing_meta <- setdiff(needed_meta, names(meta))
if (length(missing_meta) > 0) stop("Missing metadata columns: ", paste(missing_meta, collapse = ", "))
needed_l2 <- c("donor_id", "predicted_celltype_l2", "n_cells", "donor_total_cells", "proportion")
missing_l2 <- setdiff(needed_l2, names(l2))
if (length(missing_l2) > 0) stop("Missing L2 columns: ", paste(missing_l2, collapse = ", "))

l2 <- merge(l2, mapping, by = "predicted_celltype_l2", all.x = TRUE, sort = FALSE)
l2[is.na(broad_lineage), broad_lineage := "Other"]
l2[, broad_lineage := factor(broad_lineage, levels = lineage_order)]

broad_long <- l2[, .(
  count = sum(n_cells),
  total_cells = max(donor_total_cells)
), by = .(donor_id, broad_lineage)]
donor_lineages <- CJ(
  donor_id = unique(meta$donor_id),
  broad_lineage = factor(lineage_order, levels = lineage_order),
  unique = TRUE
)
broad_long <- merge(donor_lineages, broad_long, by = c("donor_id", "broad_lineage"), all.x = TRUE, sort = FALSE)
broad_long[is.na(count), count := 0L]
broad_long <- merge(
  broad_long,
  meta[, .(donor_id, age, age_group, sex, total_cells = n_cells)],
  by = "donor_id",
  all.x = TRUE,
  sort = FALSE
)
broad_long[is.na(total_cells.x), total_cells.x := total_cells.y]
broad_long[, total_cells := total_cells.x]
broad_long[, c("total_cells.x", "total_cells.y") := NULL]
broad_long[, fraction := count / total_cells]
broad_long[, age_group := factor(age_group, levels = age_order)]
broad_long[, broad_lineage := factor(broad_lineage, levels = lineage_order)]
setorder(broad_long, donor_id, broad_lineage)

counts_wide <- dcast(
  broad_long,
  donor_id + age + sex + total_cells ~ broad_lineage,
  value.var = "count",
  fill = 0
)
for (lin in lineage_order) setnames(counts_wide, lin, paste0(lin, "_count"))
fractions_wide <- dcast(
  broad_long,
  donor_id + age + sex + total_cells ~ broad_lineage,
  value.var = "fraction",
  fill = 0
)
for (lin in lineage_order) setnames(fractions_wide, lin, paste0(lin, "_fraction"))

donor_broad <- merge(counts_wide, fractions_wide, by = c("donor_id", "age", "sex", "total_cells"), sort = FALSE)
setcolorder(
  donor_broad,
  c(
    "donor_id", "age", "sex", "total_cells",
    as.vector(rbind(paste0(lineage_order, "_count"), paste0(lineage_order, "_fraction")))
  )
)
setorder(donor_broad, age, donor_id)

donor_metadata <- meta[, .(donor_id, age, age_group, sex, total_cells = n_cells)]
setorder(donor_metadata, age, donor_id)

fraction_long <- broad_long[, .(donor_id, age, sex, age_group, total_cells, broad_lineage, count, fraction)]
setnames(fraction_long, "broad_lineage", "lineage")

age_group_summary <- fraction_long[, .(
  n_donors = uniqueN(donor_id),
  total_cells = sum(count),
  mean_fraction = mean(fraction),
  median_fraction = median(fraction),
  sd_fraction = sd(fraction)
), by = .(age_group, lineage)]
age_group_summary[, age_group := factor(age_group, levels = age_order)]
age_group_summary[, lineage := factor(lineage, levels = lineage_order)]
setorder(age_group_summary, age_group, lineage)

logit <- function(x) {
  eps <- 0.5 / max(donor_broad$total_cells)
  x <- pmin(pmax(x, eps), 1 - eps)
  log(x / (1 - x))
}

association_rows <- list()
for (lin in lineage_order) {
  dt <- donor_broad[, .(
    donor_id,
    age,
    sex = factor(sex),
    total_cells,
    fraction = get(paste0(lin, "_fraction"))
  )]
  dt[, log10_total_cells := log10(total_cells)]
  dt[, logit_fraction := logit(fraction)]

  fit_main <- lm(logit_fraction ~ age + sex + log10_total_cells, data = dt)
  fit_int <- lm(logit_fraction ~ age + sex + age:sex + log10_total_cells, data = dt)

  main_coef <- as.data.table(summary(fit_main)$coefficients, keep.rownames = "term")
  int_coef <- as.data.table(summary(fit_int)$coefficients, keep.rownames = "term")
  setnames(main_coef, c("Estimate", "Std. Error", "t value", "Pr(>|t|)"), c("estimate", "std_error", "statistic", "p_value"))
  setnames(int_coef, c("Estimate", "Std. Error", "t value", "Pr(>|t|)"), c("estimate", "std_error", "statistic", "p_value"))

  main_age <- main_coef[term == "age"]
  int_terms <- int_coef[term %in% c("age", "sexmale", "age:sexmale")]

  association_rows[[length(association_rows) + 1]] <- data.table(
    lineage = lin,
    model = "main",
    term = main_age$term,
    estimate = main_age$estimate,
    std_error = main_age$std_error,
    statistic = main_age$statistic,
    p_value = main_age$p_value,
    n_donors = nrow(dt),
    mean_fraction = mean(dt$fraction),
    formula = "logit_fraction ~ age + sex + log10(total_cells)"
  )
  association_rows[[length(association_rows) + 1]] <- data.table(
    lineage = lin,
    model = "age_by_sex",
    term = int_terms$term,
    estimate = int_terms$estimate,
    std_error = int_terms$std_error,
    statistic = int_terms$statistic,
    p_value = int_terms$p_value,
    n_donors = nrow(dt),
    mean_fraction = mean(dt$fraction),
    formula = "logit_fraction ~ age + sex + age:sex + log10(total_cells)"
  )
}
lineage_age_association <- rbindlist(association_rows, use.names = TRUE)
lineage_age_association[, fdr := p.adjust(p_value, method = "BH"), by = .(model, term)]
lineage_age_association[, lineage := factor(lineage, levels = lineage_order)]
setorder(lineage_age_association, model, term, lineage)

fwrite(donor_metadata, file.path(tables_dir, "donor_metadata.tsv"), sep = "\t")
fwrite(donor_broad, file.path(tables_dir, "donor_broad_lineage_counts.tsv"), sep = "\t")
fwrite(fractions_wide, file.path(tables_dir, "donor_broad_lineage_fractions.tsv"), sep = "\t")
fwrite(fraction_long, file.path(tables_dir, "donor_broad_lineage_long.tsv"), sep = "\t")
fwrite(lineage_age_association, file.path(tables_dir, "lineage_age_association.tsv"), sep = "\t")
fwrite(age_group_summary, file.path(tables_dir, "age_group_summary.tsv"), sep = "\t")

plot_theme <- theme_minimal(base_size = 11) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold"),
    legend.title = element_blank()
  )

pub_theme <- theme_classic(base_size = 8) +
  theme(
    text = element_text(family = "Helvetica"),
    axis.title = element_text(size = 8),
    axis.text = element_text(size = 7, color = "#222222"),
    strip.background = element_rect(fill = "#F2F2F2", color = "#D6D6D6", linewidth = 0.35),
    strip.text = element_text(size = 7, face = "bold"),
    legend.text = element_text(size = 7),
    legend.title = element_blank(),
    plot.title = element_text(size = 9, face = "bold", hjust = 0),
    plot.subtitle = element_text(size = 7, color = "#444444", hjust = 0),
    panel.grid.major.y = element_line(color = "#ECECEC", linewidth = 0.25),
    panel.grid.minor = element_blank()
  )

format_p <- function(p) {
  ifelse(
    is.na(p),
    "NA",
    ifelse(p < 1e-4, formatC(p, format = "e", digits = 1), sprintf("%.3f", p))
  )
}

save_pub <- function(plot, stem, width, height) {
  ggsave(file.path(figures_dir, paste0(stem, ".png")), plot, width = width, height = height, dpi = 450)
  ggsave(file.path(figures_dir, paste0(stem, ".pdf")), plot, width = width, height = height)
}

stacked <- age_group_summary[, .(
  mean_fraction = mean(mean_fraction)
), by = .(age_group, lineage)]
p1 <- ggplot(stacked, aes(x = age_group, y = mean_fraction, fill = lineage)) +
  geom_col(width = 0.76, color = "white", linewidth = 0.25) +
  scale_x_discrete(labels = age_labels) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1), expand = c(0, 0)) +
  scale_fill_manual(values = lineage_colors) +
  labs(title = "Mean broad immune lineage composition by age group", x = "Age group", y = "Mean donor fraction") +
  plot_theme
ggsave(file.path(figures_dir, "figure1_age_group_lineage_stacked_bar.png"), p1, width = 8.2, height = 5.0, dpi = 300)

p2 <- ggplot(fraction_long, aes(x = age, y = fraction, color = lineage)) +
  geom_point(alpha = 0.22, size = 0.9) +
  geom_smooth(method = "lm", se = TRUE, linewidth = 1.0) +
  facet_wrap(~ lineage, ncol = 4, scales = "free_y") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_color_manual(values = lineage_colors) +
  labs(title = "Broad lineage donor fraction versus chronological age", x = "Age", y = "Donor fraction") +
  plot_theme +
  theme(legend.position = "none")
ggsave(file.path(figures_dir, "figure1_lineage_fraction_vs_age_trends.png"), p2, width = 11.0, height = 6.2, dpi = 300)

forest <- lineage_age_association[model == "main" & term == "age"]
forest[, lower := estimate - 1.96 * std_error]
forest[, upper := estimate + 1.96 * std_error]
p3 <- ggplot(forest, aes(x = estimate, y = lineage, color = lineage)) +
  geom_vline(xintercept = 0, color = "#555555", linewidth = 0.7, linetype = "dashed") +
  geom_errorbar(aes(xmin = lower, xmax = upper), orientation = "y", width = 0.18, linewidth = 0.9) +
  geom_point(size = 2.4) +
  scale_color_manual(values = lineage_colors) +
  labs(title = "Age effect on logit donor lineage fraction", x = "Age coefficient (main model)", y = NULL) +
  plot_theme +
  theme(legend.position = "none")
ggsave(file.path(figures_dir, "figure1_age_effect_forest_plot.png"), p3, width = 7.2, height = 4.5, dpi = 300)

p4 <- ggplot(fraction_long, aes(x = age, y = fraction, color = sex)) +
  geom_point(alpha = 0.18, size = 0.8) +
  geom_smooth(method = "lm", se = FALSE, linewidth = 1.0) +
  facet_wrap(~ lineage, ncol = 4, scales = "free_y") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_color_manual(values = c(female = "#B44E72", male = "#3D7B80")) +
  labs(title = "Sex-stratified broad lineage age trends", x = "Age", y = "Donor fraction") +
  plot_theme
ggsave(file.path(figures_dir, "figure1_sex_stratified_age_trends.png"), p4, width = 11.0, height = 6.2, dpi = 300)

main_stats <- lineage_age_association[model == "main" & term == "age", .(
  lineage = factor(as.character(lineage), levels = lineage_order),
  beta_per_10y = estimate * 10,
  se_per_10y = std_error * 10,
  p_value,
  fdr
)]
main_stats[, lower := beta_per_10y - 1.96 * se_per_10y]
main_stats[, upper := beta_per_10y + 1.96 * se_per_10y]
main_stats[, stat_label := paste0(
  "b/10y = ", sprintf("%+.3f", beta_per_10y),
  "\nFDR = ", format_p(fdr)
)]

interaction_stats <- lineage_age_association[model == "age_by_sex" & term == "age:sexmale", .(
  lineage = factor(as.character(lineage), levels = lineage_order),
  interaction_beta_per_10y = estimate * 10,
  interaction_fdr = fdr
)]
interaction_stats[, stat_label := paste0(
  "age x sex FDR = ", format_p(interaction_fdr)
)]

age_n <- unique(fraction_long[, .(age_group, donor_id)])[, .(n_donors = uniqueN(donor_id)), by = age_group]
age_n[, label := paste0("n=", n_donors)]
age_n[, y := 1.025]

p1_pub <- ggplot(stacked, aes(x = age_group, y = mean_fraction, fill = lineage)) +
  geom_col(width = 0.72, color = "white", linewidth = 0.25) +
  geom_text(
    data = age_n,
    aes(x = age_group, y = y, label = label),
    inherit.aes = FALSE,
    size = 2.2,
    color = "#333333"
  ) +
  scale_x_discrete(labels = age_labels) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1), limits = c(0, 1.08), expand = c(0, 0)) +
  scale_fill_manual(values = lineage_colors) +
  labs(
    title = "A  Broad immune lineage composition",
    subtitle = "Bars show mean donor fractions; age bins are used for visualization only.",
    x = "Age group",
    y = "Mean donor fraction"
  ) +
  pub_theme +
  theme(legend.position = "right")
save_pub(p1_pub, "figure1A_broad_lineage_composition_publication", 7.2, 4.0)

trend_annot <- merge(
  fraction_long[, .(x = min(age) + 3, y = max(fraction, na.rm = TRUE) * 0.92), by = lineage],
  main_stats[, .(lineage, stat_label)],
  by = "lineage",
  all.x = TRUE,
  sort = FALSE
)
trend_annot[, lineage := factor(lineage, levels = lineage_order)]

p2_pub <- ggplot(fraction_long, aes(x = age, y = fraction)) +
  geom_point(aes(color = sex), alpha = 0.18, size = 0.45, stroke = 0) +
  geom_smooth(color = "#222222", fill = "#AFC7DB", method = "lm", se = TRUE, linewidth = 0.65) +
  geom_text(
    data = trend_annot,
    aes(x = x, y = y, label = stat_label),
    inherit.aes = FALSE,
    hjust = 0,
    vjust = 1,
    size = 2.0,
    lineheight = 0.95,
    color = "#111111"
  ) +
  facet_wrap(~ lineage, ncol = 4, scales = "free_y") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_color_manual(values = c(female = "#CC79A7", male = "#0072B2")) +
  labs(
    title = "B  Donor-level lineage fractions versus age",
    subtitle = "Statistics show main-model age effects on logit fractions, adjusted for sex and log10(total cells).",
    x = "Chronological age",
    y = "Donor fraction"
  ) +
  pub_theme +
  theme(legend.position = "bottom")
save_pub(p2_pub, "figure1B_lineage_fraction_age_trends_publication", 7.2, 4.6)

forest_pub <- copy(main_stats)
forest_pub[, lineage := factor(lineage, levels = rev(lineage_order))]
forest_pub[, fdr_label := paste0("FDR ", format_p(fdr))]
p3_pub <- ggplot(forest_pub, aes(x = beta_per_10y, y = lineage)) +
  geom_vline(xintercept = 0, color = "#666666", linewidth = 0.45, linetype = "dashed") +
  geom_errorbar(aes(xmin = lower, xmax = upper, color = lineage), orientation = "y", width = 0.16, linewidth = 0.7) +
  geom_point(aes(color = lineage), size = 2.1) +
  geom_text(aes(x = max(upper) + 0.015, label = fdr_label), hjust = 0, size = 2.1, color = "#222222") +
  scale_color_manual(values = lineage_colors) +
  labs(
    title = "C  Adjusted age effect by lineage",
    subtitle = "Points show logit-fraction effect per 10 years; whiskers show 95% confidence intervals.",
    x = "Age coefficient per 10 years",
    y = NULL
  ) +
  coord_cartesian(xlim = c(min(forest_pub$lower) - 0.02, max(forest_pub$upper) + 0.08), clip = "off") +
  pub_theme +
  theme(legend.position = "none", plot.margin = margin(5.5, 42, 5.5, 5.5))
save_pub(p3_pub, "figure1C_age_effect_forest_publication", 4.5, 3.1)

sex_annot <- merge(
  fraction_long[, .(x = min(age) + 3, y = max(fraction, na.rm = TRUE) * 0.92), by = lineage],
  interaction_stats[, .(lineage, stat_label)],
  by = "lineage",
  all.x = TRUE,
  sort = FALSE
)
sex_annot[, lineage := factor(lineage, levels = lineage_order)]

p4_pub <- ggplot(fraction_long, aes(x = age, y = fraction, color = sex)) +
  geom_point(alpha = 0.16, size = 0.42, stroke = 0) +
  geom_smooth(method = "lm", se = FALSE, linewidth = 0.65) +
  geom_text(
    data = sex_annot,
    aes(x = x, y = y, label = stat_label),
    inherit.aes = FALSE,
    hjust = 0,
    vjust = 1,
    size = 2.0,
    color = "#111111"
  ) +
  facet_wrap(~ lineage, ncol = 4, scales = "free_y") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_color_manual(values = c(female = "#CC79A7", male = "#0072B2")) +
  labs(
    title = "D  Sex-stratified lineage age trends",
    subtitle = "Annotations show FDR for the age-by-sex interaction term.",
    x = "Chronological age",
    y = "Donor fraction"
  ) +
  pub_theme +
  theme(legend.position = "bottom")
save_pub(p4_pub, "figure1D_sex_stratified_age_trends_publication", 7.2, 4.6)

qc <- data.table(
  metric = c(
    "n_donors",
    "n_cells",
    "min_age",
    "max_age",
    "female_donors",
    "male_donors",
    "broad_lineages",
    "unmapped_l2_labels"
  ),
  value = c(
    uniqueN(meta$donor_id),
    sum(meta$n_cells),
    min(meta$age),
    max(meta$age),
    sum(meta$sex == "female"),
    sum(meta$sex == "male"),
    length(lineage_order),
    sum(!unique(l2$predicted_celltype_l2) %in% mapping$predicted_celltype_l2)
  )
)
fwrite(qc, file.path(tables_dir, "part1_qc_summary.tsv"), sep = "\t")

top_assoc <- forest[order(p_value)][, .(
  lineage = as.character(lineage),
  age_beta = round(estimate, 5),
  p_value = signif(p_value, 4),
  fdr = signif(fdr, 4),
  mean_fraction = round(mean_fraction, 4)
)]

report <- c(
  "# Part 1 Broad Immune Lineage Mapping and Age Association",
  "",
  "## Inputs",
  "",
  paste0("- Donor metadata: `", meta_path, "`"),
  paste0("- Donor predicted L2 proportions: `", l2_path, "`"),
  "",
  "These inputs were previously exported from the OneK1K CELLxGENE h5ad obs metadata; this Part 1 run remaps `predicted.celltype.l2` into six broad lineages plus Other.",
  "",
  "## QC",
  "",
  paste0("- Donors: ", uniqueN(meta$donor_id)),
  paste0("- Cells: ", format(sum(meta$n_cells), big.mark = ",")),
  paste0("- Age range: ", min(meta$age), "-", max(meta$age)),
  paste0("- Sex: ", sum(meta$sex == "female"), " female, ", sum(meta$sex == "male"), " male"),
  "",
  "## Main Age Associations",
  "",
  paste(capture.output(print(top_assoc)), collapse = "\n"),
  "",
  "## Outputs",
  "",
  "- `tables/donor_metadata.tsv`",
  "- `tables/broad_lineage_mapping.tsv`",
  "- `tables/donor_broad_lineage_counts.tsv`",
  "- `tables/donor_broad_lineage_fractions.tsv`",
  "- `tables/donor_broad_lineage_long.tsv`",
  "- `tables/lineage_age_association.tsv`",
  "- `tables/age_group_summary.tsv`",
  "- `figures/figure1_age_group_lineage_stacked_bar.png`",
  "- `figures/figure1_lineage_fraction_vs_age_trends.png`",
  "- `figures/figure1_age_effect_forest_plot.png`",
  "- `figures/figure1_sex_stratified_age_trends.png`",
  "- `figures/figure1A_broad_lineage_composition_publication.png/.pdf`",
  "- `figures/figure1B_lineage_fraction_age_trends_publication.png/.pdf`",
  "- `figures/figure1C_age_effect_forest_publication.png/.pdf`",
  "- `figures/figure1D_sex_stratified_age_trends_publication.png/.pdf`"
)
writeLines(report, file.path(reports_dir, "PART1_BROAD_LINEAGE_AGE_ASSOCIATION.md"))

message("Part 1 complete.")
message("Wrote tables to: ", tables_dir)
message("Wrote figures to: ", figures_dir)
message("Wrote report to: ", file.path(reports_dir, "PART1_BROAD_LINEAGE_AGE_ASSOCIATION.md"))
