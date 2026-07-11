#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

root <- Sys.getenv("AGING_PROJECT_DIR", unset = getwd())
out_dir <- file.path(root, "external_rf_highlow_pathway")
table_dir <- file.path(out_dir, "tables")
figure_dir <- file.path(out_dir, "figures")
report_dir <- file.path(out_dir, "reports")

dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)

input_path <- file.path(root, "tables", "part4c_allen_global_burden_model_predictions.tsv")
dat <- read.delim(input_path, stringsAsFactors = FALSE, check.names = FALSE)

feature_map <- data.frame(
  feature = c(
    "composition_core_naive_CD4_loss",
    "composition_core_naive_CD8_loss",
    "composition_core_NK_expansion",
    "composition_core_B_loss",
    "composition_core_Mono_expansion",
    "cytotoxic_CD8_burden",
    "naive_CD8_loss_state",
    "cell_cycle_CD8",
    "cytotoxic_NK_burden",
    "senescence_SASP_CD8",
    "B_aging_burden"
  ),
  display_name = c(
    "Naive CD4 loss",
    "Naive CD8 loss",
    "NK expansion",
    "B loss",
    "Mono expansion",
    "CD8 cytotoxicity",
    "Naive CD8 state loss",
    "CD8 cell cycle",
    "NK cytotoxicity",
    "CD8 SASP",
    "B aging"
  ),
  feature_class = c(rep("Composition", 5), rep("State/pathway", 6)),
  stringsAsFactors = FALSE
)

missing_features <- setdiff(feature_map$feature, names(dat))
if (length(missing_features) > 0) {
  stop("Missing final burden feature columns: ", paste(missing_features, collapse = ", "))
}

dat <- dat %>%
  mutate(
    log_total_cells = log(total_cells),
    sex = factor(sex),
    cmv = factor(cmv),
    acceleration_rank = rank(immune_age_acceleration_random_forest, ties.method = "first")
  )

n <- nrow(dat)
n_tail <- ceiling(n * 0.20)
dat <- dat %>%
  arrange(immune_age_acceleration_random_forest) %>%
  mutate(
    rf_acceleration_group = case_when(
      row_number() <= n_tail ~ "Low acceleration",
      row_number() > n - n_tail ~ "High acceleration",
      TRUE ~ "Middle 60%"
    ),
    high_low_group = factor(
      ifelse(rf_acceleration_group == "High acceleration", "High",
             ifelse(rf_acceleration_group == "Low acceleration", "Low", NA_character_)),
      levels = c("Low", "High")
    )
  ) %>%
  arrange(sample_id)

write.table(
  dat,
  file.path(table_dir, "allen_rf_acceleration_group_assignments.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

group_summary <- dat %>%
  group_by(rf_acceleration_group) %>%
  summarise(
    n = n(),
    age_mean = mean(age, na.rm = TRUE),
    age_sd = sd(age, na.rm = TRUE),
    age_min = min(age, na.rm = TRUE),
    age_max = max(age, na.rm = TRUE),
    female_n = sum(sex == "Female", na.rm = TRUE),
    male_n = sum(sex == "Male", na.rm = TRUE),
    cmv_positive_n = sum(cmv == "Positive", na.rm = TRUE),
    cmv_negative_n = sum(cmv == "Negative", na.rm = TRUE),
    cmv_equivocal_n = sum(cmv == "Equivocal", na.rm = TRUE),
    total_cells_median = median(total_cells, na.rm = TRUE),
    rf_acceleration_mean = mean(immune_age_acceleration_random_forest, na.rm = TRUE),
    rf_acceleration_sd = sd(immune_age_acceleration_random_forest, na.rm = TRUE),
    global_burden_mean = mean(global_final_immune_aging_burden, na.rm = TRUE),
    global_burden_residual_age_sex_mean = mean(global_burden_residual_age_sex, na.rm = TRUE),
    .groups = "drop"
  )

write.table(
  group_summary,
  file.path(table_dir, "allen_rf_acceleration_group_summary.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

highlow <- dat %>%
  filter(!is.na(high_low_group), cmv %in% c("Positive", "Negative")) %>%
  mutate(
    cmv = factor(as.character(cmv), levels = c("Negative", "Positive")),
    sex = factor(as.character(sex), levels = c("Female", "Male"))
  )

fit_one <- function(feature) {
  formula_text <- paste0("`", feature, "` ~ high_low_group + age + sex + cmv + log_total_cells")
  fit <- lm(as.formula(formula_text), data = highlow)
  coefs <- summary(fit)$coefficients
  term <- "high_low_groupHigh"
  ci <- confint(fit, parm = term)
  high_vals <- highlow[[feature]][highlow$high_low_group == "High"]
  low_vals <- highlow[[feature]][highlow$high_low_group == "Low"]
  pooled_sd <- sqrt(((length(high_vals) - 1) * var(high_vals, na.rm = TRUE) +
                     (length(low_vals) - 1) * var(low_vals, na.rm = TRUE)) /
                    (length(high_vals) + length(low_vals) - 2))
  raw_cohen_d <- (mean(high_vals, na.rm = TRUE) - mean(low_vals, na.rm = TRUE)) / pooled_sd
  data.frame(
    feature = feature,
    n_model = nobs(fit),
    n_high = sum(highlow$high_low_group == "High" & !is.na(highlow[[feature]])),
    n_low = sum(highlow$high_low_group == "Low" & !is.na(highlow[[feature]])),
    high_mean = mean(high_vals, na.rm = TRUE),
    low_mean = mean(low_vals, na.rm = TRUE),
    raw_difference_high_minus_low = mean(high_vals, na.rm = TRUE) - mean(low_vals, na.rm = TRUE),
    raw_cohen_d = raw_cohen_d,
    adjusted_beta_high_vs_low = coefs[term, "Estimate"],
    adjusted_se = coefs[term, "Std. Error"],
    adjusted_t = coefs[term, "t value"],
    adjusted_p = coefs[term, "Pr(>|t|)"],
    adjusted_ci_low = ci[1],
    adjusted_ci_high = ci[2],
    stringsAsFactors = FALSE
  )
}

effects <- bind_rows(lapply(feature_map$feature, fit_one)) %>%
  left_join(feature_map, by = "feature") %>%
  mutate(
    adjusted_fdr = p.adjust(adjusted_p, method = "BH"),
    direction = ifelse(adjusted_beta_high_vs_low > 0, "Higher in high acceleration", "Lower in high acceleration")
  ) %>%
  arrange(feature_class, desc(abs(adjusted_beta_high_vs_low)))

write.table(
  effects,
  file.path(table_dir, "allen_high_low_rf_acceleration_final11_feature_effects.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

plot_df <- effects %>%
  mutate(
    display_name = factor(display_name, levels = rev(display_name[order(feature_class, adjusted_beta_high_vs_low)])),
    fdr_label = ifelse(adjusted_fdr < 0.001, "FDR <0.001", paste0("FDR ", signif(adjusted_fdr, 2)))
  )

p <- ggplot(plot_df, aes(x = adjusted_beta_high_vs_low, y = display_name, color = feature_class)) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = 0.5, color = "grey35") +
  geom_errorbarh(aes(xmin = adjusted_ci_low, xmax = adjusted_ci_high), height = 0, linewidth = 0.9) +
  geom_point(size = 3.2) +
  geom_text(aes(label = fdr_label), x = max(plot_df$adjusted_ci_high, na.rm = TRUE) + 0.25,
            hjust = 0, size = 3.2, color = "grey20") +
  scale_color_manual(values = c("Composition" = "#2C6FB7", "State/pathway" = "#C9354C")) +
  labs(
    title = "Allen high vs low RF immune-age acceleration",
    subtitle = "Adjusted for chronological age, sex, CMV status, and log(total cells)",
    x = "Adjusted high-vs-low effect size",
    y = NULL,
    color = NULL
  ) +
  coord_cartesian(xlim = c(min(plot_df$adjusted_ci_low, na.rm = TRUE) - 0.15,
                          max(plot_df$adjusted_ci_high, na.rm = TRUE) + 1.10),
                  clip = "off") +
  theme_classic(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 15),
    plot.subtitle = element_text(size = 10, color = "grey30"),
    axis.text.y = element_text(size = 10),
    legend.position = "bottom",
    plot.margin = margin(10, 70, 10, 10)
  )

ggsave(
  file.path(figure_dir, "allen_high_low_rf_acceleration_final11_feature_effects.png"),
  p, width = 8.5, height = 5.4, dpi = 320
)
ggsave(
  file.path(figure_dir, "allen_high_low_rf_acceleration_final11_feature_effects.pdf"),
  p, width = 8.5, height = 5.4
)

report_lines <- c(
  "# Allen RF-defined high/low acceleration feature analysis",
  "",
  paste0("Input: ", input_path),
  paste0("Allen donors: ", n),
  paste0("Top/bottom 20% tail size: ", n_tail, " donors per group"),
  "",
  "High/low groups were defined using residualized RF immune age acceleration.",
  "Adjusted models used high/low group, chronological age, sex, CMV status, and log(total cells).",
  "CMV-equivocal donors were excluded from adjusted models only; group assignment file retains all donors.",
  "",
  "## Group counts",
  paste(capture.output(print(group_summary)), collapse = "\n"),
  "",
  "## Feature effects",
  paste(capture.output(print(effects[, c('display_name', 'feature_class', 'adjusted_beta_high_vs_low', 'adjusted_ci_low', 'adjusted_ci_high', 'adjusted_p', 'adjusted_fdr')])), collapse = "\n")
)

writeLines(report_lines, file.path(report_dir, "allen_rf_highlow_final11_feature_analysis.md"))

message("Wrote outputs to: ", out_dir)
