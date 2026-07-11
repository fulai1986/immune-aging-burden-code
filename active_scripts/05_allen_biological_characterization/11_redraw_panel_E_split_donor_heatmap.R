#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(scales)
})

root <- Sys.getenv("AGING_PROJECT_DIR", unset = getwd())
out_dir <- file.path(root, "external_rf_highlow_pathway")
table_dir <- file.path(out_dir, "tables")
fig_dir <- file.path(out_dir, "figures")

scores <- read.delim(file.path(table_dir, "allen_hallmark_aging_pathway_scores.tsv"),
                     stringsAsFactors = FALSE, check.names = FALSE)
effects <- read.delim(file.path(table_dir, "allen_highlow_hallmark_aging_pathway_effects.tsv"),
                      stringsAsFactors = FALSE, check.names = FALSE)

top_pathways <- effects %>%
  filter(lineage == "CD8_T", adjusted_beta_high_vs_low > 0) %>%
  arrange(fdr_all_tests, adjusted_p) %>%
  slice_head(n = 8) %>%
  pull(hallmark_pathway)

short <- c(
  "Allograft Rejection" = "Allograft rejection",
  "Complement" = "Complement",
  "Interferon Gamma Response" = "IFN-gamma",
  "TNF-alpha Signaling via NF-kB" = "TNF/NF-kB",
  "Inflammatory Response" = "Inflammatory response",
  "Interferon Alpha Response" = "IFN-alpha",
  "IL-6/JAK/STAT3 Signaling" = "IL6/JAK/STAT3",
  "Apoptosis" = "Apoptosis",
  "p53 Pathway" = "p53",
  "Reactive Oxygen Species Pathway" = "ROS",
  "mTORC1 Signaling" = "mTORC1",
  "Hypoxia" = "Hypoxia",
  "Oxidative Phosphorylation" = "OXPHOS",
  "E2F Targets" = "E2F targets",
  "G2-M Checkpoint" = "G2M checkpoint"
)

effect_order <- effects %>%
  filter(lineage == "CD8_T", hallmark_pathway %in% top_pathways) %>%
  arrange(adjusted_beta_high_vs_low) %>%
  mutate(pathway_short = short[hallmark_pathway]) %>%
  pull(pathway_short)

heat <- scores %>%
  filter(lineage == "CD8_T",
         hallmark_pathway %in% top_pathways,
         high_low_group %in% c("Low", "High")) %>%
  mutate(pathway_short = short[hallmark_pathway]) %>%
  group_by(hallmark_pathway) %>%
  mutate(scaled_score = as.numeric(scale(z_hallmark_score))) %>%
  ungroup() %>%
  mutate(scaled_score = pmax(pmin(scaled_score, 2.4), -2.4))

donor_order <- heat %>%
  group_by(sample_id, high_low_group) %>%
  summarise(mean_cd8_hallmark_activity = mean(scaled_score, na.rm = TRUE),
            acceleration = first(immune_age_acceleration_random_forest), .groups = "drop") %>%
  mutate(high_low_group = factor(high_low_group, levels = c("Low", "High"))) %>%
  arrange(high_low_group, mean_cd8_hallmark_activity) %>%
  mutate(donor_index = row_number())

heat <- heat %>%
  left_join(donor_order, by = c("sample_id", "high_low_group")) %>%
  mutate(
    pathway_short = factor(pathway_short, levels = effect_order),
    pathway_index = as.integer(pathway_short)
  )

anno <- donor_order %>%
  mutate(
    ymin = length(effect_order) + 0.70,
    ymax = length(effect_order) + 1.08,
    group_fill = ifelse(high_low_group == "Low", -2.4, 2.4)
  )

split_x <- max(donor_order$donor_index[donor_order$high_low_group == "Low"]) + 0.5
low_mid <- median(donor_order$donor_index[donor_order$high_low_group == "Low"])
high_mid <- median(donor_order$donor_index[donor_order$high_low_group == "High"])

write.table(
  heat,
  file.path(table_dir, "figure5_panel_E_cd8_split_donor_heatmap_data.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

p <- ggplot() +
  geom_tile(data = heat, aes(x = donor_index, y = pathway_index, fill = scaled_score),
            width = 0.95, height = 0.88) +
  geom_tile(data = anno, aes(x = donor_index, y = (ymin + ymax) / 2, fill = group_fill),
            width = 0.95, height = 0.32) +
  annotate("segment", x = 0.35, xend = 0.35, y = 0.55, yend = length(effect_order) + 0.45,
           linewidth = 0.45, color = "black") +
  annotate("text", x = low_mid, y = length(effect_order) + 1.34, label = "Low acceleration",
           size = 3.3, fontface = "bold", color = "#2C6FB7") +
  annotate("text", x = high_mid, y = length(effect_order) + 1.34, label = "High acceleration",
           size = 3.3, fontface = "bold", color = "#D55E00") +
  scale_y_continuous(
    breaks = seq_along(effect_order),
    labels = effect_order,
    expand = expansion(mult = c(0.02, 0.08))
  ) +
  scale_x_continuous(expand = c(0, 0), breaks = NULL) +
  scale_fill_gradient2(
    low = "#2C6FB7", mid = "white", high = "#C9354C",
    midpoint = 0, limits = c(-2.4, 2.4), oob = squish,
    name = "Scaled\nactivity"
  ) +
  labs(
    title = "CD8 Hallmark activity in RF-defined donors",
    subtitle = "Top CD8 aging-related Hallmark pathways; donors ordered by mean pathway activity within group",
    x = NULL,
    y = NULL
  ) +
  coord_cartesian(clip = "off") +
  theme_classic(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 15, margin = margin(b = 3)),
    plot.subtitle = element_text(size = 9.5, color = "grey30", margin = margin(b = 7)),
    axis.text.y = element_text(size = 9.8, color = "grey12"),
    axis.ticks = element_blank(),
    axis.line.y = element_blank(),
    axis.line.x = element_blank(),
    legend.position = "right",
    plot.margin = margin(10, 14, 10, 10)
  )

ggsave(file.path(fig_dir, "figure5_panel_E_cd8_split_donor_heatmap_v2.png"),
       p, width = 7.5, height = 4.7, dpi = 360)
ggsave(file.path(fig_dir, "figure5_panel_E_cd8_split_donor_heatmap_v2.pdf"),
       p, width = 7.5, height = 4.7)

message("Wrote redesigned panel E donor heatmap.")
