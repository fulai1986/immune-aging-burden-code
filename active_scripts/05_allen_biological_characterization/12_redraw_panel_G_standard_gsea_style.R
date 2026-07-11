#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(scales)
})

root <- "/Users/fulai/project/aging"
out_dir <- file.path(root, "external_rf_highlow_pathway")
table_dir <- file.path(out_dir, "tables")
fig_dir <- file.path(out_dir, "figures")

curve <- read.delim(file.path(table_dir, "allen_cd8_hallmark_gsea_curve_data.tsv"),
                    stringsAsFactors = FALSE, check.names = FALSE)
ranking <- read.delim(file.path(table_dir, "allen_cd8_highlow_gene_ranking_for_hallmark_gsea.tsv"),
                      stringsAsFactors = FALSE, check.names = FALSE)
effects <- read.delim(file.path(table_dir, "allen_highlow_hallmark_aging_pathway_effects.tsv"),
                      stringsAsFactors = FALSE, check.names = FALSE)

pathway_order <- c(
  "Allograft Rejection",
  "Complement",
  "Interferon Gamma Response",
  "TNF-alpha Signaling via NF-kB"
)

calc_es <- function(stats_named, hit_index) {
  n <- length(stats_named)
  n_hit <- length(hit_index)
  n_miss <- n - n_hit
  hits <- rep(FALSE, n)
  hits[hit_index] <- TRUE
  weights <- abs(stats_named)
  hit_inc <- ifelse(hits, weights / sum(weights[hits]), 0)
  miss_dec <- ifelse(!hits, 1 / n_miss, 0)
  running <- cumsum(hit_inc - miss_dec)
  running[which.max(abs(running))]
}

ranked <- ranking %>%
  arrange(desc(t_stat)) %>%
  filter(is.finite(t_stat), !is.na(gene), gene != "")

stats_named <- ranked$t_stat
names(stats_named) <- ranked$gene
n_genes <- length(stats_named)

set.seed(20260702)
n_perm <- 2000
nes_rows <- list()

for (pw in pathway_order) {
  d <- curve %>%
    filter(pathway == pw) %>%
    arrange(rank)
  stopifnot(nrow(d) == n_genes)
  hit_index <- which(d$hit)
  n_hits <- length(hit_index)
  observed_es <- unique(d$es)[1]

  perm_es <- replicate(n_perm, {
    calc_es(stats_named, sample.int(n_genes, n_hits, replace = FALSE))
  })

  if (observed_es >= 0) {
    denom <- mean(perm_es[perm_es >= 0], na.rm = TRUE)
    nominal_p <- (sum(perm_es >= observed_es, na.rm = TRUE) + 1) /
      (sum(perm_es >= 0, na.rm = TRUE) + 1)
  } else {
    denom <- abs(mean(perm_es[perm_es < 0], na.rm = TRUE))
    nominal_p <- (sum(perm_es <= observed_es, na.rm = TRUE) + 1) /
      (sum(perm_es < 0, na.rm = TRUE) + 1)
  }

  nes_rows[[pw]] <- data.frame(
    pathway = pw,
    es = observed_es,
    nes = observed_es / denom,
    nominal_p = nominal_p,
    n_perm = n_perm,
    n_genes = n_genes,
    n_hits = n_hits,
    stringsAsFactors = FALSE
  )
}

nes_summary <- bind_rows(nes_rows) %>%
  left_join(
    effects %>%
      filter(lineage == "CD8_T", hallmark_pathway %in% pathway_order) %>%
      transmute(pathway = hallmark_pathway, fdr_all_tests),
    by = "pathway"
  ) %>%
  mutate(pathway = factor(pathway, levels = pathway_order))

write.table(
  nes_summary,
  file.path(table_dir, "figure6_panel_G_gsea_style_NES_summary.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

rank_metric <- ranked %>%
  mutate(
    rank = row_number(),
    metric_scaled = t_stat / max(abs(t_stat), na.rm = TRUE)
  ) %>%
  select(rank, metric_scaled, t_stat)

rank_bins <- rank_metric %>%
  mutate(bin = ceiling(rank / max(rank) * 320)) %>%
  group_by(bin) %>%
  summarise(
    xmin = min(rank),
    xmax = max(rank),
    metric_scaled = mean(metric_scaled, na.rm = TRUE),
    .groups = "drop"
  )

plot_rows <- list()
hit_rows <- list()
metric_rows <- list()
rank_bar_rows <- list()
label_rows <- list()

for (pw in pathway_order) {
  d <- curve %>%
    filter(pathway == pw) %>%
    arrange(rank)
  es_min <- min(d$running_es, na.rm = TRUE)
  es_max <- max(d$running_es, na.rm = TRUE)
  es_range <- max(es_max - es_min, 1e-6)
  d$y_plot <- 0.34 + (d$running_es - es_min) / es_range * 0.58
  d$y_zero <- 0.34 + (0 - es_min) / es_range * 0.58
  d$panel <- pw
  plot_rows[[pw]] <- d

  hit_rows[[pw]] <- d %>%
    filter(hit) %>%
    mutate(y0 = 0.20, y1 = 0.30, panel = pw)

  metric_rows[[pw]] <- rank_metric %>%
    mutate(
      y_metric = 0.03 + (metric_scaled + 1) / 2 * 0.12,
      panel = pw
    )

  rank_bar_rows[[pw]] <- rank_bins %>%
    mutate(
      ymin = 0.165,
      ymax = 0.198,
      panel = pw
    )

  s <- nes_summary %>% filter(as.character(pathway) == pw) %>% slice_head(n = 1)
  label_rows[[pw]] <- data.frame(
    panel = pw,
    x = max(d$rank, na.rm = TRUE) * 0.54,
    y = 0.85,
    label = paste0(
      "NES=", sprintf("%.2f", s$nes),
      "\nFDR=", signif(s$fdr_all_tests, 2)
    ),
    stringsAsFactors = FALSE
  )
}

plot_df <- bind_rows(plot_rows) %>% mutate(panel = factor(panel, levels = pathway_order))
hit_df <- bind_rows(hit_rows) %>% mutate(panel = factor(panel, levels = pathway_order))
metric_df <- bind_rows(metric_rows) %>% mutate(panel = factor(panel, levels = pathway_order))
rank_bar_df <- bind_rows(rank_bar_rows) %>% mutate(panel = factor(panel, levels = pathway_order))
label_df <- bind_rows(label_rows) %>% mutate(panel = factor(panel, levels = pathway_order))

write.table(
  plot_df,
  file.path(table_dir, "figure6_panel_G_gsea_style_NES_curve_plot_data.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE
)

running_col <- "#00C83A"
rank_fill <- "#D9D9D9"
rank_edge <- "#C8C8C8"
hit_col <- "#2A2A2A"
strip_fill <- "#FFFFFF"

p <- ggplot() +
  geom_area(data = metric_df, aes(x = rank, y = y_metric),
            fill = rank_fill, color = rank_edge, linewidth = 0.12) +
  geom_rect(data = rank_bar_df,
            aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = metric_scaled),
            color = NA) +
  scale_fill_gradient2(
    low = "#2B5ABF", mid = "#F7F7F7", high = "#C8322B",
    midpoint = 0, limits = c(-1, 1), guide = "none"
  ) +
  geom_hline(yintercept = 0.205, color = "grey55", linewidth = 0.25) +
  geom_segment(data = hit_df, aes(x = rank, xend = rank, y = y0, yend = y1),
               linewidth = 0.20, alpha = 0.72, color = hit_col) +
  geom_line(data = plot_df, aes(x = rank, y = y_zero),
            color = "grey55", linewidth = 0.25, linetype = "dashed") +
  geom_line(data = plot_df, aes(x = rank, y = y_plot),
            color = running_col, linewidth = 0.95) +
  geom_label(data = label_df, aes(x = x, y = y, label = label),
             size = 2.75, linewidth = 0, fill = alpha("white", 0.88),
             color = "#1F1F1F", lineheight = 0.9) +
  facet_wrap(~ panel, ncol = 2) +
  scale_x_continuous(expand = c(0, 0), labels = label_number(scale_cut = cut_short_scale())) +
  scale_y_continuous(
    limits = c(0, 1),
    breaks = c(0.09, 0.25, 0.63),
    labels = c("rank\nmetric", "hits", "running\nES"),
    expand = c(0, 0)
  ) +
  labs(
    title = "CD8 Hallmark GSEA enrichment",
    subtitle = "Genes ranked by high-vs-low RF acceleration t statistic",
    x = "Ranked CD8 pseudobulk genes",
    y = NULL
  ) +
  theme_classic(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 14, margin = margin(b = 3)),
    plot.subtitle = element_text(size = 9.5, color = "grey30", margin = margin(b = 7)),
    axis.text.y = element_text(size = 8.2, color = "grey20"),
    axis.text.x = element_text(size = 8.5, color = "grey20"),
    axis.ticks.y = element_blank(),
    strip.background = element_rect(fill = strip_fill, color = "grey70", linewidth = 0.25),
    strip.text = element_text(face = "bold", size = 9.3),
    panel.spacing = unit(0.9, "lines"),
    plot.margin = margin(8, 10, 8, 8)
  )

ggsave(file.path(fig_dir, "figure6_panel_G_gsea_style_NES_broad_style_preview.png"),
       p, width = 7.7, height = 5.2, dpi = 360)
ggsave(file.path(fig_dir, "figure6_panel_G_gsea_style_NES_broad_style_preview.pdf"),
       p, width = 7.7, height = 5.2)

message("Wrote NES-based GSEA panel G preview with Broad-style colors.")
