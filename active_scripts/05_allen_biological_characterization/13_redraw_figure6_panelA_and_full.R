#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ggplot2)
  library(grid)
  library(png)
})

root <- Sys.getenv("AGING_PROJECT_DIR", unset = getwd())
out_dir <- file.path(root, "external_rf_highlow_pathway")
fig_dir <- file.path(out_dir, "figures")
manuscript_fig_dir <- file.path(root, "manuscript", "figures")

dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(manuscript_fig_dir, recursive = TRUE, showWarnings = FALSE)

save_plot <- function(p, filename, w, h) {
  ggsave(file.path(fig_dir, paste0(filename, ".png")), p, width = w, height = h, dpi = 360, bg = "white")
  ggsave(file.path(fig_dir, paste0(filename, ".pdf")), p, width = w, height = h, bg = "white")
}

png_grob <- function(path) rasterGrob(readPNG(path), interpolate = TRUE)

draw_panel_label <- function(label, x = 0.01, y = 0.99, size = 24) {
  grid.text(label, x = unit(x, "npc"), y = unit(y, "npc"),
            just = c("left", "top"), gp = gpar(fontface = "bold", fontsize = size))
}

box_df <- data.frame(
  id = c("model", "features", "accel", "groups", "trace", "hallmark"),
  x = c(0.12, 0.31, 0.50, 0.69, 0.56, 0.82),
  y = c(0.58, 0.58, 0.58, 0.58, 0.20, 0.20),
  label = c(
    "OneK1K-trained RF\nimmune-age model",
    "Allen 11-feature\nburden matrix",
    "Residualized RF\nimmune-age acceleration",
    "Top/bottom 20%\nAllen donors",
    "Burden-feature traceability\nRF-input features",
    "Hallmark pathway readout\nnot RF model inputs"
  ),
  fill = c("#EAF3FF", "#FFF4DF", "#F2EAFE", "#FFF0EC", "#EAF3FF", "#F0F7F2"),
  border = c("#255AA8", "#C87812", "#6B4FA3", "#D04A1F", "#255AA8", "#2E7D32")
)

edge_df <- data.frame(
  x = c(0.205, 0.395, 0.585, 0.69, 0.69),
  y = c(0.58, 0.58, 0.58, 0.48, 0.48),
  xend = c(0.255, 0.445, 0.635, 0.58, 0.80),
  yend = c(0.58, 0.58, 0.58, 0.29, 0.29)
)

pA <- ggplot() +
  annotate(
    "text", x = 0.035, y = 0.91,
    label = "Allen biological characterization of RF-defined immune-age acceleration",
    hjust = 0, fontface = "bold", size = 5.3
  ) +
  annotate(
    "text", x = 0.035, y = 0.82,
    label = "High and low groups were defined only from transferred RF acceleration; Hallmark pathways were not RF model inputs.",
    hjust = 0, color = "grey30", size = 3.55
  ) +
  geom_segment(
    data = edge_df,
    aes(x = x, y = y, xend = xend, yend = yend),
    arrow = arrow(length = unit(0.15, "inches"), type = "closed"),
    linewidth = 0.72, color = "#333333", lineend = "round"
  ) +
  geom_label(
    data = box_df,
    aes(x = x, y = y, label = label, fill = fill, color = border),
    size = 3.85, fontface = "bold", lineheight = 0.92,
    linewidth = 0.75, label.r = unit(0.12, "lines"),
    label.padding = unit(0.38, "lines"),
    show.legend = FALSE
  ) +
  annotate(
    "segment", x = 0.69, xend = 0.69, y = 0.50, yend = 0.39,
    color = "#333333", linewidth = 0.72
  ) +
  scale_fill_identity() +
  scale_color_identity() +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
  theme_void() +
  theme(
    plot.margin = margin(5, 8, 5, 8),
    plot.background = element_rect(fill = "white", color = NA),
    panel.background = element_rect(fill = "white", color = NA)
  )

save_plot(pA, "figure6_panel_A_workflow_revised", 15.8, 2.15)

paths <- list(
  A = file.path(fig_dir, "figure6_panel_A_workflow_revised.png"),
  B = file.path(fig_dir, "figure5_panel_rf_acceleration_distribution.png"),
  C = file.path(fig_dir, "allen_high_low_rf_acceleration_final11_feature_effects.png"),
  D = file.path(fig_dir, "figure5_panel_D_hallmark_available_lineage_heatmap_v2.png"),
  E = file.path(fig_dir, "figure5_panel_E_cd8_split_donor_heatmap_v2.png"),
  F = file.path(fig_dir, "figure5_panel_continuous_cd8_hallmark_association.png"),
  G = file.path(fig_dir, "figure6_panel_G_gsea_style_NES_broad_style_preview.png")
)

missing <- names(paths)[!file.exists(unlist(paths))]
if (length(missing) > 0) {
  stop("Missing panel files: ", paste(missing, collapse = ", "))
}

draw_img <- function(path, label) {
  grid.draw(png_grob(path))
  draw_panel_label(label)
}

draw_full <- function() {
  grid.newpage()
  pushViewport(viewport(layout = grid.layout(
    nrow = 4, ncol = 6,
    heights = unit(c(0.17, 0.24, 0.32, 0.27), "npc"),
    widths = unit(rep(1, 6), "null")
  )))
  pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 1:6)); draw_img(paths$A, "A"); popViewport()
  pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 1:3)); draw_img(paths$B, "B"); popViewport()
  pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 4:6)); draw_img(paths$C, "C"); popViewport()
  pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 1:3)); draw_img(paths$D, "D"); popViewport()
  pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 4:6)); draw_img(paths$E, "E"); popViewport()
  pushViewport(viewport(layout.pos.row = 4, layout.pos.col = 1:3)); draw_img(paths$F, "F"); popViewport()
  pushViewport(viewport(layout.pos.row = 4, layout.pos.col = 4:6)); draw_img(paths$G, "G"); popViewport()
  popViewport()
}

png(file.path(fig_dir, "figure6_external_biological_characterization_revised.png"),
    width = 17, height = 14.2, units = "in", res = 260)
draw_full()
dev.off()

pdf(file.path(fig_dir, "figure6_external_biological_characterization_revised.pdf"),
    width = 17, height = 14.2)
draw_full()
dev.off()

file.copy(file.path(fig_dir, "figure6_panel_A_workflow_revised.png"),
          file.path(manuscript_fig_dir, "Figure_6A_panel_revised.png"),
          overwrite = TRUE)
file.copy(file.path(fig_dir, "figure6_panel_A_workflow_revised.pdf"),
          file.path(manuscript_fig_dir, "Figure_6A_panel_revised.pdf"),
          overwrite = TRUE)
file.copy(file.path(fig_dir, "figure6_external_biological_characterization_revised.png"),
          file.path(manuscript_fig_dir, "Figure_6_revised.png"),
          overwrite = TRUE)
file.copy(file.path(fig_dir, "figure6_external_biological_characterization_revised.pdf"),
          file.path(manuscript_fig_dir, "Figure_6_revised.pdf"),
          overwrite = TRUE)

message("Wrote revised Figure 6A and Figure 6 preview.")
