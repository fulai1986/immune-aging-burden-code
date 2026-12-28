library(data.table)
library(ggplot2)

root <- '__WORK__/onek'
d <- fread('__WORK__/project/onek1k_vte_data/immune_aging/donor_metadata.tsv')
groups <- c('young', 'middle', 'young-old', 'old', 'oldest-old')
labels <- c('19-39', '40-59', '60-74', '75-84', '85-97')
counts <- d[, .(n = .N), by = age_group]
counts[, age_group := factor(age_group, levels = groups, labels = labels)]
setorder(counts, age_group)
counts[, percent := 100 * n / sum(n)]
counts[, label := sprintf('%d (%.1f%%)', n, percent)]
stopifnot(sum(counts$n) == 981L)
fwrite(counts, file.path(root, 'oneK1K_age_group_counts.tsv'), sep = '\t')

p <- ggplot(counts, aes(age_group, n, fill = age_group)) +
  geom_col(width = 0.68) +
  geom_text(aes(label = label), vjust = -0.65, size = 5.2, fontface = 'bold') +
  scale_y_continuous(limits = c(0, 460), breaks = seq(0, 400, 100), expand = c(0, 0)) +
  scale_fill_manual(values = c('19-39' = '#4E79A7', '40-59' = '#59A14F',
                               '60-74' = '#F28E2B', '75-84' = '#B07AA1',
                               '85-97' = '#E15759'), guide = 'none') +
  labs(x = 'Age group (years)', y = 'Number of donors') +
  theme_classic(base_size = 17) +
  theme(axis.title = element_text(size = 18, face = 'bold'),
        axis.text = element_text(size = 16, face = 'bold', color = 'black'),
        axis.line = element_line(linewidth = 0.8),
        axis.ticks = element_line(linewidth = 0.8),
        plot.margin = margin(12, 16, 10, 12))

ggsave(file.path(root, 'oneK1K_age_group_distribution.pdf'), p,
       width = 8.2, height = 5.3, units = 'in', device = 'pdf')
ggsave(file.path(root, 'oneK1K_age_group_distribution.png'), p,
       width = 8.2, height = 5.3, units = 'in', dpi = 300)
