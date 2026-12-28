#!/usr/bin/env python3
"""Plot all predefined L2 subtype-by-state age effects from the actual results."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "l2_age_effect_bubble_matrix"
df = pd.read_csv(ROOT / "l2_age_associations.tsv", sep="\t")
assert len(df) == 72 and (df.status == "tested").sum() == 53

groups = [
    ("CD4+ T", "#5785AB", ["CD4 Naive", "CD4 TCM", "CD4 TEM", "CD4 CTL", "CD4 Proliferating", "Treg"]),
    ("CD8+ T", "#D86F78", ["CD8 Naive", "CD8 TCM", "CD8 TEM", "CD8 Proliferating"]),
    ("NK", "#5C9B68", ["NK", "NK_CD56bright", "NK Proliferating"]),
    ("B lineage", "#A476A5", ["B naive", "B intermediate", "B memory", "Plasmablast"]),
    ("Monocytes", "#E9A34A", ["CD14 Mono", "CD16 Mono"]),
]
subtypes = [s for _, _, members in groups for s in members]
assert len(subtypes) == 19 and set(subtypes) == set(df.subtype)
labels = {
    "CD4 Naive": "Naive", "CD4 TCM": "TCM", "CD4 TEM": "TEM", "CD4 CTL": "CTL",
    "CD4 Proliferating": "Prolif.", "Treg": "Treg", "CD8 Naive": "Naive",
    "CD8 TCM": "TCM", "CD8 TEM": "TEM", "CD8 Proliferating": "Prolif.",
    "NK": "NK", "NK_CD56bright": "CD56bright", "NK Proliferating": "Prolif.",
    "B naive": "Naive", "B intermediate": "Intermediate", "B memory": "Memory",
    "Plasmablast": "Plasmablast", "CD14 Mono": "CD14+", "CD16 Mono": "CD16+",
}
modules = [
    ("naive_lymphoid_quiescence", "Naive-associated state loss"),
    ("cytotoxicity", "Cytotoxicity"),
    ("cell_cycle_proliferation", "Cell cycle"),
    ("senescence_SASP_like", "SASP-like"),
    ("exhaustion_checkpoint", "Checkpoint/exhaustion-like"),
    ("mitochondrial_OXPHOS", "OXPHOS"),
    ("B_aging_CD5_like", "B aging-like"),
    ("antigen_presentation_MHCII", "MHC II"),
    ("interferon_response", "Interferon response"),
    ("tnf_nfkb_inflammation", "TNF/NF-κB"),
    ("NLRP3_inflammasome", "NLRP3 inflammasome"),
]
module_index = {k: i for i, (k, _) in enumerate(modules)}
subtype_index = {k: i for i, k in enumerate(subtypes)}
assert set(df.module_id) == set(module_index)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "pdf.fonttype": 42,
    "text.color": "#26333D", "axes.labelcolor": "#26333D",
})
fig, ax = plt.subplots(figsize=(17.4, 9.7), facecolor="white")
fig.subplots_adjust(left=.235, right=.825, top=.83, bottom=.25)
ax.set_xlim(-.5, len(subtypes)-.5)
ax.set_ylim(len(modules)-.5, -.9)

# Soft group bands and prominent lineage headers.
start = 0
for group_name, group_color, members in groups:
    count = len(members)
    ax.add_patch(Rectangle((start-.5, -.5), count, len(modules),
                           facecolor=group_color, alpha=.065, edgecolor="none", zorder=0))
    ax.plot([start-.42, start+count-.58], [-.68, -.68], color=group_color,
            linewidth=7.5, solid_capstyle="round", clip_on=False)
    ax.text(start+(count-1)/2, -.94, group_name, ha="center", va="bottom",
            fontsize=20, fontweight="bold", color=group_color, clip_on=False)
    start += count

for y in range(len(modules)):
    ax.axhline(y, color="#E2E8EB", linewidth=.9, zorder=.5)
for boundary in (6, 10, 13, 17):
    ax.axvline(boundary-.5, color="white", linewidth=4, zorder=1)

cmap = plt.get_cmap("RdBu_r")
norm = TwoSlopeNorm(vmin=-.05, vcenter=0, vmax=.05)

def bubble_size(fdr):
    return 85 + 155 * max(-np.log10(fdr), 0)**1.15

for row in df.itertuples():
    x, y = subtype_index[row.subtype], module_index[row.module_id]
    if row.status != "tested":
        continue  # No eligible age-effect estimate; a blank cell is intentional.
    if pd.notna(row.age_fdr) and row.age_fdr < .05:
        ax.scatter(x, y, s=bubble_size(row.age_fdr), c=[row.age_beta_per_decade],
                   cmap=cmap, norm=norm, edgecolors="#34434D", linewidths=1.25,
                   zorder=3, clip_on=False)
    else:
        ax.scatter(x, y, s=105, facecolors="none", edgecolors="#B9C3C9",
                   linewidths=1.35, zorder=2)

ax.set_xticks(range(len(subtypes)), [labels[s] for s in subtypes], rotation=55,
              ha="right", rotation_mode="anchor", fontsize=15, fontweight="bold")
ax.set_yticks(range(len(modules)), [label for _, label in modules],
              fontsize=17, fontweight="bold")
ax.tick_params(axis="x", length=0, pad=12)
ax.tick_params(axis="y", length=0, pad=13)
for spine in ax.spines.values():
    spine.set_visible(False)

# The legend is adjacent to the matrix; no explanatory footnote below the figure.
cax = fig.add_axes([.865, .44, .028, .35])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cb = fig.colorbar(sm, cax=cax, ticks=[-.05, -.025, 0, .025, .05])
cb.ax.tick_params(labelsize=15, length=0)
cb.outline.set_visible(False)
fig.text(.85, .82, "Age effect (β)", fontsize=17, fontweight="bold")
fig.text(.85, .33, "−log₁₀(FDR)", fontsize=17, fontweight="bold")
for y, level in zip((.265, .205, .145, .085), (1.3, 2, 3, 4)):
    ax_legend = fig.add_axes([.855, y-.025, .05, .05])
    ax_legend.scatter(.5, .5, s=bubble_size(10**(-level)),
                      facecolor="#E5E9EC", edgecolor="#34434D", linewidth=1.2)
    ax_legend.set_xlim(0, 1)
    ax_legend.set_ylim(0, 1)
    ax_legend.axis("off")
    fig.text(.918, y, f"{level:g}", fontsize=16, va="center")

for extension in ("png", "pdf"):
    fig.savefig(OUT.with_suffix("." + extension), dpi=300,
                bbox_inches="tight", pad_inches=.13, facecolor="white")
plt.close(fig)
print(OUT.with_suffix(".png"))
