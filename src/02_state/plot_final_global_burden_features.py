#!/usr/bin/env python3
"""Publication figure: feature inventory for the revised global burden."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFINITIONS = ROOT / "feature_definitions_and_scaling.tsv"
OUT = ROOT / "final_global_burden_feature_map"

df = pd.read_csv(DEFINITIONS, sep="\t").set_index("feature")
assert len(df) == 21 and (df.layer == "composition").sum() == 12 and (df.layer == "state").sum() == 9

# Labels describe the selected measured features. Their age-effect directions
# remain in feature_definitions_and_scaling.tsv for the numerical calculation.
columns = [
    ("Lineage / PBMCs", "composition", "#4B82AD", [
        ("L1_CD4", "CD4+ T cells"),
        ("L1_CD8", "CD8+ T cells"),
        ("L1_NK", "NK cells"),
        ("L1_B", "B lineage"),
        ("L1_Monocyte", "Monocytes"),
    ]),
    ("Subtype / parent lineage", "composition", "#4B82AD", [
        ("L2_CD4 Naive", "CD4 Naive / CD4+ T"),
        ("L2_CD4 CTL", "CD4 CTL / CD4+ T"),
        ("L2_Treg", "Treg / CD4+ T"),
        ("L2_CD8 Naive", "CD8 Naive / CD8+ T"),
        ("L2_NK", "NK main / NK"),
        ("L2_B memory", "B memory / B lineage"),
        ("L2_CD16 Mono", "CD16+ / monocytes"),
    ]),
    ("Subtype × state module", "state", "#C65C66", [
        ("state__CD4_Naive__naive_lymphoid_quiescence", "CD4 Naive · Naive-state loss"),
        ("state__CD4_TCM__naive_lymphoid_quiescence", "CD4 TCM · Naive-state loss"),
        ("state__Treg__exhaustion_checkpoint", "Treg · Checkpoint"),
        ("state__CD8_Naive__senescence_SASP_like", "CD8 Naive · SASP-like"),
        ("state__CD8_TEM__naive_lymphoid_quiescence", "CD8 TEM · Naive-state loss"),
        ("state__CD8_TEM__cytotoxicity", "CD8 TEM · Cytotoxicity"),
        ("state__CD8_TEM__cell_cycle_proliferation", "CD8 TEM · Cell cycle"),
        ("state__CD8_TEM__exhaustion_checkpoint", "CD8 TEM · Checkpoint"),
        ("state__NK__cell_cycle_proliferation", "NK · Cell cycle"),
    ]),
]

assert {f for _, _, _, entries in columns for f, _ in entries} == set(df.index)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

fig, ax = plt.subplots(figsize=(14.5, 7.8))
ax.set_xlim(0, 14.5)
ax.set_ylim(0, 7.8)
ax.axis("off")
ink = "#24313D"

def box(x, y, w, h, face, edge="none", radius=0.12, lw=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw,
    ))

# Two layer headers span the full width of their feature columns.
box(0.30, 7.07, 8.85, 0.55, "#E7F0F7", radius=0.13)
box(9.30, 7.07, 4.90, 0.55, "#F8E9EB", radius=0.13)
ax.text(4.73, 7.34, "Composition burden  ·  12 features", ha="center", va="center",
        fontsize=18, fontweight="bold", color="#356D99")
ax.text(11.75, 7.34, "State burden  ·  9 features", ha="center", va="center",
        fontsize=18, fontweight="bold", color="#B74E5A")

specs = [(0.30, 4.33), (4.82, 4.33), (9.30, 4.90)]
row_top, row_h, row_gap = 6.04, 0.47, 0.10
for (title, layer, color, entries), (x, w) in zip(columns, specs):
    ax.text(x + 0.08, 6.78, title, va="center", ha="left", fontsize=14.5,
            fontweight="bold", color=ink)
    ax.plot([x + 0.08, x + w - 0.08], [6.60, 6.60], lw=2.1, color=color, alpha=0.72)
    for i, (feature, label) in enumerate(entries):
        y = row_top - i * (row_h + row_gap)
        assert df.loc[feature, "layer"] == layer
        box(x, y, w, row_h, "#F1F6FA" if layer == "composition" else "#FCF3F4",
            radius=0.07)
        box(x, y, 0.07, row_h, color, radius=0.01)
        ax.text(x + 0.20, y + row_h / 2, label, ha="left", va="center",
                fontsize=12.5, fontweight="bold", color=ink)

# The numerical rule gives each available feature equal weight. The two
# component means are displayed for interpretation, not averaged 50:50.
box(0.70, 0.23, 13.10, 0.68, "#E8F0EA", edge="#9ABAA4", radius=0.15, lw=1.4)
ax.text(7.25, 0.57, "Final global burden = mean of direction-aligned z scores",
        ha="center", va="center", fontsize=17, fontweight="bold", color="#2E6546")

fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.08)
print(OUT)
