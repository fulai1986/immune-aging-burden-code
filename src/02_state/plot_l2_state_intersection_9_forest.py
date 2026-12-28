#!/usr/bin/env python3
"""Forest plot for the nine age-associated, stability-selected L2 states."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
age = pd.read_csv(ROOT / "l2_age_associations.tsv", sep="\t").set_index("candidate_id")
selected = pd.read_csv(ROOT / "l2_state_stability_age_intersection_9.tsv", sep="\t")
order = [
    ("CD4_Naive__naive_lymphoid_quiescence", "Naive", "Naive-state loss"),
    ("CD4_TCM__naive_lymphoid_quiescence", "TCM", "Naive-state loss"),
    ("Treg__exhaustion_checkpoint", "Treg", "Exhaustion/checkpoint"),
    ("CD8_Naive__senescence_SASP_like", "Naive", "SASP-like"),
    ("CD8_TEM__cytotoxicity", "TEM", "Cytotoxicity"),
    ("CD8_TEM__naive_lymphoid_quiescence", "TEM", "Naive-state loss"),
    ("CD8_TEM__cell_cycle_proliferation", "TEM", "Cell cycle"),
    ("CD8_TEM__exhaustion_checkpoint", "TEM", "Exhaustion/checkpoint"),
    ("NK__cell_cycle_proliferation", "NK", "Cell cycle"),
]
assert len(selected) == len(order) == 9
assert set(selected.candidate_id) == {row[0] for row in order}

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig = plt.figure(figsize=(11.2, 8.0), facecolor="white")
ax = fig.add_axes([0.015, 0.09, 0.97, 0.73])
ax.set_xlim(0, 86)
ax.set_ylim(-0.75, 12.25)
ax.axis("off")

ink = "#26333e"
blue = "#277ba8"
orange = "#c9692e"
grid = "#e1e6ea"

# Selection summary follows the supplied reference; the forest plot retains
# the nine intersection features and does not repeat numeric effects in text.
summary = [
    (0.015, 0.325, "Significant age associations", "11", "#eaf3f9", "#5888ae"),
    (0.385, 0.295, "Stable feature selection", "20", "#fcf2df", "#c48737"),
    (0.745, 0.240, "Retained features", "9", "#eaf3eb", "#347d48"),
]
for x, width, label, count, bg, fg in summary:
    fig.add_artist(FancyBboxPatch((x, 0.855), width, 0.115,
                 boxstyle="round,pad=0.004,rounding_size=0.009",
                 transform=fig.transFigure, facecolor=bg, edgecolor="none"))
    fig.text(x + width / 2, 0.927, label, ha="center", va="center",
             fontsize=14.5, fontweight="bold", color=fg)
    fig.text(x + width / 2, 0.880, count, ha="center", va="center",
             fontsize=22, fontweight="bold", color=fg)
fig.text(0.362, 0.910, "∩", ha="center", va="center", fontsize=26, color=ink)
fig.text(0.712, 0.910, "=", ha="center", va="center", fontsize=29, color=ink)
groups = [
    ("CD4+ T", 11, "#edf3f8", "#4d7da1"),
    ("CD8+ T", 7, "#f9eeef", "#c66a75"),
    ("NK", 1, "#ebf3ed", "#549b69"),
]
ys = [10, 9, 8, 6, 5, 4, 3, 2, 0]
mapx = lambda v: 41.0 + (v + 0.025) / 0.095 * 21.0

for title, y, bg, fg in groups:
    ax.add_patch(Rectangle((0, y - 0.45), 86, 0.9, facecolor=bg, edgecolor="none", zorder=0))
    ax.text(0.8, y, title, ha="left", va="center", fontsize=15.5, fontweight="bold", color=fg)

for i, y in enumerate(ys):
    if i % 2:
        ax.add_patch(Rectangle((0, y - 0.49), 86, 0.98, facecolor="#f7f8f9", edgecolor="none", zorder=0))

for tick in [-0.02, 0, 0.02, 0.04, 0.06]:
    x = mapx(tick)
    ax.plot([x, x], [-0.45, 11.45], color="#7b858e" if tick == 0 else grid,
            linewidth=1.35 if tick == 0 else 0.75, linestyle="--" if tick == 0 else "-", zorder=1)

ax.text(0.8, 11.88, "Cell subtype", fontsize=14.7, fontweight="bold", color=ink, va="center")
ax.text(15, 11.88, "Gene set", fontsize=14.7, fontweight="bold", color=ink, va="center")
ax.text((mapx(-0.02) + mapx(0.06)) / 2, 11.88, "Age effect (95% CI)",
        fontsize=14.7, fontweight="bold", color=ink, va="center", ha="center")
ax.text(69, 11.88, "FDR", fontsize=14.7, fontweight="bold", color=ink, va="center", ha="center")
ax.text(81, 11.88, "N", fontsize=14.7, fontweight="bold", color=ink, va="center", ha="center")
ax.plot([0, 86], [11.48, 11.48], color="#cdd5dc", linewidth=0.9)

def fdr_label(p):
    return f"{p:.1e}" if p < 0.001 else f"{p:.3f}"

def signed(v):
    return f"{v:+.3f}".replace("-", "−")

for (key, subtype, module), y in zip(order, ys):
    row = age.loc[key]
    beta = float(row.age_beta_per_decade)
    lo = float(row.age_ci_low)
    hi = float(row.age_ci_high)
    color = orange if beta >= 0 else blue
    ax.text(0.8, y, subtype, fontsize=14, fontweight="bold", color=ink, va="center")
    ax.text(15, y, module, fontsize=14, fontweight="bold", color=ink, va="center")
    ax.plot([mapx(lo), mapx(hi)], [y, y], color=color, linewidth=2.4, solid_capstyle="round", zorder=3)
    for bound in [lo, hi]:
        ax.plot([mapx(bound), mapx(bound)], [y - 0.12, y + 0.12], color=color, linewidth=2.0, zorder=3)
    ax.scatter([mapx(beta)], [y], s=105, color=color, edgecolors="white", linewidths=1.1, zorder=4)
    ax.text(69, y, fdr_label(float(row.age_fdr)), fontsize=13.7, fontweight="bold", color=ink, ha="center", va="center")
    ax.text(81, y, str(int(row.n_donors)), fontsize=13.7, fontweight="bold", color=ink, ha="center", va="center")

ax.plot([mapx(-0.02), mapx(0.06)], [-0.43, -0.43], color="#7b858e", linewidth=1.1)
for tick in [-0.02, 0, 0.02, 0.04, 0.06]:
    x = mapx(tick)
    ax.plot([x, x], [-0.43, -0.54], color="#7b858e", linewidth=1.0)
    ax.text(x, -0.75, f"{tick:.2f}".replace("-", "−"), ha="center", va="top", fontsize=11.5, fontweight="bold", color=ink)
fig.text(0.015 + 0.97 * (mapx(-0.02) + mapx(0.06)) / 172, 0.025,
         "Adjusted age effect (z score per 10 years)", ha="center", fontsize=14.2, fontweight="bold", color=ink)

for ext in ["png", "pdf"]:
    fig.savefig(ROOT / f"l2_state_intersection_9_forest_without_effect_text.{ext}", dpi=300, facecolor="white")
plt.close(fig)
