#!/usr/bin/env python3
"""Plot the 200-repetition L2 state-feature stability selection."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = pd.read_csv(ROOT / "l2_state_stability_intersection.tsv", sep="\t")
assert len(DATA) == 53
COLORS = {
    "subsample_selection_frequency": "#0072B2",
    "bootstrap_selection_frequency": "#D55E00",
    "combined_positive_frequency": "#009E73",
}
OFFSETS = {
    "subsample_selection_frequency": -0.21,
    "bootstrap_selection_frequency": 0,
    "combined_positive_frequency": 0.21,
}
MARKERS = {
    "subsample_selection_frequency": "o",
    "bootstrap_selection_frequency": "s",
    "combined_positive_frequency": "D",
}
NAMES = {
    "naive_lymphoid_quiescence": "Naive-state loss",
    "cell_cycle_proliferation": "Cell cycle",
    "senescence_SASP_like": "SASP-like",
    "exhaustion_checkpoint": "Checkpoint",
    "mitochondrial_OXPHOS": "OXPHOS",
    "cytotoxicity": "Cytotoxicity",
    "B_aging_CD5_like": "B aging (CD5-like)",
    "antigen_presentation_MHCII": "MHC II",
    "NLRP3_inflammasome": "NLRP3",
    "interferon_response": "Interferon",
    "tnf_nfkb_inflammation": "TNF/NF-κB",
}


def feature_label(row):
    subtype = row.subtype.replace("CD4 ", "CD4 ").replace("CD8 ", "CD8 ")
    return f"{subtype} · {NAMES.get(row.module_id, row.module_id)}"


def draw(ax, df, fontsize, point_size, annotate_selection=False):
    rows = df.reset_index(drop=True)
    yy = np.arange(len(rows))
    for y, row in enumerate(rows.itertuples()):
        if row.selected_final:
            ax.axhspan(y - 0.47, y + 0.47, color="#E9F2F7", zorder=0)
        ax.hlines(y, 0, 1, color="#E8EDF1", linewidth=0.65, zorder=0)
        for key, color in COLORS.items():
            ax.scatter(getattr(row, key), y + OFFSETS[key], s=point_size,
                       color=color, marker=MARKERS[key], edgecolor="white",
                       linewidth=0.55, zorder=3)
    ax.axvline(0.9, color="#3E4650", linestyle="--", linewidth=1.5, zorder=1)
    ax.set_xlim(-0.015, 1.04)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(yy, [feature_label(row) for row in rows.itertuples()])
    ax.tick_params(axis="y", length=0, pad=8, labelsize=fontsize)
    ax.tick_params(axis="x", length=4, labelsize=fontsize)
    for tick, selected in zip(ax.get_yticklabels(), rows.selected_final):
        tick.set_fontweight("bold" if selected else "normal")
        tick.set_color("#192B3A" if selected else "#5C6670")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "0.90", "1.00"])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#6C7580")
    if annotate_selection:
        ax.text(0.9, 1.015, "0.90", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=fontsize - 1,
                fontweight="bold", color="#3E4650")


plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "axes.labelcolor": "#192B3A", "text.color": "#192B3A",
    "xtick.color": "#192B3A", "ytick.color": "#192B3A", "savefig.facecolor": "white",
})
handles = [
    Line2D([0], [0], color=v, marker=MARKERS[k], linestyle="none", markersize=8,
           label=lab)
    for (k, v), lab in zip(COLORS.items(), ["80% subsampling", "Bootstrap", "Positive coefficient"])
]

# Main manuscript panel: all nine FDR-positive age candidates, including the one that fails stability.
main = DATA[DATA.passes_positive_fdr].sort_values(
    ["selected_final", "combined_positive_frequency"], ascending=[False, False]
)
fig, ax = plt.subplots(figsize=(10.8, 6.2))
fig.subplots_adjust(left=0.39, right=0.98, top=0.83, bottom=0.17)
draw(ax, main, fontsize=13.5, point_size=85, annotate_selection=True)
ax.set_xlabel("Selection frequency", fontsize=15.5, fontweight="bold", labelpad=12)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.98),
           ncol=3, frameon=False, fontsize=12.5, columnspacing=1.7,
           handletextpad=0.55)
fig.text(0.39, 0.87, "Bold: positive age effect, FDR < 0.05; all frequencies ≥ 0.90",
         fontsize=12.5, color="#314150")
fig.savefig(ROOT / "l2_state_stability_200_main.png", dpi=300)
fig.savefig(ROOT / "l2_state_stability_200_main.pdf")
plt.close(fig)

# Complete audit panel: all 53 eligible candidates.
all_rows = DATA.sort_values(["lineage", "subtype", "module_id"])
half = int(np.ceil(len(all_rows) / 2))
fig, axes = plt.subplots(1, 2, figsize=(19.2, 15.2))
fig.subplots_adjust(left=0.18, right=0.985, top=0.92, bottom=0.075, wspace=0.53)
for ax, block in zip(axes, [all_rows.iloc[:half], all_rows.iloc[half:]]):
    draw(ax, block, fontsize=10.1, point_size=33)
    ax.set_xlabel("Selection frequency", fontsize=12, fontweight="bold", labelpad=8)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.985),
           ncol=3, frameon=False, fontsize=12.5, columnspacing=1.8)
fig.text(0.5, 0.942, "Highlighted rows: final age-effect and stability intersection · dashed line: 0.90",
         ha="center", fontsize=12)
fig.savefig(ROOT / "l2_state_stability_200_all53.png", dpi=300)
fig.savefig(ROOT / "l2_state_stability_200_all53.pdf")
plt.close(fig)
print("Wrote main and all-53 stability panels (PNG/PDF).")
