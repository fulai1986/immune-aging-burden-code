#!/usr/bin/env python3
"""Reference-panel-C style lollipop display of 200-repeat L2 stability results."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "l2_state_stability_intersection.tsv"
data = pd.read_csv(SOURCE, sep="\t")
assert len(data) == 53
data["min_selection_frequency"] = data[[
    "subsample_selection_frequency", "bootstrap_selection_frequency"
]].min(axis=1)
data = data.sort_values(
    ["stable_0p9", "min_selection_frequency"],
    ascending=[False, False],
).reset_index(drop=True)

module = {
    "naive_lymphoid_quiescence": "naive-state loss",
    "cytotoxicity": "cytotoxicity",
    "cell_cycle_proliferation": "cell cycle",
    "senescence_SASP_like": "SASP-like",
    "exhaustion_checkpoint": "checkpoint",
    "mitochondrial_OXPHOS": "OXPHOS",
    "B_aging_CD5_like": "B aging",
    "antigen_presentation_MHCII": "MHC II",
    "NLRP3_inflammasome": "NLRP3",
    "interferon_response": "interferon",
    "tnf_nfkb_inflammation": "TNF/NF-κB",
}
data["label"] = data.apply(
    lambda r: f"{r.subtype} {module.get(r.module_id, r.module_id)}",
    axis=1,
)
data["plot_row"] = np.arange(len(data))
data.to_csv(ROOT / "l2_state_stability_200_panelC_plot_data.tsv", sep="\t", index=False)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "axes.labelcolor": "#202830",
    "text.color": "#202830",
})
fig, ax = plt.subplots(figsize=(11.9, 17.5))
fig.subplots_adjust(left=0.405, right=0.975, top=0.985, bottom=0.105)

for r in data.itertuples():
    y = r.plot_row
    if r.stable_0p9:
        ax.axhspan(y - 0.43, y + 0.43, color="#FFF3D7", lw=0, zorder=0)
    ax.hlines(y, 0, 1.02, color="#E9EAEB", lw=0.75, zorder=1)
    ax.plot([r.subsample_selection_frequency, r.bootstrap_selection_frequency],
            [y, y], color="#AEB4B9", lw=1.25, zorder=2)

for col, offset, bright, pale in [
    ("subsample_selection_frequency", -0.085, "#0072B2", "#A6CEE3"),
    ("bootstrap_selection_frequency", +0.085, "#D55E00", "#F2C39B"),
]:
    values = data[col].to_numpy()
    high = values >= 0.90
    y = data.plot_row.to_numpy() + offset
    ax.scatter(values[~high], y[~high], s=39, color=pale,
               edgecolors="white", linewidths=0.35, zorder=3)
    ax.scatter(values[high], y[high], s=57, color=bright,
               edgecolors="white", linewidths=0.35, zorder=4)

ax.axvline(0.90, color="#414950", lw=1.5, ls=(0, (4, 4)), zorder=2)
ax.set_xlim(-0.02, 1.04)
ax.set_ylim(len(data) - 0.5, -0.5)
ax.set_yticks(data.plot_row, data.label)
ax.tick_params(axis="y", length=0, pad=9, labelsize=11.4)
for tick, stable in zip(ax.get_yticklabels(), data.stable_0p9):
    tick.set_fontweight("bold" if stable else "normal")
    tick.set_color("#172A38" if stable else "#656B70")
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
ax.tick_params(axis="x", labelsize=12, width=1.0, length=5)
ax.set_xlabel("Selection frequency", fontsize=14, fontweight="bold", labelpad=10)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#626B72")

handles = [
    Line2D([], [], marker="o", linestyle="none", markersize=8,
           markerfacecolor="#0072B2", markeredgecolor="none", label="80% subsampling"),
    Line2D([], [], marker="o", linestyle="none", markersize=8,
           markerfacecolor="#D55E00", markeredgecolor="none", label="Bootstrap"),
]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.69, 0.018),
           ncol=2, frameon=False, fontsize=12.5, handletextpad=0.55, columnspacing=2.0)

fig.savefig(ROOT / "l2_state_stability_200_panelC.png", dpi=300)
fig.savefig(ROOT / "l2_state_stability_200_panelC.pdf")
plt.close(fig)
print("Wrote reference-C-style figure for all 53 features.")
