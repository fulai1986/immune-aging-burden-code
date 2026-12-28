#!/usr/bin/env python3
"""Plot composition/state burden residual quadrants stratified by XGBoost IAA."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
IAA = ROOT.parent / "age_prediction_12composition_9state" / "xgboost_acceleration" / "donor_xgboost_immune_age_acceleration.tsv"
RESIDUALS = ROOT / "composition_state_global_residual_quadrants.tsv"
OUT = ROOT / "iaa_stratified_composition_state_residual_quadrants"

iaa = pd.read_csv(IAA, sep="\t")[["donor_id", "immune_age_acceleration", "acceleration_group"]]
res = pd.read_csv(RESIDUALS, sep="\t")[[
    "donor_id", "composition_burden_residual", "state_burden_residual"
]]
assert iaa.donor_id.is_unique and res.donor_id.is_unique
merged = res.merge(iaa, on="donor_id", how="inner", validate="one_to_one")
assert len(merged) == len(iaa) == len(res), "IAA and residual donors do not fully match"
assert merged[["composition_burden_residual", "state_burden_residual", "immune_age_acceleration"]].notna().all().all()

# Existing pipeline labels correspond to the lowest 20%, middle 60%, and highest 20% IAA.
groups = ["High 20%", "Middle 60%", "Low 20%"]
assert set(merged.acceleration_group.unique()) == set(groups)
group_colors = {"High 20%": "#D55E00", "Middle 60%": "#687782", "Low 20%": "#0072B2"}
group_titles = {
    "High 20%": "High IAA (top 20%)",
    "Middle 60%": "Middle IAA (middle 60%)",
    "Low 20%": "Low IAA (bottom 20%)",
}

# Sign convention follows the original four-quadrant analysis; zero is the cut point.
xcol, ycol = "composition_burden_residual", "state_burden_residual"
conditions = [
    (merged[xcol] < 0) & (merged[ycol] >= 0),
    (merged[xcol] >= 0) & (merged[ycol] >= 0),
    (merged[xcol] < 0) & (merged[ycol] < 0),
    (merged[xcol] >= 0) & (merged[ycol] < 0),
]
quadrants = ["State high / Composition low", "Both high", "Both low", "Composition high / State low"]
merged["quadrant"] = np.select(conditions, quadrants, default="Unassigned")
assert (merged.quadrant != "Unassigned").all()

summary = (
    merged.groupby(["acceleration_group", "quadrant"], observed=False)
    .size().rename("n_donors").reset_index()
)
full_index = pd.MultiIndex.from_product([groups, quadrants], names=["acceleration_group", "quadrant"])
summary = summary.set_index(["acceleration_group", "quadrant"]).reindex(full_index, fill_value=0).reset_index()
group_n = merged.groupby("acceleration_group").size().reindex(groups)
summary["group_n"] = summary.acceleration_group.map(group_n)
summary["percent_within_group"] = summary.n_donors / summary.group_n * 100
summary["proportion_within_group"] = summary.n_donors / summary.group_n

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15,
    "axes.labelsize": 17, "axes.labelweight": "bold",
    "axes.titlesize": 18, "axes.titleweight": "bold",
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})

max_abs_x = float(np.nanmax(np.abs(merged[xcol])))
max_abs_y = float(np.nanmax(np.abs(merged[ycol])))
xlim = max_abs_x * 1.06
ylim = max_abs_y * 1.06
# Use identical limits for direct comparison while keeping the zero lines centered.
limit = max(xlim, ylim)
fig, axes = plt.subplots(3, 1, figsize=(9.2, 15.0), sharex=True, sharey=True)
fig.patch.set_facecolor("white")

# Text placement for each quadrant, with enough inner padding to avoid axes lines.
label_specs = [
    (0.025, 0.975, "State high / Composition low", "left", "top"),
    (0.975, 0.975, "Both high", "right", "top"),
    (0.025, 0.025, "Both low", "left", "bottom"),
    (0.975, 0.025, "Composition high / State low", "right", "bottom"),
]

for ax, group in zip(axes, groups):
    sub = merged.loc[merged.acceleration_group.eq(group)]
    ax.set_facecolor("white")
    ax.axhline(0, color="#596873", linewidth=1.45, linestyle=(0, (5, 4)), zorder=1)
    ax.axvline(0, color="#596873", linewidth=1.45, linestyle=(0, (5, 4)), zorder=1)
    ax.scatter(sub[xcol], sub[ycol], s=23 if len(sub) < 300 else 17,
               c=group_colors[group], alpha=0.52 if len(sub) > 300 else 0.62,
               edgecolors="white", linewidths=0.25, rasterized=True, zorder=2)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#E9EDEF", linewidth=0.7, zorder=0)
    ax.set_title(f"{group_titles[group]}   (n = {len(sub)})", color=group_colors[group], pad=12, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#66737C")
    ax.tick_params(width=1.1, length=4, colors="#26343D")
    group_summary = summary[summary.acceleration_group.eq(group)].set_index("quadrant")
    for xloc, yloc, q, ha, va in label_specs:
        row = group_summary.loc[q]
        ax.text(xloc, yloc, f"{int(row.n_donors)} ({row.percent_within_group:.1f}%)",
                transform=ax.transAxes, ha=ha, va=va, fontsize=13.5,
                fontweight="bold", color="#26343D",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="none", alpha=0.82),
                zorder=3)

axes[-1].set_xlabel("Composition burden residual", labelpad=9)
for ax in axes:
    ax.set_ylabel("State burden residual", labelpad=9)
fig.suptitle("Composition and state burden residuals by immune age acceleration", fontsize=20, fontweight="bold", y=0.995, color="#26343D")
fig.subplots_adjust(left=0.17, right=0.98, bottom=0.055, top=0.955, hspace=0.34)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=350, facecolor="white", bbox_inches="tight", pad_inches=0.12)
plt.close(fig)

summary.to_csv(OUT.with_name(OUT.name + "_quadrant_counts.tsv"), sep="\t", index=False, float_format="%.4f")
merged.to_csv(OUT.with_name(OUT.name + "_donors.tsv"), sep="\t", index=False)
print("IAA group donor counts:")
print(group_n.to_string())
print("\nQuadrant counts and within-group percentages:")
print(summary[["acceleration_group", "quadrant", "n_donors", "percent_within_group"]].to_string(index=False, formatters={"percent_within_group": "{:.1f}%".format}))
print(f"\nFigure: {OUT}.png")
