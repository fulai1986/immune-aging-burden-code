#!/usr/bin/env python3
"""Plot age-corrected XGBoost immune-age acceleration from out-of-fold predictions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path(__file__).parent / "age_prediction_12composition_9state"
SOURCE = BASE / "xgboost_oof_predictions.tsv"
OUT = BASE / "xgboost_acceleration"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(SOURCE, sep="\t")
df = df.loc[df["split_type"].eq("age_sex_stratified")].copy()
assert df["donor_id"].is_unique
assert df[["age", "predicted_age"]].notna().all().all()

# Match the original manuscript's definition: residuals of predicted age ~ age.
x = np.column_stack([np.ones(len(df)), df["age"].to_numpy(float)])
beta, *_ = np.linalg.lstsq(x, df["predicted_age"].to_numpy(float), rcond=None)
df["expected_predicted_age"] = x @ beta
df["immune_age_acceleration"] = df["predicted_age"] - df["expected_predicted_age"]
low, high = df["immune_age_acceleration"].quantile([0.20, 0.80])
df["acceleration_group"] = np.select(
    [df["immune_age_acceleration"] <= low, df["immune_age_acceleration"] >= high],
    ["Low 20%", "High 20%"],
    default="Middle 60%",
)

df.to_csv(OUT / "donor_xgboost_immune_age_acceleration.tsv", sep="\t", index=False)
pd.DataFrame([
    {"split_type": "age_sex_stratified", "n": len(df),
     "intercept": beta[0], "age_slope": beta[1],
     "low_20pct_cutoff": low, "high_20pct_cutoff": high,
     "n_low": (df["acceleration_group"] == "Low 20%").sum(),
     "n_middle": (df["acceleration_group"] == "Middle 60%").sum(),
     "n_high": (df["acceleration_group"] == "High 20%").sum()}
]).to_csv(OUT / "summary.tsv", sep="\t", index=False)

blue = "#4F83B5"
gray = "#BFC4C9"
orange = "#E58B3C"
ink = "#24313B"
vals = df["immune_age_acceleration"].to_numpy(float)
bin_width = 2.0
lo = np.floor(vals.min() / bin_width) * bin_width
hi = np.ceil(vals.max() / bin_width) * bin_width
edges = np.arange(lo, hi + bin_width * 1.01, bin_width)
centers = (edges[:-1] + edges[1:]) / 2

fig, ax = plt.subplots(figsize=(9.0, 5.5))
bottom = np.zeros(len(centers))
for label, color in [("Low 20%", blue), ("Middle 60%", gray), ("High 20%", orange)]:
    counts, _ = np.histogram(df.loc[df["acceleration_group"].eq(label), "immune_age_acceleration"], bins=edges)
    ax.bar(centers, counts, bottom=bottom, width=bin_width * 0.94,
           color=color, edgecolor="white", linewidth=0.75, label=f"{label} (n={counts.sum()})")
    bottom += counts

for cutoff, color in [(low, blue), (high, orange)]:
    ax.axvline(cutoff, color=color, linestyle=(0, (3, 3)), linewidth=2.0, zorder=4)

ax.axvline(0, color=ink, linestyle=(0, (3, 3)), linewidth=1.4, alpha=0.7)
ax.set_xlabel("XGBoost immune age acceleration (years)", fontsize=17, fontweight="bold", color=ink, labelpad=11)
ax.set_ylabel("Number of donors", fontsize=17, fontweight="bold", color=ink, labelpad=10)
ax.tick_params(axis="both", labelsize=14, width=1.2, length=5, colors=ink)
for tick in ax.get_xticklabels() + ax.get_yticklabels():
    tick.set_fontweight("bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for side in ["left", "bottom"]:
    ax.spines[side].set_color(ink)
    ax.spines[side].set_linewidth(1.3)
ax.grid(axis="y", color="#E7EBEF", linewidth=0.8)
ax.set_axisbelow(True)
ax.set_xlim(edges[0] - 0.4, edges[-1] + 0.4)
ax.set_ylim(0, max(bottom) * 1.12)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", frameon=False, fontsize=12.5,
           ncol=3, handlelength=1.0, columnspacing=1.25,
           bbox_to_anchor=(0.55, 0.985))
fig.subplots_adjust(left=0.12, right=0.98, bottom=0.17, top=0.82)
for suffix in ["png", "pdf", "svg"]:
    fig.savefig(OUT / f"xgboost_immune_age_acceleration_distribution.{suffix}", dpi=350, facecolor="white")
plt.close(fig)

print(pd.read_csv(OUT / "summary.tsv", sep="\t").to_string(index=False))
